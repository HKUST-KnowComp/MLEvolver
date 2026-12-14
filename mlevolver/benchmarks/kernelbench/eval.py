import hashlib
import json
import math
import os
import traceback
import types
import warnings
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path

import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode

from mlevolver.benchmarks.kernelbench import timing

GATE_TABLE_PATH = Path(__file__).resolve().parent / "data" / "gate_table.json"
GATE_K = 3.0
GATE_FLOOR = 3e-7
NUM_CORRECT_TRIALS = 3
NUM_PERF_TRIALS = 25
SEED_NUM = 42


def get_error_name(e: Exception) -> str:
    return f"{e.__class__.__module__}.{e.__class__.__name__}"


def is_cuda_oom(e: BaseException) -> bool:
    try:
        oom_cls = getattr(torch, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(e, oom_cls):
            return True
        oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(e, oom_cls):
            return True
    except Exception:
        pass
    return "out of memory" in str(e).lower()


def _infra_failure_tag(e: BaseException):
    try:
        return "cuda_oom" if is_cuda_oom(e) else None
    except Exception:
        return None


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def get_torch_dtype_from_string(precision: str) -> torch.dtype:
    if precision == "fp32":
        return torch.float32
    elif precision == "fp16":
        return torch.float16
    elif precision == "bf16":
        return torch.bfloat16
    else:
        raise ValueError(f"Invalid precision not supported: {precision}")


def get_tolerance_for_precision(precision: str | torch.dtype) -> float:
    if isinstance(precision, str):
        precision = get_torch_dtype_from_string(precision)
    tolerances = {
        torch.float32: 1e-4,
        torch.float16: 1e-2,
        torch.bfloat16: 1e-2,
    }
    assert precision in tolerances, f"Invalid precision not supported: {precision}"
    return tolerances[precision]


@dataclass
class KernelExecResult:
    compiled: bool = False
    correctness: bool = False
    metadata: dict = field(default_factory=dict)
    runtime: float = -1.0
    runtime_stats: dict = field(default_factory=dict)


def _bind_function_to_context(fn: callable, context: dict) -> callable:
    if fn is None:
        return None
    return types.FunctionType(
        fn.__code__,
        context,
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )


def load_original_model_and_inputs(
    model_original_src: str, context: dict
) -> tuple[nn.Module, callable, callable]:
    try:
        compile(model_original_src, "<string>", "exec")
    except SyntaxError as e:
        print(f"Syntax Error in original code {e}")
        return None

    try:
        exec(model_original_src, context)
    except Exception as e:
        print(f"Error in executing original code {e}")
        return None

    get_init_inputs_fn = _bind_function_to_context(context.get("get_init_inputs"), context)
    get_inputs_fn = _bind_function_to_context(context.get("get_inputs"), context)
    Model = context.get("Model")
    return (Model, get_init_inputs_fn, get_inputs_fn)


def load_custom_model(
    model_custom_src: str, context: dict, build_directory: str = None
) -> nn.Module:
    if build_directory:
        context["BUILD_DIRECTORY"] = build_directory
        model_custom_src = (
            "import os\n" f"os.environ['TORCH_EXTENSIONS_DIR'] = '{build_directory}'\n"
        ) + model_custom_src

    try:
        compile(model_custom_src, "<string>", "exec")
        exec(model_custom_src, context)
    except SyntaxError as e:
        print(f"Syntax Error in custom generated code or Compilation Error {e}")
        return None

    ModelNew = context.get("ModelNew")
    return ModelNew


def graceful_eval_cleanup(
    curr_context: dict,
    device: torch.device,
    extra_contexts: list[dict] | None = None,
):
    del curr_context
    if extra_contexts:
        for ctx in extra_contexts:
            del ctx
    with torch.cuda.device(device):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device=device)
        torch.cuda.synchronize(device=device)


def _process_input_tensor(input, device, precision=torch.float32):
    if not isinstance(input, torch.Tensor):
        return input

    input_tensor = input.to(dtype=precision)

    dev = _h2d_chunk_device(input_tensor, device)
    if dev is not None:
        return _gate_chunked_copy(input_tensor, dev)

    return input_tensor.to(device=device)


_GATE_H2D_CHUNK_ELEMS = 1 << 24


def _h2d_chunk_device(t, device):
    if (device is None or type(t) is not torch.Tensor or t.device.type != "cpu"
            or t.layout != torch.strided or t.requires_grad
            or t.numel() <= _GATE_H2D_CHUNK_ELEMS or not t.is_contiguous()):
        return None
    expected, step = [], 1
    for n in reversed(t.shape):
        expected.append(step)
        step *= n
    if tuple(reversed(expected)) != tuple(t.stride()):
        return None
    try:
        dev = device if isinstance(device, torch.device) else torch.device(device)
    except (TypeError, ValueError, RuntimeError):
        return None
    return dev if dev.type == "cuda" else None


def _gate_chunked_copy(t, dev, chunk: int = _GATE_H2D_CHUNK_ELEMS):
    out = torch.empty(t.shape, dtype=t.dtype, device=dev)
    src, dst = t.reshape(-1), out.view(-1)
    for i in range(0, src.numel(), chunk):
        dst[i:i + chunk].copy_(src[i:i + chunk])
    return out


_LEGACY_NUMERIC_KEYS = {
    "float32_matmul_precision": (
        lambda: torch.get_float32_matmul_precision(),
        lambda v: torch.set_float32_matmul_precision(v),
    ),
    "cuda_matmul_allow_tf32": (
        lambda: torch.backends.cuda.matmul.allow_tf32,
        lambda v: setattr(torch.backends.cuda.matmul, "allow_tf32", v),
    ),
    "cudnn_allow_tf32": (
        lambda: torch.backends.cudnn.allow_tf32,
        lambda v: setattr(torch.backends.cudnn, "allow_tf32", v),
    ),
}

_FLAG_NUMERIC_KEYS = {
    "cudnn_benchmark": ("cudnn", "benchmark"),
    "cuda_matmul_allow_fp16_reduce": ("cuda.matmul", "allow_fp16_reduced_precision_reduction"),
    "cuda_matmul_allow_bf16_reduce": ("cuda.matmul", "allow_bf16_reduced_precision_reduction"),
}


def _flag_owner(path: str):
    obj = torch.backends
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _fp32_precision_nodes() -> dict:
    out = {}
    for name in ("", "cuda.matmul", "cudnn", "cudnn.conv", "cudnn.rnn",
                 "mkldnn", "mkldnn.matmul", "mkldnn.conv", "mkldnn.rnn"):
        try:
            obj = _flag_owner(name) if name else torch.backends
        except Exception:
            continue
        if hasattr(obj, "fp32_precision"):
            out[name or "generic"] = obj
    return out


def _numeric_state_snapshot() -> dict:
    st: dict = {"_failed": []}
    for k, (get, _set) in _LEGACY_NUMERIC_KEYS.items():
        try:
            st[k] = get()
        except Exception:
            st["_failed"].append(k)
    for k, (owner, attr) in _FLAG_NUMERIC_KEYS.items():
        try:
            st[k] = getattr(_flag_owner(owner), attr)
        except Exception:
            st["_failed"].append(k)
    new = {}
    for name, obj in _fp32_precision_nodes().items():
        try:
            new[name] = obj.fp32_precision
        except Exception:
            st["_failed"].append("fp32_precision:" + name)
    if new:
        st["fp32_precision"] = new
    if all(k in st for k in _LEGACY_NUMERIC_KEYS):
        st["_restore_via"] = "legacy"
    elif new and not any(f.startswith("fp32_precision:") for f in st["_failed"]):
        st["_restore_via"] = "fp32_precision"
    else:
        return {}
    return st


def _numeric_state_restore(st: dict | None) -> list:
    if not st:
        return []
    errors = []
    if st.get("_restore_via") == "fp32_precision":
        nodes = _fp32_precision_nodes()
        for name, val in (st.get("fp32_precision") or {}).items():
            try:
                setattr(nodes[name], "fp32_precision", val)
            except Exception:
                errors.append("fp32_precision:" + name)
    else:
        for k, (_get, setter) in _LEGACY_NUMERIC_KEYS.items():
            if k in st:
                try:
                    setter(st[k])
                except Exception:
                    errors.append(k)
    for k, (owner, attr) in _FLAG_NUMERIC_KEYS.items():
        if k in st:
            try:
                setattr(_flag_owner(owner), attr, st[k])
            except Exception:
                errors.append(k)
    return errors


def _apply_numeric_steps(steps) -> list:
    failed = []
    for name, fn in steps:
        try:
            fn()
        except Exception:
            failed.append(name)
    return failed


def _numeric_state_baseline() -> list:
    return _apply_numeric_steps((
        ("float32_matmul_precision", lambda: torch.set_float32_matmul_precision("highest")),
        ("cuda_matmul_allow_tf32", lambda: setattr(torch.backends.cuda.matmul, "allow_tf32", False)),
        ("cudnn_allow_tf32", lambda: setattr(torch.backends.cudnn, "allow_tf32", True)),
        ("fp16_reduce", lambda: setattr(
            torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", True)),
        ("bf16_reduce", lambda: setattr(
            torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", True)),
    ))


@contextmanager
def _torch_defaults_for_reference():
    saved = _numeric_state_snapshot()
    try:
        saved_cudnn = (
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.enabled,
        )
    except Exception:
        saved_cudnn = None
    if not saved or saved_cudnn is None:
        yield "unreset"
        return
    label = "torch_defaults"
    try:
        if _numeric_state_baseline():
            label = "partial"
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.enabled = True
    except Exception:
        label = "partial"
    try:
        yield label
    finally:
        _numeric_state_restore(saved)
        try:
            (
                torch.backends.cudnn.benchmark,
                torch.backends.cudnn.deterministic,
                torch.backends.cudnn.enabled,
            ) = saved_cudnn
        except Exception:
            pass


def _maybe_sync(device) -> None:
    if device is not None and "cpu" in str(device).lower():
        return
    torch.cuda.synchronize(device=device)


_GATE_E_REF_MAX = 1e-2


def load_gate_table(path: Path = GATE_TABLE_PATH) -> dict:
    blob = Path(path).read_bytes()
    table = json.loads(blob.decode("utf-8"))
    if not isinstance(table, dict) or not all(isinstance(v, bool) for v in table.values()):
        raise ValueError(f"{path} is not a {{ref_sha256: bool}} gate table")
    return {"k": GATE_K, "floor": GATE_FLOOR, "sensitive_by_sha": table,
            "table_sha256": hashlib.sha256(blob).hexdigest()}


def _gate_problem_class(gate: dict, original_model_src: str) -> str:
    h = hashlib.sha256(original_model_src.encode("utf-8")).hexdigest()
    val = gate["sensitive_by_sha"].get(h)
    if val is None:
        return "unclassified"
    return "sensitive" if val else "not_sensitive"


def _max_rel_vs_truth(x, truth) -> float:
    if truth.numel() == 0:
        return 0.0
    diff = truth.clone()
    diff.sub_(x.detach())
    max_abs = float(diff.abs_().max().item())
    del diff
    scale = max(abs(float(truth.max().item())), abs(float(truth.min().item())))
    return max_abs / scale if scale > 0 else max_abs


def _numeric_regime_fingerprint():
    st = _numeric_state_snapshot()
    if not st:
        return None
    try:
        cudnn = (
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.enabled,
        )
    except Exception:
        return None
    try:
        autocast = tuple((d, torch.is_autocast_enabled(d), str(torch.get_autocast_dtype(d)))
                         for d in ("cuda", "cpu"))
    except Exception:
        return None
    return repr((sorted((k, repr(v)) for k, v in st.items() if not k.startswith("_")), cudnn,
                 autocast))


def _gate_modes_active() -> bool:
    try:
        from torch.utils._device import DeviceContext
        fn = [m for m in torch.overrides._get_current_function_mode_stack()
              if type(m) is not DeviceContext]
        return bool(fn or torch._C._len_torch_dispatch_stack())
    except Exception:
        return True


@contextmanager
def _gate_defaults():
    with _torch_defaults_for_reference() as label, \
            torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
        yield label


def _default_regime_fingerprint():
    with _gate_defaults() as label:
        if label != "torch_defaults":
            return None
        return _numeric_regime_fingerprint()


def _gate_silent_showwarning(*args, **kwargs):
    return None


@contextmanager
def _gate_quiet():
    saved = warnings.showwarning
    warnings.showwarning = _gate_silent_showwarning
    try:
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            yield
    finally:
        warnings.showwarning = saved


def _gate_error(stage: str, e: BaseException) -> str:
    if is_cuda_oom(e):
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    return f"{stage}_error:{get_error_name(e)}"


def _gate_reraise_oom(e: BaseException, stage: str) -> None:
    if is_cuda_oom(e):
        try:
            e._gate_oom_stage = stage
        except Exception:
            pass
        raise e


def _gate_oom_tag(e: BaseException) -> bool:
    return bool(getattr(e, "_gate_oom_stage", None)) and is_cuda_oom(e)


_GATE_SHIM_TABLES = None


def _gate_shim_tables() -> dict:
    global _GATE_SHIM_TABLES
    if _GATE_SHIM_TABLES is not None:
        return _GATE_SHIM_TABLES
    import torch.nn.functional as F

    def _fns(owner, names):
        return {getattr(owner, n) for n in names if hasattr(owner, n)}

    factory = _fns(torch, (
        "empty", "empty_permuted", "empty_strided", "ones", "arange", "bartlett_window",
        "blackman_window", "eye", "full", "hamming_window", "hann_window", "kaiser_window",
        "linspace", "logspace", "rand", "randn", "normal", "range", "zeros", "asarray",
        "tensor", "as_tensor", "scalar_tensor",
    )) | _fns(torch.fft, ("fftfreq", "rfftfreq"))
    random_tensor = _fns(torch, (
        "rand_like", "randn_like", "randint_like", "bernoulli", "poisson", "normal",
        "multinomial",
    )) | _fns(torch.Tensor, ("bernoulli", "multinomial"))
    random_factory = _fns(torch, ("rand", "randn", "normal", "randint"))
    inplace_random = _fns(torch.Tensor, (
        "uniform_", "normal_", "bernoulli_", "exponential_", "random_", "cauchy_",
        "log_normal_", "geometric_",
    ))
    f_dropout = _fns(F, ("dropout", "dropout1d", "dropout2d", "dropout3d"))
    torch_dropout = _fns(torch, ("dropout", "feature_dropout"))
    torch_dropout_inplace = _fns(torch, ("dropout_", "feature_dropout_"))
    _GATE_SHIM_TABLES = {
        "factory": factory,
        "random_factory": random_factory,
        "random_tensor": random_tensor,
        "inplace_random": inplace_random,
        "f_dropout": f_dropout,
        "dropout": f_dropout | torch_dropout | torch_dropout_inplace,
        "dropout_inplace": torch_dropout_inplace,
    }
    return _GATE_SHIM_TABLES


def _is_f64(t) -> bool:
    return isinstance(t, torch.Tensor) and t.dtype == torch.float64


def _to_f32(t):
    return t.to(torch.float32) if _is_f64(t) else t


def _to_f64(r):
    return r.to(torch.float64) if isinstance(r, torch.Tensor) and r.dtype == torch.float32 else r


class _Fp64TruthMode(TorchFunctionMode):

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if "out" in kwargs:
            return func(*args, **kwargs)
        t = _gate_shim_tables()
        if func in t["dropout"] and args and _is_f64(args[0]):
            x = args[0]
            a = list(args)
            a[0] = torch.ones_like(x, dtype=torch.float32)
            inplace = func in t["dropout_inplace"]
            if func in t["f_dropout"]:
                if len(a) > 3:
                    inplace, a[3] = bool(a[3]), False
                if "inplace" in kwargs:
                    inplace, kwargs["inplace"] = bool(kwargs["inplace"]), False
            mask = func(*a, **kwargs).to(torch.float64)
            return x.mul_(mask) if inplace else x * mask
        if ((func in t["random_factory"] or func in t["random_tensor"])
                and kwargs.get("dtype") == torch.float64):
            kwargs["dtype"] = torch.float32
            return _to_f64(func(*[_to_f32(a) for a in args],
                                **{k: _to_f32(v) for k, v in kwargs.items()}))
        if func in t["inplace_random"] and args and _is_f64(args[0]):
            tmp = torch.empty_like(args[0], dtype=torch.float32)
            func(tmp, *[_to_f32(a) for a in args[1:]],
                 **{k: _to_f32(v) for k, v in kwargs.items()})
            return args[0].copy_(tmp)
        if (func in t["random_tensor"] and kwargs.get("dtype") is None
                and any(_is_f64(a) for a in list(args) + list(kwargs.values()))):
            return _to_f64(func(*[_to_f32(a) for a in args],
                                **{k: _to_f32(v) for k, v in kwargs.items()}))
        if func in t["factory"] and kwargs.get("dtype") is None:
            return _to_f64(func(*args, **kwargs))
        return func(*args, **kwargs)


def _build_truth_source(Model, init_inputs, seed: int):
    try:
        with torch.no_grad(), _gate_quiet():
            set_seed(seed)
            return Model(*init_inputs), None
    except Exception as e:
        return None, _gate_error("truth_build", e)


def _copy_training_flags(dst: nn.Module, src: nn.Module) -> None:
    modes = {name: m.training for name, m in src.named_modules()}
    for name, m in dst.named_modules():
        if name in modes:
            m.training = modes[name]


def _gate_prepare(truth_model, truth_model_error, reference_model, device, precision) -> dict:
    st = {"reason": None, "model": None, "base_fp": None}
    if precision != torch.float32:
        st["reason"] = "precision_not_fp32"
        return st
    if truth_model is None:
        st["reason"] = truth_model_error or "no_truth_model"
        return st
    if _gate_modes_active():
        st["reason"] = "torch_mode_active"
        return st
    try:
        with _gate_quiet():
            m = truth_model.to(device=device, dtype=torch.float64)
            _copy_training_flags(m, reference_model)
        base_fp = _default_regime_fingerprint()
    except Exception as e:
        _gate_reraise_oom(e, "truth_to_device")
        st["reason"] = _gate_error("truth_build", e)
        return st
    if base_fp is None:
        st["reason"] = "baseline_regime_unavailable"
        return st
    st["model"], st["base_fp"] = m, base_fp
    return st


def _gate_pre_reference(st: dict, inputs: list):
    if st["reason"] is not None:
        return None, None, st["reason"]
    try:
        x64 = [x.to(torch.float64) if (isinstance(x, torch.Tensor) and x.is_floating_point())
               else x for x in inputs]
    except Exception as e:
        _gate_reraise_oom(e, "input_cast")
        return None, None, _gate_error("input_cast", e)
    return x64, _numeric_regime_fingerprint(), None


def _gate_truth_trial(st, reason, model, inputs, x64, output, ref_fp, trial_seed, device) -> dict:
    tr = {"reason": reason, "truth": None, "e_ref": None, "ref_forward": None}
    if reason is not None:
        return tr
    try:
        return _gate_truth_trial_inner(tr, st, model, inputs, x64, output, ref_fp, trial_seed,
                                       device)
    finally:
        if isinstance(x64, list):
            x64.clear()


def _gate_truth_trial_inner(tr, st, model, inputs, x64, output, ref_fp, trial_seed, device):
    stage = "baseline_ref"
    if _gate_modes_active():
        tr["reason"] = "torch_mode_active"
        return tr
    try:
        with _gate_quiet():
            if ref_fp is not None and ref_fp == st["base_fp"]:
                out_def = output
                tr["ref_forward"] = "reused"
            else:
                tr["ref_forward"] = "extra"
                with _gate_defaults() as label:
                    if label != "torch_defaults":
                        tr["reason"] = "baseline_regime_unavailable"
                        return tr
                    set_seed(trial_seed)
                    out_def = model(*inputs)
                    tr["_hold_out_def"] = out_def
                    _maybe_sync(device)
            stage = "truth_forward"
            with _gate_defaults():
                set_seed(trial_seed)
                with _Fp64TruthMode():
                    truth = st["model"](*x64)
                _maybe_sync(device)
            x64.clear()
    except Exception as e:
        _gate_reraise_oom(e, stage)
        tr["reason"] = _gate_error(stage, e)
        return tr
    if not isinstance(truth, torch.Tensor):
        tr["reason"] = "truth_not_tensor"
    elif truth.dtype != torch.float64:
        tr["reason"] = "truth_not_float64"
    elif not isinstance(out_def, torch.Tensor) or not isinstance(output, torch.Tensor):
        tr["reason"] = "reference_not_tensor"
    elif truth.shape != output.shape or out_def.shape != truth.shape:
        tr["reason"] = "truth_shape_mismatch"
    elif not bool(torch.isfinite(truth).all()):
        tr["reason"] = "truth_nonfinite"
    else:
        try:
            e_ref = _max_rel_vs_truth(out_def, truth)
        except Exception as e:
            _gate_reraise_oom(e, "e_ref")
            tr["reason"] = _gate_error("e_ref", e)
            return tr
        tr["e_ref"] = e_ref
        if not math.isfinite(e_ref) or e_ref > _GATE_E_REF_MAX:
            tr["reason"] = "e_ref_implausible"
        else:
            tr["truth"] = truth
    return tr


def _gate_fp64_verdict(truth, e_ref, output_new, gate: dict):
    tol = gate["k"] * max(e_ref, gate["floor"])
    if not bool(torch.isfinite(output_new).all()):
        return float("inf"), tol, False
    e_cand = _max_rel_vs_truth(output_new, truth)
    return e_cand, tol, bool(e_cand <= tol)


def _gate_decide(tr, output_new, gate: dict, legacy_pass: bool) -> bool:
    reason = tr["reason"] if tr is not None else "no_gate_trial"
    e_ref = tr["e_ref"] if tr is not None else None
    fp64_pass = None
    if reason is None:
        try:
            _, _, fp64_pass = _gate_fp64_verdict(tr["truth"], e_ref, output_new, gate)
        except Exception as e:
            _gate_reraise_oom(e, "verdict")
            reason = _gate_error("verdict", e)
    if reason == "torch_mode_active":
        return False
    return bool(fp64_pass) if reason is None else bool(legacy_pass)


def _gate_inputs_equal(a, b) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        xt, yt = isinstance(x, torch.Tensor), isinstance(y, torch.Tensor)
        if xt or yt:
            if not (xt and yt) or x.dtype != y.dtype or x.shape != y.shape \
                    or x.device != y.device or not torch.equal(x, y):
                return False
        else:
            try:
                if type(x) is not type(y) or not bool(x == y):
                    return False
            except Exception:
                return False
    return True


def _gate_shares_storage(a, b) -> bool:
    ptrs = {x.untyped_storage().data_ptr() for x in a
            if isinstance(x, torch.Tensor) and x.numel() > 0}
    return any(isinstance(y, torch.Tensor) and y.numel() > 0
               and y.untyped_storage().data_ptr() in ptrs for y in b)


def _gate_to_device(x, device, precision):
    if isinstance(x, torch.Tensor) and device is not None:
        dev = device if isinstance(device, torch.device) else torch.device(device)
        t = x.to(dtype=precision)
        if (dev.type == "cuda" and t.device.type == "cpu" and t.is_contiguous()
                and t.numel() > _GATE_H2D_CHUNK_ELEMS):
            return _gate_chunked_copy(t, dev)
    return _process_input_tensor(x, device, precision)


def _gate_own_output(output_new):
    try:
        with _gate_quiet():
            return output_new.detach().clone()
    except Exception as e:
        _gate_reraise_oom(e, "candidate_output_copy")
        raise


def _gate_lazy_state(truth_model, truth_model_error, reference_model) -> dict:
    return {"reason": None, "model": None, "base_fp": _default_regime_fingerprint(),
            "pending": (truth_model, truth_model_error, reference_model)}


def _gate_ensure_prepared(st: dict, device, precision) -> None:
    pending = st.pop("pending", None)
    if pending is None:
        return
    truth_model, truth_model_error, reference_model = pending
    base_fp = st.get("base_fp")
    st.update(_gate_prepare(truth_model, truth_model_error, reference_model, device,
                            precision))
    if st["reason"] is None and base_fp is not None:
        st["base_fp"] = base_fp


def _gate_after_legacy_fail(st, inputs, regen, model, output, output_new, ref_fp,
                            trial_seed, device, precision, gate: dict):
    reason = None
    tr = None
    use = None
    src = None
    x64 = None
    e_ref = fp64_pass = None
    stage = "truth_to_device"
    try:
        with _gate_quiet():
            _gate_ensure_prepared(st, device, precision)
            reason = st["reason"]
            if reason is None:
                stage = "input_replay"
                replay = regen()
                stage = "input_compare"
                if _gate_shares_storage(inputs, replay):
                    reason = "input_replay_aliases_live"
                elif _gate_inputs_equal(inputs, replay):
                    src, use = "live", inputs
                else:
                    inputs.clear()
                    src, use = "replayed", replay
                replay = None
    except Exception as e:
        _gate_reraise_oom(e, stage)
        reason = _gate_error(stage, e)
    if reason is None:
        x64, _unused_fp, reason = _gate_pre_reference(st, use)
    if reason is None:
        tr = _gate_truth_trial(st, None, model, use, x64, output,
                               ref_fp if src == "live" else None, trial_seed, device)
        x64 = None
        reason, e_ref = tr["reason"], tr["e_ref"]
    if reason is None:
        try:
            _, _, fp64_pass = _gate_fp64_verdict(tr["truth"], e_ref, output_new, gate)
        except Exception as e:
            _gate_reraise_oom(e, "verdict")
            reason = _gate_error("verdict", e)
    tr = None
    return (bool(fp64_pass) if reason is None else False), (use if use is not None else inputs)


def register_and_format_exception(
    exception_type: str,
    exception_msg: Exception | str,
    metadata: dict,
    truncate=False,
    max_length=200,
):
    exception_str = str(exception_msg)
    if truncate and len(exception_str) > max_length:
        exception_str = exception_str[: max_length - 3] + "..."
    metadata[exception_type] = exception_str
    return metadata


def eval_kernel_against_ref(
    original_model_src: str,
    custom_model_src: str,
    *,
    build_dir: os.PathLike = None,
    seed_num: int = SEED_NUM,
    num_correct_trials: int = NUM_CORRECT_TRIALS,
    num_perf_trials: int = NUM_PERF_TRIALS,
    device=None,
    precision: torch.dtype = torch.float32,
) -> KernelExecResult:
    gate = load_gate_table()
    gate["problem_class"] = _gate_problem_class(gate, original_model_src)

    assert torch.cuda.is_available(), "CUDA is not available, cannot run Eval"
    if device is None:
        device = torch.cuda.current_device()

    torch.set_printoptions(
        precision=4,
        threshold=10,
        edgeitems=3,
        linewidth=80,
    )
    torch.cuda.set_device(device)

    metadata = {}
    metadata["hardware"] = torch.cuda.get_device_name(device=device)
    metadata["device"] = str(device)
    original_context: dict = {}
    custom_context: dict = {}

    Model, get_init_inputs, get_inputs = load_original_model_and_inputs(
        original_model_src, original_context
    )
    set_seed(seed_num)
    init_inputs = get_init_inputs()
    init_inputs = [_process_input_tensor(x, device, precision) for x in init_inputs]

    with torch.no_grad():
        set_seed(seed_num)
        original_model = Model(*init_inputs)
        assert hasattr(original_model, "forward")

    truth_src, truth_err = _build_truth_source(Model, init_inputs, seed_num)

    try:
        os.environ["TORCH_USE_CUDA_DSA"] = "1"
        ModelNew = load_custom_model(custom_model_src, custom_context, build_dir)
        torch.cuda.synchronize(device=device)
    except Exception as e:
        print(
            f"Failed to compile custom CUDA kernel: Record as compilation failure. \nError: {e}"
        )
        metadata["compilation_error_name"] = get_error_name(e)
        metadata["compilation_error"] = e
        graceful_eval_cleanup(original_context, device, extra_contexts=[custom_context])
        return KernelExecResult(compiled=False, metadata=metadata)

    if ModelNew is None:
        print(
            "Failed to load custom model: Syntax error or ModelNew not found in generated code. Record as compilation failure."
        )
        metadata["compilation_error_name"] = "SyntaxError"
        metadata["compilation_error"] = "Syntax error in custom generated code or ModelNew not found"
        graceful_eval_cleanup(original_context, device, extra_contexts=[custom_context])
        return KernelExecResult(compiled=False, metadata=metadata)

    try:
        with torch.no_grad():
            set_seed(seed_num)
            custom_model = ModelNew(*init_inputs)
            assert hasattr(custom_model, "forward")
            original_model = original_model.to(device=device, dtype=precision)
            custom_model = custom_model.to(device=device, dtype=precision)
            torch.cuda.synchronize(device=device)
    except RuntimeError as e:
        print(
            f"Failed to load custom CUDA kernel; Compiled but not able to run, count as runtime error. \nError: {e}"
        )
        graceful_eval_cleanup(original_context, device, extra_contexts=[custom_context])
        metadata["runtime_error"] = e
        metadata["runtime_error_name"] = get_error_name(e)
        tag = _infra_failure_tag(e)
        if tag:
            metadata["infra_failure"] = tag
        return KernelExecResult(compiled=True, correctness=False, metadata=metadata)

    try:
        kernel_exec_result = run_and_check_correctness(
            original_model,
            custom_model,
            get_inputs,
            metadata=metadata,
            num_correct_trials=num_correct_trials,
            seed=seed_num,
            device=device,
            precision=precision,
            gate=gate,
            truth_model=truth_src,
            truth_model_error=truth_err,
        )
    except Exception as e:
        metadata["runtime_error"] = e
        metadata["runtime_error_name"] = get_error_name(e)
        tag = _infra_failure_tag(e)
        if tag:
            metadata["infra_failure"] = tag
        kernel_exec_result = KernelExecResult(compiled=True, correctness=False, metadata=metadata)
    truth_src = None
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass

    try:
        if kernel_exec_result.correctness:
            torch.cuda.synchronize(device=device)
            set_seed(seed_num)
            inputs = get_inputs()
            inputs = [_process_input_tensor(x, device, precision) for x in inputs]
            model_new = custom_model.to(device=device, dtype=precision)
            torch.cuda.synchronize(device=device)
            timing_fn = timing.get_timing_function("cuda_event")
            saved_timing_state = _numeric_state_snapshot()
            if saved_timing_state:
                _numeric_state_baseline()
            try:
                elapsed_times = timing_fn(
                    model_new,
                    inputs,
                    num_trials=num_perf_trials,
                    verbose=False,
                    device=device,
                )
            finally:
                _numeric_state_restore(saved_timing_state)
                saved_timing_state = None
            runtime_stats = timing.get_timing_stats(elapsed_times, device=device)
            kernel_exec_result.runtime = timing.runtime_from_stats(runtime_stats, default=-1.0)
            kernel_exec_result.runtime_stats = runtime_stats
    except Exception as e:
        kernel_exec_result.metadata["error_during_performance"] = e
        tag = _infra_failure_tag(e)
        if tag:
            kernel_exec_result.metadata["infra_failure"] = tag

    graceful_eval_cleanup(original_context, device, extra_contexts=[custom_context])
    return kernel_exec_result


def run_and_check_correctness(
    original_model_instance: nn.Module,
    new_model_instance: nn.Module,
    get_inputs_fn: callable,
    metadata: dict,
    num_correct_trials: int,
    seed: int = SEED_NUM,
    device=None,
    precision: torch.dtype = torch.float32,
    gate: dict | None = None,
    truth_model: nn.Module | None = None,
    truth_model_error: str | None = None,
) -> KernelExecResult:
    fp64 = gate["problem_class"] == "sensitive"
    pass_count = 0

    torch.manual_seed(seed)
    correctness_trial_seeds = [
        torch.randint(0, 2**32 - 1, (1,)).item() for _ in range(num_correct_trials)
    ]

    with torch.no_grad():
        if fp64:
            gate_state = _gate_prepare(
                truth_model, truth_model_error, original_model_instance, device, precision)
        else:
            gate_state = _gate_lazy_state(
                truth_model, truth_model_error, original_model_instance)
        truth_model = None

        for trial in range(num_correct_trials):
            trial_seed = correctness_trial_seeds[trial]
            set_seed(trial_seed)
            inputs = None
            draw = {"device_tried": False}
            if trial > 0 and device is not None:
                draw["device_tried"] = True
                try:
                    dev = device if isinstance(device, torch.device) else torch.device(device)
                    with torch.device(dev):
                        cand = get_inputs_fn()
                    if all(
                        (not isinstance(x, torch.Tensor)) or x.device.type == dev.type
                        for x in cand
                    ):
                        inputs = cand
                        draw["device"] = True
                    else:
                        metadata.setdefault("correctness_device_draw_skip", "device_mismatch")
                except Exception as exc:
                    metadata.setdefault("correctness_device_draw_skip", get_error_name(exc))
                    inputs = None
            if inputs is None:
                inputs = get_inputs_fn()
            inputs = [_process_input_tensor(x, device, precision) for x in inputs]

            set_seed(trial_seed)
            model = original_model_instance.to(device=device, dtype=precision)
            set_seed(trial_seed)
            model_new = new_model_instance.to(device=device, dtype=precision)

            gate_trial = None
            if fp64:
                x64, ref_fp, gate_reason = _gate_pre_reference(gate_state, inputs)
            else:
                def regen_inputs(trial_seed=trial_seed, draw=draw):
                    set_seed(trial_seed)
                    raw = None
                    if draw["device_tried"]:
                        rdev = device if isinstance(device, torch.device) else torch.device(device)
                        try:
                            with torch.device(rdev):
                                rc = get_inputs_fn()
                        except Exception:
                            rc = None
                        if draw.get("device"):
                            raw = rc
                        rc = None
                    if raw is None:
                        raw = get_inputs_fn()
                    return [_gate_to_device(x, device, precision) for x in raw]

                ref_fp = _numeric_regime_fingerprint()

            set_seed(trial_seed)
            output = model(*inputs)
            torch.cuda.synchronize(device=device)

            if fp64:
                try:
                    gate_trial = _gate_truth_trial(
                        gate_state, gate_reason, model, inputs, x64, output, ref_fp,
                        trial_seed, device)
                finally:
                    x64 = None

            try:
                set_seed(trial_seed)
                output_new = model_new(*inputs)
                torch.cuda.synchronize(device=device)
                if output.shape != output_new.shape:
                    metadata = register_and_format_exception(
                        "correctness_issue",
                        f"Output shape mismatch: Expected {output.shape}, got {output_new.shape}",
                        metadata,
                    )
                    metadata["correctness_issue_name"] = "correctness_issue"
                    return KernelExecResult(
                        compiled=True, correctness=False, metadata=metadata
                    )

                tolerance = get_tolerance_for_precision(precision)
                passed = torch.allclose(
                    output, output_new, atol=tolerance, rtol=tolerance
                )
                if fp64:
                    passed = _gate_decide(gate_trial, output_new, gate, passed)
                    gate_trial = None
                elif not passed:
                    output_new = _gate_own_output(output_new)
                    passed, inputs = _gate_after_legacy_fail(
                        gate_state, inputs, regen_inputs, model, output, output_new,
                        ref_fp, trial_seed, device, precision, gate)
                if not passed:
                    max_diff = torch.max(torch.abs(output - output_new)).item()
                    avg_diff = torch.mean(torch.abs(output - output_new)).item()
                    metadata.setdefault("max_difference", []).append(f"{max_diff:.6f}")
                    metadata.setdefault("avg_difference", []).append(f"{avg_diff:.6f}")
                    metadata["correctness_issue"] = "Output mismatch"
                else:
                    pass_count += 1

            except Exception as e:
                if _gate_oom_tag(e):
                    raise
                print("[Error] Exception happens during correctness check")
                print(f"Error in launching kernel for ModelNew: {e}")
                print("\n[Full Traceback]:")
                traceback.print_exc()
                print("\n")

                metadata = register_and_format_exception(
                    "runtime_error", e, metadata, truncate=True
                )
                metadata["runtime_error_name"] = get_error_name(e)
                tag = _infra_failure_tag(e)
                if tag:
                    metadata["infra_failure"] = tag
                return KernelExecResult(
                    compiled=True, correctness=False, metadata=metadata
                )

    gate_state = None
    metadata["correctness_trials"] = f"({pass_count} / {num_correct_trials})"
    if pass_count == num_correct_trials:
        return KernelExecResult(compiled=True, correctness=True, metadata=metadata)
    return KernelExecResult(compiled=True, correctness=False, metadata=metadata)
