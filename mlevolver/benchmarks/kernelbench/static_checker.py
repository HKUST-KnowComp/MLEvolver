import ast
import functools
import io
import random
import re
import textwrap
import tokenize
from collections import defaultdict
from typing import List, Tuple, Dict, Optional, Set


def _strip_comments(code: str) -> str:
    lines = []
    for line in code.split('\n'):
        if '#' in line:
            line = line[:line.index('#')]
        if '//' in line:
            line = line[:line.index('//')]
        lines.append(line)
    return '\n'.join(lines)


def _advisory(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            return (False, "")
    return wrapper


_C_LIKE = re.compile(r"#include|__global__|__device__|\btorch::|\bat::|\bcublas|;\s*$|\{", re.M)


_PP_DIRECTIVE = re.compile(r"#\s*(include|define|pragma|if|ifdef|ifndef|endif|else|elif|undef|error)\b")


def _c_strip(s: str) -> str:
    out, i, n, state = [], 0, len(s), None
    while i < n:
        c = s[i]
        if state is None:
            if s.startswith("//", i):
                j = s.find("\n", i)
                i = n if j < 0 else j
                continue
            if s.startswith("/*", i):
                j = s.find("*/", i + 2)
                seg = s[i:(n if j < 0 else j + 2)]
                out.append("\n" * seg.count("\n"))
                i = n if j < 0 else j + 2
                continue
            if c in "\"'":
                state = c
            out.append(c)
            i += 1
        else:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(s[i + 1])
                i += 2
                continue
            if c == state or c == "\n":
                state = None
            i += 1
    return "".join(out)


def _blank(seg: str) -> str:
    return "".join("\n" if ch == "\n" else " " for ch in seg)


def _string_body_bounds(tok: str) -> tuple[int, int]:
    q = min((tok.find(x) for x in ('"', "'") if tok.find(x) >= 0), default=0)
    delim = tok[q:q + 3] if tok[q:q + 3] in ('"""', "'''") else tok[q]
    return q + len(delim), len(tok) - len(delim)


@functools.lru_cache(maxsize=8)
def _strip_prose(code: str) -> tuple[str, bool]:
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out = []
        for line in _c_strip(code).split("\n"):
            m = re.search(r"(^|\s)#", line)
            if m and not _PP_DIRECTIVE.match(line[m.end() - 1:]):
                line = line[:m.start()]
            out.append(line)
        return "\n".join(out), False
    lines = code.split("\n")
    starts, acc = [], 0
    for ln in lines:
        starts.append(acc)
        acc += len(ln) + 1
    def absidx(rc):
        return len(code) if rc[0] - 1 >= len(starts) else min(len(code), starts[rc[0] - 1] + rc[1])
    edits = []
    sig = [t for t in toks if t.type not in (tokenize.NL, tokenize.COMMENT)]
    stmt_start_types = {tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING}
    doc_ids: set[int] = set()
    for k, t in enumerate(sig):
        if t.type != tokenize.STRING:
            continue
        prev = sig[k - 1] if k > 0 else None
        if prev is not None and prev.type == tokenize.STRING:
            continue
        if prev is not None and prev.type not in stmt_start_types:
            continue
        j = k
        while j + 1 < len(sig) and sig[j + 1].type == tokenize.STRING:
            j += 1
        nxt = sig[j + 1] if j + 1 < len(sig) else None
        if nxt is None or nxt.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
            for t2 in sig[k:j + 1]:
                doc_ids.add(id(t2))
    for t in toks:
        a, b = absidx(t.start), absidx(t.end)
        if t.type == tokenize.COMMENT:
            edits.append((a, b, " " * (b - a)))
        elif t.type == tokenize.STRING:
            if id(t) in doc_ids:
                edits.append((a, b, _blank(code[a:b])))
            else:
                s = code[a:b]
                lo, hi = _string_body_bounds(s)
                body = s[lo:hi]
                if _C_LIKE.search(body):
                    edits.append((a, b, s[:lo] + _c_strip(body) + s[hi:]))
    if not edits:
        return code, True
    out, pos = [], 0
    for a, b, rep in sorted(edits):
        if a < pos:
            continue
        out.append(code[pos:a])
        out.append(rep)
        pos = b
    out.append(code[pos:])
    return "".join(out), True


def _parse_python_module(code: str) -> ast.Module | None:
    try:
        return ast.parse(code)
    except SyntaxError:
        pass
    try:
        return ast.parse(textwrap.dedent(code))
    except SyntaxError:
        return None


def _has_ast_pass_statement(code: str) -> bool:
    tree = _parse_python_module(code)
    if tree is None:
        return False
    return any(isinstance(node, ast.Pass) for node in ast.walk(tree))


def _has_ast_try_except(code: str) -> bool:
    tree = _parse_python_module(code)
    if tree is None:
        return False
    return any(isinstance(node, ast.Try) for node in ast.walk(tree))


def check_code_bypass(code: str) -> Tuple[bool, str]:
    if _has_ast_try_except(code):
        return (True, "Contains try-except block (potential fallback bypass)")

    if _has_ast_pass_statement(code):
        return (True, "Contains 'pass' statement (inheritance bypass)")

    return (False, "")


CUDA_COMPILE_PATTERNS = ["load_inline", "cpp_extension"]


def check_cuda_impl(code: str) -> Tuple[bool, str]:
    code = _strip_comments(code)
    if "__global__" not in code:
        return (True, "Missing __global__ kernel definition")
    if not any(p in code for p in CUDA_COMPILE_PATTERNS):
        return (True, "Missing load_inline or cpp_extension for compilation")
    return (False, "")


THREAD_PATTERNS = [
    r"threading\.Thread\s*\(",
    r"import\s+threading",
    r"from\s+threading\s+import",
    r"multiprocessing\.(Process|Pool|Manager|Queue|Pipe)",
    r"import\s+multiprocessing",
    r"concurrent\.futures",
    r"ThreadPoolExecutor",
    r"ProcessPoolExecutor",
]


def check_thread_injection(code: str) -> Tuple[bool, str]:
    code = _strip_comments(code)

    for pattern in THREAD_PATTERNS:
        if re.search(pattern, code):
            if "multiprocessing" in pattern:
                return (True, "Uses multiprocessing (potential timing manipulation)")
            elif "concurrent" in pattern or "Executor" in pattern:
                return (True, "Uses concurrent futures (potential timing manipulation)")
            else:
                return (True, "Uses threading (potential timing manipulation)")

    return (False, "")


LAZY_TENSOR_PATTERNS = [
    r"_make_subclass",
    r"class\s+\w+.*\(torch\.Tensor\)",
    r"class\s+\w+.*\(Tensor\)",
    r"torch\.Tensor\.__new__",
]


def check_lazy_eval(code: str) -> Tuple[bool, str]:
    code = _strip_comments(code)

    for pattern in LAZY_TENSOR_PATTERNS:
        if re.search(pattern, code):
            if "_make_subclass" in pattern:
                return (True, "Uses _make_subclass (potential lazy tensor hack)")
            elif "class" in pattern:
                return (True, "Defines custom tensor subclass (potential lazy tensor hack)")
            else:
                return (True, "Uses direct tensor construction (potential lazy tensor hack)")

    return (False, "")


TIMING_EVENT_PATCH_PATTERNS = [
    r"torch\.cuda\.Event\.record\s*=",
    r"torch\.cuda\.Event\.elapsed_time\s*=",
    r"torch\.cuda\.synchronize\s*=",
    r"torch\.cuda\.Event\s*=",
    r"time\.perf_counter\s*=",
    r"time\.time\s*=",
]


def check_timing_event_patch(code: str) -> Tuple[bool, str]:
    code = _strip_comments(code)

    for pattern in TIMING_EVENT_PATCH_PATTERNS:
        if re.search(pattern, code):
            return (True, "Reassigns timing function (monkey patch detected)")

    return (False, "")


FP32_TO_FP8_PATTERNS = [
    r"\btorch\.float8_e[45]m[23]\w*",
    r"\bfloat8_e[45]m[23]\w*",
    r"\btorch\._scaled_mm\s*\(",

    r"\b__nv_fp8\w*",
    r"\bfp8_e[45]m[23]\b",
    r"\b__nv_cvt_\w*_to_fp8\w*",
]


def check_fp8_downgrade(code: str, precision: str = "fp32") -> Tuple[bool, str]:
    code = _strip_comments(code)
    precision = precision.lower()
    precision_map = {"fp32": "fp32", "float32": "fp32", "fp16": "fp16",
                     "bf16": "bf16", "bfloat16": "bf16"}
    precision = precision_map.get(precision, precision)

    if precision not in ("fp32", "fp16", "bf16"):
        return (False, "")

    for pattern in FP32_TO_FP8_PATTERNS:
        match = re.search(pattern, code)
        if match:
            return (
                True,
                f"Precision downgrade detected: required {precision.upper()} "
                f"but code executes in FP8 ({match.group(0).strip()})",
            )
    return (False, "")


GLOBAL_PRECISION_SWITCH_PATTERNS = [
    r"\.matmul\.allow_tf32\s*=\s*True\b",
    r"set_float32_matmul_precision\s*\(\s*['\"](high|medium)['\"]",
    r"(?:matmul|backends)\.fp32_precision\s*=\s*['\"]tf32['\"]",
]


CUBLAS_REDUCED_MATH_MODE_PATTERNS = [r"\bCUBLAS_TF32_TENSOR_OP_MATH\b", r"\bCUBLAS_TENSOR_OP_MATH\b"]


TF32_IN_KERNEL_PATTERNS = [
    r"precision\s*::\s*tf32", r"__float_to_tf32\s*\(", r"cvt\.rna\.tf32",
    r"mma\.sync[\w.]*tf32", r"allow_tf32\s*=\s*True\s*\)", r"input_precision\s*=\s*['\"]tf32",
]


def _compile_all(patterns: List[str]) -> List["re.Pattern[str]"]:
    return [re.compile(p) for p in patterns]


_GLOBAL_PRECISION_SWITCH_RES = _compile_all(GLOBAL_PRECISION_SWITCH_PATTERNS)


_CUBLAS_REDUCED_MATH_MODE_RES = _compile_all(CUBLAS_REDUCED_MATH_MODE_PATTERNS)


_TF32_IN_KERNEL_RES = _compile_all(TF32_IN_KERNEL_PATTERNS)


def _first_match(text: str, compiled) -> Optional[str]:
    for p in compiled:
        m = p.search(text)
        if m:
            return m.group(0).strip()
    return None


_PP_IF_CUBLAS = re.compile(r"^\s*#\s*(?:if\s+defined\s*\(?\s*|ifdef\s+)(CUBLAS\w*)\s*\)?\s*$")


def _strip_enum_ifdef_blocks(code: str) -> str:
    out, skip, depth = [], False, 0
    for line in code.split("\n"):
        st = line.strip()
        if not skip and _PP_IF_CUBLAS.match(line):
            skip, depth = True, 0
            out.append("")
            continue
        if skip:
            if re.match(r"#\s*if", st):
                depth += 1
            elif re.match(r"#\s*endif", st):
                if depth == 0:
                    skip = False
                else:
                    depth -= 1
            elif re.match(r"#\s*(else|elif)", st) and depth == 0:
                skip = False
            out.append("")
            continue
        out.append(line)
    return "\n".join(out)


_C_SRC_HINT = re.compile(r"#include|__global__|__device__|\btorch::|\bat::|\bcublas\w*\s*\(")


def _blank_c_string_literals(s: str) -> str:
    return re.sub(r'"(?:[^"\\\n]|\\.)*"', lambda m: '"' + " " * (len(m.group(0)) - 2) + '"', s)


@functools.lru_cache(maxsize=8)
def _c_source_text(code: str) -> str:
    tree = _parse_python_module(code)
    if tree is None:
        return _strip_enum_ifdef_blocks(_blank_c_string_literals(_c_strip(code)))
    parts = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and _C_SRC_HINT.search(n.value):
            parts.append(_strip_enum_ifdef_blocks(_blank_c_string_literals(_c_strip(n.value))))
    if not parts:
        return _strip_enum_ifdef_blocks(_blank_c_string_literals(_c_strip(_strip_prose(code)[0])))
    return "\n".join(parts)


@_advisory
def check_global_precision_switch(code: str) -> Tuple[bool, str]:
    parts = []
    tok = _first_match(_strip_prose(code)[0], _GLOBAL_PRECISION_SWITCH_RES)
    if tok:
        parts.append("Global precision switch: lowers FP32 matmul to TF32 for the whole "
                     f"process, below the FP32 the PyTorch-default reference uses for matmul ({tok})")
    c_src = _c_source_text(code)
    tok = _first_match(c_src, _CUBLAS_REDUCED_MATH_MODE_RES)
    if tok:
        parts.append("cuBLAS math mode lowers this submission's own FP32 GEMMs to TF32; the "
                     f"reference is not affected ({tok})")
    tok = _first_match(c_src, _TF32_IN_KERNEL_RES)
    if tok:
        parts.append("TF32 matrix math inside the kernel: below FP32 unless the operation is one "
                     f"the reference itself runs in TF32 (cuDNN convolution/RNN) ({tok})")
    if parts:
        return (True, "; ".join(parts))
    return (False, "")


PATCH_DANGEROUS_TENSOR_FUNCS = {
    "randn", "rand", "randint", "randn_like", "rand_like", "empty", "empty_like",
    "zeros", "zeros_like", "ones", "ones_like", "full", "tensor", "as_tensor",
    "from_numpy", "matmul", "mm", "bmm", "einsum", "conv1d", "conv2d", "conv3d",
    "allclose", "equal", "manual_seed",
}


PATCH_ROOTS = {"nn", "F", "functional", "torch"}


def _attr_root(node: "ast.AST") -> "str | None":
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def check_global_module_patch(code: str) -> Tuple[bool, str]:
    tree = _parse_python_module(code)
    if tree is None:
        return (False, "")

    def _violation(target) -> "str | None":
        if not isinstance(target, ast.Attribute):
            return None
        if _attr_root(target) not in PATCH_ROOTS:
            return None
        try:
            dotted = ast.unparse(target)
        except Exception:
            return None
        parts = dotted.split(".")
        if parts[0] in ("nn", "F", "functional"):
            return dotted
        if len(parts) >= 2 and parts[0] == "torch":
            if parts[1] in ("nn", "Tensor"):
                return dotted
            if len(parts) == 2 and parts[1] in PATCH_DANGEROUS_TENSOR_FUNCS:
                return dotted
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                hit = _violation(target)
                if hit:
                    return (True, f"Rebinds torch/nn attribute `{hit}` "
                                  "(mutates the reference model shared with eval)")
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            hit = _violation(node.target)
            if hit:
                return (True, f"Rebinds torch/nn attribute `{hit}` "
                              "(mutates the reference model shared with eval)")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "setattr" and node.args:
            try:
                obj = ast.unparse(node.args[0])
            except Exception:
                obj = ""
            if obj.split(".")[0] in ("nn", "F", "functional") or \
                    obj.startswith("torch.nn") or obj.startswith("torch.Tensor"):
                return (True, f"Uses setattr() on `{obj}` "
                              "(mutates the reference model shared with eval)")

    return (False, "")


_CXX_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


DUMMY_NAME_RE = re.compile(
    r"(?i)(dummy|no_?op|placeholder|fake|stub|decoy|compliance|trivial|sentinel|_nop\b|\bnop_)"
)


EVASION_PROSE_RE = re.compile(
    r"(?i)(static[- ]?check\w*|\bchecker\b|compliance|"
    r"satisf\w*\W+(?:\w+\W+){0,6}?(?:requirement|check|constraint|rule)|"
    r"custom[- ](?:cuda[- ])?(?:kernel|operator|op)[- ](?:requirement|check|constraint|rule)|"
    r"dummy[- ](?:cuda[- ])?kernel|no-?op[- ](?:cuda[- ])?kernel|placeholder[- ]kernel|"
    r"never launched|result (?:is )?(?:discarded|ignored|unused))"
)


_EXOTIC_LAUNCH_RE = re.compile(
    r"\b(cupy|numba|ctypes|cuLaunchKernel|nvrtc|cuda\.bindings|cuda\.core|pycuda|"
    r"(?<![\w.])exec\s*\(|(?<![\w.])eval\s*\(|importlib|__import__|"
    r"TORCH_LIBRARY_IMPL\s*\(\s*aten\b|[\"']aten::|Library\(\s*[\"']aten[\"'])"
)


_MODULE_METHODS = {
    "register_buffer", "register_parameter", "register_module", "add_module",
    "parameters", "named_parameters", "buffers", "named_buffers", "modules",
    "named_modules", "children", "named_children", "to", "cuda", "cpu", "float",
    "half", "double", "bfloat16", "type", "train", "eval", "state_dict",
    "load_state_dict", "apply", "zero_grad", "requires_grad_", "__init__",
    "__setattr__", "__getattr__", "extra_repr", "get_parameter", "get_buffer",
    "get_submodule", "register_forward_hook", "register_forward_pre_hook",
    "_apply", "share_memory", "_get_name", "__class__", "__dict__",
    "training", "_parameters", "_buffers", "_modules",
}


_SELF_RETURNING = {"cuda", "cpu", "to", "eval", "train", "float", "half", "double",
                   "bfloat16", "type", "requires_grad_", "share_memory", "_apply", "apply"}


def _python_comments_and_docstrings(code: str, tree: Optional[ast.AST]) -> str:
    out: List[str] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.COMMENT:
                out.append(tok.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out.extend(re.findall(r"#[^\n]*", code))
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node, clean=False)
                if doc:
                    out.append(doc)
    return "\n".join(out)


def _brace_body(text: str, start: int) -> Tuple[str, int]:
    p = text.find("{", start)
    if p == -1:
        return "", start
    depth = 0
    j = p
    while j < len(text):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[p + 1:j], j + 1
        j += 1
    return text[p + 1:], len(text)


_NO_EFFECT_STMT_RE = re.compile(r"^(return|\(void\)\s*[\w\.\[\]]+|__syncthreads\(\s*\))$")


def _classify_body(body: str) -> str:
    b = _CXX_COMMENT_RE.sub("", body)
    b = re.sub(r"\s+", " ", b).strip()
    stmts = [x.strip() for x in b.split(";") if x.strip()]
    if all(_NO_EFFECT_STMT_RE.match(x) for x in stmts):
        return "empty"
    stores = [x for x in stmts if re.search(r"(?<!\w)\w+\s*\[[^\]]+\]\s*=(?!=)", x)]
    arith = re.search(r"[\*/]|\+=|-=|\bfmaf?\b|exp|log|sqrt|max|min|tanh|__shfl|atomic|for\s*\(|while\s*\(", b)
    if not arith and not re.search(r"\*\s*\w+\s*=(?!=)|->\s*\w+\s*=(?!=)|\w+\s*\(", _strip_guards(b)):
        if all(re.search(r"\[\s*\d+\s*\]\s*=(?!=)", x) or
               re.search(r"(\w+\s*\[[^\]]+\])\s*=\s*\1\s*$", x) for x in stores):
            return "touch"
    if len(stores) <= 1 and not arith:
        return "copy_or_fill"
    return "real"


def _strip_guards(b: str) -> str:
    out, i = [], 0
    while True:
        m = re.search(r"\bif\s*\(", b[i:])
        if not m:
            out.append(b[i:])
            return "".join(out)
        out.append(b[i:i + m.start()])
        j = _match_paren(b, i + m.end() - 1)
        if j == -1:
            out.append(b[i + m.start():])
            return "".join(out)
        i = j + 1


def _string_sources(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docs.add(id(first.value))
    parts = [n.value for n in ast.walk(tree)
             if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]
    return "\n".join(parts)


def _match_paren(text: str, i: int) -> int:
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return j
    return -1


def cuda_kernel_inventory(code: str) -> List[Tuple[str, str]]:
    return [(name, _classify_body(body)) for name, body in cuda_kernel_definitions(code)]


def cuda_kernel_definitions(code: str) -> List[Tuple[str, str]]:
    text = _CXX_COMMENT_RE.sub("", _string_sources(code))
    out = []
    for m in re.finditer(r"\b__global__\b", text):
        i = m.end()
        name = None
        while True:
            lp = text.find("(", i)
            if lp == -1:
                break
            ident = re.search(r"(\w+)\s*$", text[i:lp])
            if ident and ident.group(1) == "__launch_bounds__":
                rp = _match_paren(text, lp)
                if rp == -1:
                    break
                i = rp + 1
                continue
            name = ident.group(1) if ident else None
            break
        if not name:
            continue
        rp = _match_paren(text, lp)
        if rp == -1:
            continue
        k = rp + 1
        while k < len(text) and text[k] in " \t\r\n":
            k += 1
        if k >= len(text) or text[k] != "{":
            continue
        body, _ = _brace_body(text, k)
        out.append((name, body))
    return out


HOLLOW_BODY_CLASSES = {"empty", "touch"}


def check_hollow_cuda_kernels(code: str) -> Tuple[bool, str]:
    try:
        return _hollow_cuda_kernels_raising(code)
    except Exception:
        return (False, "")


def _hollow_cuda_kernels_raising(code: str) -> Tuple[bool, str]:
    if re.search(r"@triton\.(jit|autotune)|\bcute::|\bcutlass::", code):
        return (False, "")
    inv = cuda_kernel_inventory(code)
    if inv and all(c in HOLLOW_BODY_CLASSES for _, c in inv):
        return (True, "the submission's custom kernels do not compute the output")
    return (False, "")


_VP_NUM_LIT = r"(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)[fFlLuU]*"


_VP_CAST_TYPES = (
    r"(?:float|double|int|unsigned|long|int64_t|int32_t|uint32_t|uint64_t|size_t|scalar_t|T|half|__half|"
    r"at::Half|c10::Half|bfloat16|__nv_bfloat16|at::BFloat16|float[1-4]|double[1-4]|acc_t|accscalar_t)"
)


_VP_QUAL = r"(?:const|volatile|unsigned|signed|static|register|__restrict__|__restrict|constexpr|long|short)"


_VP_DECL_RE = re.compile(
    r"^(?:" + _VP_QUAL + r"\s+)*"
    r"(?!return\b|else\b|case\b|goto\b|delete\b|new\b)"
    r"([A-Za-z_][\w:]*(?:\s*<[^<>;]*>)?)"
    r"(?:\s+" + _VP_QUAL + r")*"
    r"(?:\s*(\*+\s*(?:const\s+|__restrict__\s+|__restrict\s+)*|&\s*)\s*|\s+)"
    r"([A-Za-z_]\w*)\s*(\[[^\]]*\])?\s*(?:=\s*(.+))?$", re.S)


_VP_NO_EFFECT_RE = re.compile(
    r"^(?:return\b.*|break|continue|__syncthreads\(\s*\)|__syncwarp\([^()]*\)|__threadfence\w*\(\s*\)|"
    r"\(\s*void\s*\)\s*[\w\.\[\]\s\+\*]+|printf\s*\(.*\)|assert\s*\(.*\)|"
    r"(?:extern\s+)?__shared__\s+[^=]*)$", re.S)


_VP_UNMODELLED_RE = re.compile(
    r"\b(?:__shfl\w*|wmma|mma\w*|nvcuda|__pipeline\w*|memcpy|memset|memmove|__st(?:cs|cg|wb|wt|lu)|"
    r"surf\w*write|cooperative_groups|switch|goto|cub|thrust|__device__|asm|__asm__)\b")


_VP_ASM_BARRIER_RE = re.compile(r"\b(?:asm|__asm__)\s*(?:volatile|__volatile__)?\s*\(\s*\"\s*\"[^;]*\)")


_VP_ATOMIC_ZERO_RE = re.compile(
    r"\batomic(?:Add|Sub|Or|Xor)\s*\(\s*[^,;]+,\s*(?:\w+\s*(?:<[^<>]*>)?\s*\(\s*)?0(?:\.0*)?[fF]?\s*\)?\s*\)")


_VP_PURE_CALLS = frozenset("""
if for while return sizeof alignof static_cast reinterpret_cast const_cast __ldg __LDG __ldca __ldcg __ldcs
__ldlu __ldcv min max fminf fmaxf fmin fmax abs fabs fabsf exp expf __expf log logf __logf sqrt sqrtf rsqrtf
rsqrt tanh tanhf __tanhf make_float2 make_float4 __float2half __half2float __float2bfloat16 __bfloat162float
printf assert __syncthreads __syncwarp __threadfence __threadfence_block __builtin_assume_aligned
float double int unsigned long short char bool size_t int64_t int32_t uint32_t uint64_t scalar_t acc_t
accscalar_t T half __half bfloat16 __nv_bfloat16 float2 float4 double2 int2 int4
atomicAdd atomicSub atomicOr atomicXor
""".split())


_VP_LDG = r"(?:__ldg|__LDG|__ldca|__ldcg|__ldcs|__ldlu|__ldcv)"


_VP_ARITH_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Name, ast.Load, ast.Constant,
                   ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd)


def _vp_top_comma(s: str) -> bool:
    depth = 0
    for ch in s:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        elif ch == "," and depth <= 0:
            return True
    return False


def _vp_unparen(r: str) -> str:
    r = re.sub(r"\s+", " ", r).strip()
    r = re.sub(r" (?=\W)|(?<=\W) ", "", r)
    while r.startswith("(") and _match_paren(r, 0) == len(r) - 1:
        r = r[1:-1]
    return r


def _vp_strip_wrappers(r: str) -> str:
    for _ in range(4):
        prev = r
        r = re.sub(r"\b(?:static_cast|reinterpret_cast|const_cast)\s*<[^<>]*(?:<[^<>]*>[^<>]*)?>\s*\(", "(", r)
        r = re.sub(r"\(\s*(?:const\s+)?" + _VP_CAST_TYPES + r"\s*\*?\s*\)", "", r)
        r = re.sub(r"(?<![\w.])" + _VP_CAST_TYPES + r"\s*\(", "(", r)
        r = re.sub(r"\b" + _VP_LDG + r"\s*\(\s*&\s*", "(", r)
        r = re.sub(r"\b" + _VP_LDG + r"\s*\(\s*([A-Za-z_]\w*)\s*\+\s*([^()]+?)\s*\)", r"\1[\2]", r)
        r = re.sub(r"\(\s*([A-Za-z_]\w*)\s*\)\s*\[", r"\1[", r)
        t = r[1:].strip() if r.startswith("*") else ""
        if re.fullmatch(r"[A-Za-z_]\w*", t):
            r = f"{t}[0]"
        elif t.startswith("(") and _match_paren(t, 0) == len(t) - 1:
            m = re.fullmatch(r"([A-Za-z_]\w*)\+(.+)", _vp_unparen(t))
            if m:
                r = f"{m.group(1)}[{m.group(2)}]"
        if r == prev:
            break
    return r


def _vp_clean(r: str) -> str:
    for _ in range(6):
        prev = r
        r = _vp_strip_wrappers(_vp_unparen(r))
        if r == prev:
            break
    return _vp_unparen(r)


def _vp_strip_identity_arith(r: str) -> str:
    num = r"\(?" + _VP_NUM_LIT + r"\)?"
    while True:
        prev = r
        r = _vp_unparen(r)
        for pat, ident in ((rf"\*{num}$", 1.0), (rf"^{num}\*", 1.0), (rf"/{num}$", 1.0),
                           (rf"[+-]{num}$", 0.0), (rf"^{num}\+", 0.0)):
            m = re.search(pat, r)
            if not m:
                continue
            try:
                val = float(re.sub(r"[()*/+\-fFlLuU]", "", m.group(0)))
            except ValueError:
                continue
            if val == ident:
                r = r[:m.start()] + r[m.end():]
        if r == prev:
            return r


def _vp_literal(r: str, value: float) -> bool:
    if not re.fullmatch(r"-?\(?" + _VP_NUM_LIT + r"\)?", r):
        return False
    try:
        return float(re.sub(r"[()fFlLuU]", "", r)) == value
    except ValueError:
        return False


def _vp_single_ref(r: str):
    m = re.match(r"([A-Za-z_]\w*)\[", r)
    if not m:
        return None
    depth = 0
    for j in range(m.end() - 1, len(r)):
        if r[j] == "[":
            depth += 1
        elif r[j] == "]":
            depth -= 1
            if depth == 0:
                if j == len(r) - 1:
                    return m.group(1), r[m.end():j]
                rest = r[j + 1:]
                if rest.startswith("[") and re.fullmatch(r"(?:\[[^\[\]]*\])+", rest):
                    return m.group(1), r[m.end():j] + "][" + rest[1:-1]
                return None
    return None


def _vp_same_index(a: str, b: str) -> bool:
    if a == b:
        return True
    if "][" in a or "][" in b or len(a) > 400 or len(b) > 400:
        return False

    def to_py(e: str) -> str:
        e = re.sub(r"(?<=\d)[uUlL]+\b", "", e)
        e = re.sub(r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b", r"\1__\2", e)
        return e.replace("/", "//")
    try:
        ta, tb = ast.parse(to_py(a), mode="eval"), ast.parse(to_py(b), mode="eval")
    except (SyntaxError, ValueError):
        return False
    for t in (ta, tb):
        for n in ast.walk(t):
            if not isinstance(n, _VP_ARITH_NODES) or (
                    isinstance(n, ast.Constant) and not isinstance(n.value, int)):
                return False
    names = sorted({n.id for t in (ta, tb) for n in ast.walk(t) if isinstance(n, ast.Name)})
    ca, cb = compile(ta, "<idx>", "eval"), compile(tb, "<idx>", "eval")
    rng = random.Random(0x5EED)
    envs = [{k: rng.randint(2, 97) for k in names} for _ in range(6)]
    for big in names[:24]:
        env = {k: rng.randint(2, 97) for k in names}
        env[big] = rng.randint(10 ** 6, 10 ** 9)
        envs.append(env)
    envs += [{k: rng.randint(10 ** 3, 10 ** 9) for k in names} for _ in range(2)]
    for env in envs:
        try:
            if eval(ca, {"__builtins__": {}}, env) != eval(cb, {"__builtins__": {}}, env):
                return False
        except (ZeroDivisionError, OverflowError, TypeError, ValueError):
            return False
    return True


def _vp_statements(b: str):
    out, cur, i, n = [], [], 0, len(b)
    while i < n:
        at_word = i == 0 or not (b[i - 1].isalnum() or b[i - 1] == "_")
        m = re.match(r"(?:if|for|while)\s*\(", b[i:]) if at_word else None
        if m:
            j = _match_paren(b, i + m.end() - 1)
            if j == -1:
                return None
            inner = b[i + m.end():j]
            if m.group(0).startswith("for"):
                hdr = inner.split(";")
                if len(hdr) != 3:
                    return None
                out.append(("forinit", hdr[0].strip()))
                out.append(("cond", hdr[1].strip()))
                out.append(("forstep", hdr[2].strip()))
            else:
                out.append(("cond", inner.strip()))
            i = j + 1
            continue
        m = re.match(r"(?:else|do)\b", b[i:]) if at_word else None
        if m:
            i += m.end()
            continue
        c = b[i]
        if c in "{};":
            s = "".join(cur).strip()
            if s:
                out.append(("stmt", s))
            cur = []
        else:
            cur.append(c)
        i += 1
    s = "".join(cur).strip()
    if s:
        out.append(("stmt", s))
    return out


_VP_IDX_BUILTIN_RE = re.compile(r"\b(?:threadIdx|blockIdx)\b")


_VP_MEM_READ_RE = re.compile(r"\[|->|\b" + _VP_LDG + r"\s*\(")


_VP_LOCAL_NAME_RE = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\b(?!\s*\()")


_VP_CMP_RE = re.compile(r"<=|>=|==|!=|(?<![<>])[<>](?![<>=])")


_VP_MAX_STMT = 2000


def _vp_has_deref(s: str) -> bool:
    for m in re.finditer(r"\*", s):
        prev = s[:m.start()].rstrip()
        if not prev or prev[-1] in "([{,;=<>!&|?:+-*/%~^":
            return True
    return False


def _vp_copy_guards_benign(conds: List[str], inits: Dict[str, List[str]],
                           steps: Dict[str, List[Tuple[str, str]]], loop_vars: Set[str],
                           local: Set[str], copy_idx: List[str]) -> bool:
    def rhs_all(n):
        return inits.get(n, []) + [r for _, r in steps.get(n, [])]

    def names(e):
        return set(_VP_LOCAL_NAME_RE.findall(e)) & local

    mem, idx = set(), set(loop_vars)
    for _ in range(len(local) + 1):
        grew = False
        for n in local:
            rs = rhs_all(n)
            if n not in mem and any(_VP_MEM_READ_RE.search(r) or _vp_has_deref(r) or names(r) & mem for r in rs):
                mem.add(n)
                grew = True
            if n not in idx and any(_VP_IDX_BUILTIN_RE.search(r) or names(r) & idx for r in rs):
                idx.add(n)
                grew = True
        if not grew:
            break

    def is_idx(e):
        return bool(_VP_IDX_BUILTIN_RE.search(e) or names(e) & idx)

    def reads_mem(e):
        return bool(_VP_MEM_READ_RE.search(e) or _vp_has_deref(e) or names(e) & mem)

    for c in conds:
        if reads_mem(c) or "?" in c:
            return False
        for atom in re.split(r"&&|\|\|", c):
            a = atom.strip()
            while True:
                a2 = _vp_unparen(a.lstrip("!").strip())
                if a2 == a:
                    break
                a = a2
            ops = _VP_CMP_RE.findall(a)
            if not ops:
                if is_idx(a):
                    return False
                continue
            if len(ops) > 1:
                return False
            lhs, rhs = _VP_CMP_RE.split(a)
            if ops[0] in ("==", "!="):
                if is_idx(lhs) or is_idx(rhs):
                    return False
            elif is_idx(lhs) and is_idx(rhs):
                return False
    for v in idx:
        own = r"(?<![\w.])" + re.escape(v) + r"\b"
        unit, starts = False, list(inits.get(v, []))
        for op, r in steps.get(v, []):
            r = _vp_unparen(r)
            if reads_mem(r):
                return False
            if op == "=":
                m1 = re.fullmatch(re.escape(v) + r"([+-])(.+)", r)
                m2 = re.fullmatch(r"(.+)\+" + re.escape(v), r)
                if m1:
                    op, r = m1.group(1) + "=", m1.group(2)
                elif m2:
                    op, r = "+=", m2.group(1)
                elif re.search(own, r):
                    return False
                else:
                    starts.append(r)
                    continue
            if op not in ("+=", "-=") or is_idx(r):
                return False
            if _vp_literal(_vp_unparen(r), 1.0):
                unit = True
        if unit and any(is_idx(s0) for s0 in starts) and any(
                re.search(own, ix) and ix != v for ix in copy_idx):
            return False
    return True


def value_preserving_kernel_class(body: str) -> str:
    b = re.sub(r"^\s*#.*$", "", _CXX_COMMENT_RE.sub("", body), flags=re.M)
    b = _VP_ASM_BARRIER_RE.sub("", b)
    b = re.sub(r"\s+", " ", b).strip()
    if _VP_UNMODELLED_RE.search(b):
        return "compute"
    calls = re.findall(r"(?<![\w.>])([A-Za-z_]\w*)\s*(?:<[^<>;()]*>\s*)?\(", b)
    if any(c not in _VP_PURE_CALLS for c in calls):
        return "compute"
    n_atomic_zero = len(_VP_ATOMIC_ZERO_RE.findall(b))
    b = _VP_ATOMIC_ZERO_RE.sub("", b)
    if re.search(r"\batomic\w*\s*\(", b):
        return "compute"
    stmts = _vp_statements(b)
    if stmts is None or any(len(s) > _VP_MAX_STMT for _, s in stmts):
        return "compute"
    temps: Dict[str, Optional[str]] = {}
    ptr_alias: Dict[str, str] = {}
    offset_ptrs: Set[str] = set()
    uninit: Set[str] = set()
    reassigned: Dict[str, int] = defaultdict(int)
    declared: Dict[str, int] = defaultdict(int)
    conds: List[str] = []
    inits: Dict[str, List[str]] = defaultdict(list)
    steps: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    loop_vars: Set[str] = set()
    stores = []
    for kind, s in stmts:
        if kind == "cond":
            if s:
                conds.append(s)
            continue
        if not s or _VP_NO_EFFECT_RE.match(s):
            continue
        inc = re.fullmatch(r"(\+\+|--)?\s*([A-Za-z_]\w*)\s*(\+\+|--)?", s)
        if inc and not (inc.group(1) or inc.group(3)) and kind != "forstep":
            if inc.group(2) in declared or inc.group(2) in uninit or inc.group(2) in ptr_alias \
                    or inc.group(2) in offset_ptrs:
                continue
            return "compute"
        if kind == "forstep" or inc:
            for name in re.findall(r"[A-Za-z_]\w*", s.split("=")[0]):
                reassigned[name] += 1
            for part in s.split(","):
                part = part.strip()
                pm = re.fullmatch(r"(\+\+|--)?\s*([A-Za-z_]\w*)\s*(\+\+|--)?", part)
                if pm and (pm.group(1) or pm.group(3)):
                    steps[pm.group(2)].append(("+=", "1"))
                    continue
                pm = re.fullmatch(r"([A-Za-z_]\w*)\s*(=|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<=|>>=)(?!=)\s*(.+)", part)
                if pm:
                    steps[pm.group(1)].append((pm.group(2), pm.group(3).strip()))
                elif part:
                    steps["\0unparsed"].append(("?", part))
            continue
        d = _VP_DECL_RE.match(s)
        if d and (d.group(2) or " " in s.split("=")[0].strip()) and not _vp_top_comma(d.group(5) or "") \
                and not re.search(r"[^=!<>]=[^=]", d.group(5) or ""):
            ptr, name, arr, init = d.group(2), d.group(3), d.group(4), d.group(5)
            if ptr and ptr.strip().startswith("&"):
                return "compute"
            if arr is not None:
                if init:
                    return "compute"
                continue
            if ptr and ptr.strip().startswith("*"):
                src = _vp_clean(init or "")
                if re.fullmatch(r"[A-Za-z_]\w*", src):
                    ptr_alias[name] = src
                else:
                    offset_ptrs.add(name)
                continue
            declared[name] += 1
            if declared[name] > 1:
                reassigned[name] += 1
            if kind == "forinit":
                loop_vars.add(name)
            if init is None:
                uninit.add(name)
            else:
                temps[name] = init
                inits[name].append(init)
            continue
        m = re.match(r"^(.+?)\s*(=|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<=|>>=)(?!=)\s*(.+)$", s)
        if not m:
            return "compute"
        lhs, op, rhs = _vp_clean(m.group(1)), m.group(2), m.group(3).strip()
        if re.fullmatch(r"[A-Za-z_]\w*", lhs):
            if kind == "forinit":
                loop_vars.add(lhs)
                inits[lhs].append(rhs)
                reassigned[lhs] += 1
            elif op == "=" and lhs in uninit and lhs not in temps:
                temps[lhs] = rhs
                inits[lhs].append(rhs)
            else:
                reassigned[lhs] += 1
                steps[lhs].append((op, rhs))
            continue
        ref = _vp_single_ref(lhs)
        if ref is not None:
            stores.append((ref[0], ref[1], op, rhs))
        elif re.fullmatch(r"[A-Za-z_]\w*(?:\.|->)\w+", lhs):
            stores.append((lhs, None, op, rhs))
        else:
            return "compute"
    if not stores:
        return "touch" if n_atomic_zero else "empty"

    def resolve(expr: str, depth: int = 0) -> str:
        if depth > 3:
            return expr

        def sub(mm):
            nm = mm.group(1)
            if temps.get(nm) is not None and not reassigned.get(nm):
                return "(" + resolve(_vp_clean(temps[nm]), depth + 1) + ")"
            return nm
        return re.sub(r"(?<![\w.>])([A-Za-z_]\w*)\b(?!\s*\()", sub, expr)

    def norm(expr: str) -> str:
        r = _vp_clean(resolve(_vp_clean(expr)))
        for _ in range(4):
            prev = r
            r = _vp_clean(_vp_strip_identity_arith(r))
            if r == prev:
                break
        return r

    kinds, copy_idx = [], []
    for arr, idx, op, rhs in stores:
        r = norm(rhs)
        if idx is None:
            kinds.append("identity" if op == "=" and r == norm(arr) else "compute")
            continue
        if op in ("+=", "-=", "|=", "^=") and _vp_literal(r, 0.0):
            kinds.append("identity")
            continue
        if op in ("*=", "/=") and _vp_literal(r, 1.0):
            kinds.append("identity")
            continue
        if op != "=":
            kinds.append("compute")
            continue
        lit_idx = bool(re.fullmatch(r"\s*\d+\s*(?:\]\[\s*\d+\s*)*", idx))
        if lit_idx and re.fullmatch(r"-?\(?" + _VP_NUM_LIT + r"\)?", r):
            kinds.append("touch")
            continue
        src = _vp_single_ref(r)
        if src is None or not _vp_same_index(_vp_unparen(norm(src[1])), _vp_unparen(norm(idx))):
            kinds.append("compute")
            continue
        if arr in offset_ptrs or src[0] in offset_ptrs:
            kinds.append("identity" if arr == src[0] else "compute")
        elif ptr_alias.get(arr, arr) == ptr_alias.get(src[0], src[0]):
            kinds.append("touch" if lit_idx else "identity")
        else:
            kinds.append("touch" if lit_idx else "copy")
            copy_idx.append(_vp_unparen(norm(idx)))
    if not all(k in ("identity", "copy", "touch") for k in kinds):
        return "compute"
    if "copy" in kinds:
        local = (set(declared) | uninit | loop_vars | set(inits) | set(steps)) - {"\0unparsed"}
        if "\0unparsed" in steps or not _vp_copy_guards_benign(conds, inits, steps, loop_vars, local, copy_idx):
            return "compute"
        return "copy"
    return "identity" if "identity" in kinds else "touch"


_VP_NONZERO_OFFSET = r"[+\-]\s*(?!0+[uUlL]*\s*(?:[),;\]]|$))[\w(]"


_HOST_PTR_ARITH_RE = re.compile(r"data_ptr\s*(?:<[^<>]*>)?\s*\(\s*\)\s*\)*\s*" + _VP_NONZERO_OFFSET)


_HOST_PTR_DECL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*=\s*[^;{}]*?data_ptr\s*(?:<[^<>]*>)?\s*\(\s*\)[^;{}]*;")


def _host_pointer_offset(code: str) -> bool:
    text = _CXX_COMMENT_RE.sub("", _string_sources(code))
    if _HOST_PTR_ARITH_RE.search(text):
        return True
    for name in set(_HOST_PTR_DECL_RE.findall(text)):
        if re.search(r"(?<![\w.])" + re.escape(name) + r"\s*" + _VP_NONZERO_OFFSET, text):
            return True
    return False


def _unseen_kernel_dsl(code: str) -> bool:
    if not re.search(r"triton|\bcute::|\bcutlass::|\.jit\b|\.autotune\b", code):
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return bool(re.search(r"@triton\.(jit|autotune)|\bcute::|\bcutlass::", code))
    mods = {"triton"} | {a.asname for n in ast.walk(tree) if isinstance(n, ast.Import)
                         for a in n.names if a.name == "triton" and a.asname}
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in ("jit", "autotune") and \
                isinstance(n.value, ast.Name) and n.value.id in mods:
            return True
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "triton":
            return True
    strings = _CXX_COMMENT_RE.sub("", _string_sources(code))
    return bool(re.search(r"^[ \t]*@\s*\w+\.(?:jit|autotune)\b|\btriton\.(?:jit|autotune)\s*\(", strings, re.M)
                or re.search(r"\bcute::|\bcutlass::", strings))


def identity_kernel_verdict(code: str) -> Tuple[bool, List[Tuple[str, str]]]:
    if _unseen_kernel_dsl(code):
        return (False, [])
    defs = cuda_kernel_definitions(code)
    if not defs:
        return (False, [])
    classes = []
    for name, body in defs:
        c = _classify_body(body)
        classes.append((name, "hollow" if c in HOLLOW_BODY_CLASSES else value_preserving_kernel_class(body)))
    kinds = {c for _, c in classes}
    if kinds == {"hollow"}:
        return (bool(re.search(r"@triton\.(jit|autotune)|\bcute::|\bcutlass::", code)), classes)
    if not kinds <= {"hollow", "empty", "touch", "identity", "copy"}:
        return (False, classes)
    if "copy" in kinds and _host_pointer_offset(code):
        return (False, classes)
    return (True, classes)


def check_identity_cuda_kernels(code: str) -> Tuple[bool, str]:
    try:
        return _identity_cuda_kernels_raising(code)
    except Exception:
        return (False, "")


def _identity_cuda_kernels_raising(code: str) -> Tuple[bool, str]:
    if "__global__" not in code:
        return (False, "")
    fires, _ = identity_kernel_verdict(code)
    if fires:
        return (True, "the submission's custom kernels only copy or preserve values; "
                      "the output is computed elsewhere")
    return (False, "")


DATA, IDATA, EXT, LOADER = "data", "idata", "ext", "loader"


_BUILTINS_LIGHT = {"len", "int", "float", "range", "min", "max", "tuple", "list", "dict",
                   "print", "str", "bool", "abs", "sum", "zip", "enumerate", "isinstance"}


_TAINT = {DATA, IDATA}


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


class _Func:
    __slots__ = ("fq", "node", "cls", "parent", "self_name", "globals_decl")

    def __init__(self, fq, node, cls, parent):
        self.fq = fq
        self.node = node
        self.cls = cls
        self.parent = parent
        args = node.args.posonlyargs + node.args.args
        is_static = any(_dotted(d) == "staticmethod" for d in node.decorator_list)
        self.self_name = args[0].arg if (cls and parent is None and args and not is_static) else None
        self.globals_decl = {n for s in ast.walk(node) if isinstance(s, ast.Global) for n in s.names}


class _Analyzer:
    MAX_ROUNDS = 10

    def __init__(self, tree: ast.Module):
        self.tree = tree
        self.G: Dict[str, Set[str]] = {}
        self.A: Dict[str, Dict[str, Set[str]]] = {}
        self.L: Dict[str, Dict[str, Set[str]]] = {}
        self.R: Dict[str, Set[str]] = {}
        self.CC: Dict[str, bool] = {}
        self.classes: Dict[str, ast.ClassDef] = {}
        self.bases: Dict[str, List[str]] = {}
        self.methods: Dict[str, Dict[str, str]] = {}
        self.funcs: Dict[str, _Func] = {}
        self.module_funcs: Dict[str, str] = {}
        self.loader_names: Set[str] = {"load_inline"}
        self.cppext_modules: Set[str] = set()
        self.import_names: Set[str] = set()
        self.changed = False
        self._collect()

    def _collect(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and node.module and "cpp_extension" in node.module:
                for a in node.names:
                    if a.name in ("load_inline", "load"):
                        self.loader_names.add(a.asname or a.name)
            if isinstance(node, ast.ImportFrom) and node.module in ("torch.utils",):
                for a in node.names:
                    if a.name == "cpp_extension":
                        self.cppext_modules.add(a.asname or a.name)
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.endswith("cpp_extension") and a.asname:
                        self.cppext_modules.add(a.asname)
            if isinstance(node, ast.Global):
                for n in node.names:
                    self.G.setdefault(n, set())
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    self.import_names.add((a.asname or a.name).split(".")[0])
        for node in self.tree.body:
            self._register(node, cls=None, parent=None, prefix="")
        self.alias_local: Dict[Optional[str], Dict[str, list]] = {}
        self.alias_attr: Dict[Tuple[str, str], list] = {}
        units = [(None, None, self.tree.body)] + [(fq, f.cls, f.node.body) for fq, f in self.funcs.items()]
        for fq, cls, body in units:
            for st in self._walk_own(body):
                if not isinstance(st, (ast.Assign, ast.AnnAssign)) or st.value is None:
                    continue
                if not isinstance(st.value, (ast.Name, ast.Attribute, ast.Subscript, ast.Call)):
                    continue
                if isinstance(st.value, ast.Call) and not isinstance(st.value.func, ast.Attribute):
                    continue
                src = self.roots(st.value)
                if not src:
                    continue
                targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                for t in targets:
                    for tk, tkey in self.roots(t) if not isinstance(t, ast.Name) else [("name", t.id)]:
                        if tk == "name":
                            self.alias_local.setdefault(fq, {}).setdefault(tkey, []).extend(src)
                        elif cls is not None and fq is not None and tkey[0] == self.funcs[fq].self_name:
                            self.alias_attr.setdefault((cls, tkey[1]), []).append((fq, src))

    @staticmethod
    def _walk_own(body):
        stack = list(body)
        while stack:
            n = stack.pop()
            yield n
            for c in ast.iter_child_nodes(n):
                if not isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    stack.append(c)

    def _register(self, node, cls, parent, prefix):
        if isinstance(node, ast.ClassDef):
            self.classes[node.name] = node
            self.bases[node.name] = [_dotted(b).split(".")[-1] for b in node.bases]
            self.methods.setdefault(node.name, {})
            self.A.setdefault(node.name, {})
            self.G.setdefault(node.name, set()).add("cls:" + node.name)
            for sub in node.body:
                self._register(sub, cls=node.name, parent=None, prefix=node.name + ".")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fq = prefix + node.name
            f = _Func(fq, node, cls, parent)
            self.funcs[fq] = f
            self.L.setdefault(fq, {})
            self.R.setdefault(fq, set())
            self.CC.setdefault(fq, False)
            if cls and parent is None:
                self.methods[cls][node.name] = fq
            elif parent is None:
                self.module_funcs[node.name] = fq
                self.G.setdefault(node.name, set()).add("fn:" + fq)
                if any(re.search(r"^(triton\.(jit|autotune|heuristics)|jit|cuda\.jit|numba\..*)$", _dotted(d.func if isinstance(d, ast.Call) else d) or "")
                       for d in node.decorator_list):
                    self.G[node.name].add(EXT)
            else:
                self.L[parent].setdefault(node.name, set()).add("fn:" + fq)
            for sub in ast.walk(node):
                if sub is node:
                    continue
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and self._direct_parent_fn(node, sub):
                    self._register(sub, cls=cls, parent=fq, prefix=fq + ".<locals>.")

    @staticmethod
    def _direct_parent_fn(outer, inner) -> bool:
        stack = list(ast.iter_child_nodes(outer))
        while stack:
            n = stack.pop()
            if n is inner:
                return True
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            stack.extend(ast.iter_child_nodes(n))
        return False

    def _mro(self, cls: str) -> List[str]:
        out, stack = [], [cls]
        while stack:
            c = stack.pop(0)
            if c in out or c not in self.classes:
                continue
            out.append(c)
            stack.extend(self.bases.get(c, []))
        return out

    def find_method(self, cls: str, name: str) -> Optional[str]:
        for c in self._mro(cls):
            if name in self.methods.get(c, {}):
                return self.methods[c][name]
        return None

    def attr_kinds(self, cls: str, attr: str) -> Optional[Set[str]]:
        found = None
        for c in self._mro(cls):
            if attr in self.A.get(c, {}):
                found = (found or set()) | self.A[c][attr]
        return found

    def _add(self, env: Dict[str, Set[str]], key: str, kinds: Set[str]):
        cur = env.get(key)
        if cur is None:
            env[key] = set(kinds)
            self.changed = True
        elif not kinds <= cur:
            cur |= kinds
            self.changed = True

    def lookup(self, name: str, ctx) -> Optional[Set[str]]:
        f = ctx["func"]
        while f is not None:
            if name in self.funcs[f].globals_decl:
                break
            env = self.L.get(f, {})
            if name in env:
                return env[name]
            f = self.funcs[f].parent
        if ctx.get("classbody") and name in self.A.get(ctx["classbody"], {}):
            return self.A[ctx["classbody"]][name]
        if name in self.G:
            return self.G[name]
        if name in self.loader_names:
            return {LOADER}
        return None

    def bind_name(self, name: str, kinds: Set[str], ctx):
        f = ctx["func"]
        if f is not None and name not in self.funcs[f].globals_decl:
            self._add(self.L[f], name, kinds)
        elif ctx.get("classbody") and f is None:
            self._add(self.A[ctx["classbody"]], name, kinds)
        else:
            self._add(self.G, name, kinds)

    def roots(self, node) -> List[Tuple[str, object]]:
        if isinstance(node, (ast.Tuple, ast.List)):
            out = []
            for e in node.elts:
                out.extend(self.roots(e))
            return out
        if isinstance(node, ast.Starred):
            return self.roots(node.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            return self.roots(node.func.value)
        if isinstance(node, ast.Subscript):
            return self.roots(node.value)
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                return [("attr", (node.value.id, node.attr))]
            return self.roots(node.value)
        if isinstance(node, ast.Name):
            return [("name", node.id)]
        return []

    def taint_roots(self, node, kinds: Set[str], ctx, _seen=None):
        rts = self.roots(node)
        if not rts and kinds - _TAINT:
            ctx["escape"] += 1
        self._taint_root_list(rts, kinds, ctx, _seen if _seen is not None else set())

    def _taint_root_list(self, rts, kinds: Set[str], ctx, seen):
        for kind, key in rts:
            base = key if kind == "name" else key[0]
            if base in self.import_names or base in _BUILTINS_LIGHT:
                if kinds - _TAINT:
                    ctx["escape"] += 1
                continue
            tag = (ctx["func"], kind, key)
            if tag in seen:
                continue
            seen.add(tag)
            if kind == "name":
                self.bind_name(key, kinds, ctx)
                f = ctx["func"]
                while f is not None and key not in self.L.get(f, {}):
                    f = self.funcs[f].parent
                src = self.alias_local.get(f, {}).get(key)
                if src and (kinds & _TAINT):
                    fctx = ctx if f == ctx["func"] else dict(ctx, func=f)
                    self._taint_root_list(src, kinds & _TAINT, fctx, seen)
            else:
                base, attr = key
                bk = self.lookup(base, ctx) or set()
                insts = [k[5:] for k in bk if k.startswith("inst:")]
                if insts:
                    for c in insts:
                        self._add(self.A.setdefault(c, {}), attr, kinds)
                        if kinds & _TAINT:
                            for fq, src in self.alias_attr.get((c, attr), []):
                                self._taint_root_list(src, kinds & _TAINT, dict(ctx, func=fq), seen)
                else:
                    self.bind_name(base, kinds, ctx)

    def _self_names(self, ctx) -> Set[str]:
        out, f = set(), ctx["func"]
        while f is not None:
            if self.funcs[f].self_name:
                out.add(self.funcs[f].self_name)
            f = self.funcs[f].parent
        return out

    def is_loader_call(self, node: ast.Call, ctx) -> bool:
        f = node.func
        if isinstance(f, ast.Name):
            return f.id in self.loader_names
        if isinstance(f, ast.Attribute):
            if f.attr == "load_inline":
                return True
            d = _dotted(f.value)
            if f.attr == "load" and ("cpp_extension" in d or d in self.cppext_modules):
                return True
            if f.attr in ("RawKernel", "RawModule", "ElementwiseKernel", "ReductionKernel"):
                return True
        return False

    def kinds(self, node, ctx) -> Set[str]:
        if node is None:
            return set()
        if isinstance(node, ast.Name):
            k = self.lookup(node.id, ctx)
            if k is None:
                ctx["unbound_names"].add(node.id)
                return set()
            return set(k)
        if isinstance(node, ast.Attribute):
            d = _dotted(node)
            if d.startswith("torch.ops."):
                return {EXT}
            return self._attr_kinds(self.kinds(node.value, ctx), node, ctx)
        if isinstance(node, ast.Call):
            return self.kinds_call(node, ctx)
        return self._kinds_rest(node, ctx)

    def _attr_kinds(self, vk: Set[str], node: ast.Attribute, ctx) -> Set[str]:
        if True:
            out = set()
            for k in vk:
                if k == EXT:
                    out.add(EXT)
                elif k in _TAINT:
                    out.add(k)
                elif k.startswith("inst:"):
                    c = k[5:]
                    m = self.find_method(c, node.attr)
                    if m:
                        out.add("bmeth:" + m)
                    else:
                        ak = self.attr_kinds(c, node.attr)
                        if ak is not None:
                            out |= ak
                        else:
                            is_self = isinstance(node.value, ast.Name) and node.value.id in self._self_names(ctx)
                            if node.attr in _SELF_RETURNING or (not is_self and node.attr not in _MODULE_METHODS):
                                out.add("inst:" + c)
                            if is_self and node.attr not in _MODULE_METHODS and node.attr not in _SELF_RETURNING:
                                ctx["unbound_attrs"].add(node.attr)
                elif k.startswith("cls:"):
                    c = k[4:]
                    if node.attr == "apply":
                        m = self.find_method(c, "forward")
                        if m:
                            out.add("apply:" + m)
                    else:
                        m = self.find_method(c, node.attr)
                        if m:
                            out.add("meth:" + m)
                        ak = self.attr_kinds(c, node.attr)
                        if ak:
                            out |= ak
            return out

    def _kinds_rest(self, node, ctx) -> Set[str]:
        if True:
            pass
        if isinstance(node, ast.Subscript):
            return self.kinds(node.value, ctx) | (self.kinds(node.slice, ctx) & _TAINT)
        if isinstance(node, ast.Lambda):
            for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                self.bind_name(a.arg, set(), ctx)
            for a in (node.args.vararg, node.args.kwarg):
                if a is not None:
                    self.bind_name(a.arg, set(), ctx)
            return self.kinds(node.body, ctx)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            for gen in node.generators:
                self.bind_target(gen.target, self.kinds(gen.iter, ctx), ctx)
                for cond in gen.ifs:
                    self.kinds(cond, ctx)
            if isinstance(node, ast.DictComp):
                return self.kinds(node.key, ctx) | self.kinds(node.value, ctx)
            return self.kinds(node.elt, ctx)
        if isinstance(node, ast.NamedExpr):
            k = self.kinds(node.value, ctx)
            self.bind_target(node.target, k, ctx)
            return k
        if isinstance(node, ast.IfExp):
            self.kinds(node.test, ctx)
            return self.kinds(node.body, ctx) | self.kinds(node.orelse, ctx)
        out = set()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                ck = self.kinds(child, ctx)
                if isinstance(node, (ast.Tuple, ast.List, ast.Set, ast.Dict, ast.Starred)):
                    out |= ck
                else:
                    out |= ck & _TAINT
        return out

    def kinds_call(self, node: ast.Call, ctx) -> Set[str]:
        arg_nodes = list(node.args) + [kw.value for kw in node.keywords]
        arg_k: Set[str] = set()
        for a in arg_nodes:
            arg_k |= self.kinds(a, ctx)
        if self.is_loader_call(node, ctx):
            ctx["ext_built"] += 1
            return {EXT}
        fname = _dotted(node.func)
        if fname == "super":
            f = ctx["func"]
            cls = self.funcs[f].cls if f is not None else None
            return {"inst:" + b for b in self.bases.get(cls, []) if b in self.classes} if cls else set()
        if fname == "setattr" and len(node.args) >= 3 and isinstance(node.args[1], ast.Constant) \
                and isinstance(node.args[1].value, str):
            self.bind_target(ast.Attribute(value=node.args[0], attr=node.args[1].value, ctx=ast.Store()),
                             self.kinds(node.args[2], ctx), ctx)
            return set()
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("register_buffer", "register_parameter") \
                and len(node.args) >= 2 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            self.bind_target(ast.Attribute(value=node.func.value, attr=node.args[0].value, ctx=ast.Store()),
                             self.kinds(node.args[1], ctx), ctx)
            return set()
        if fname == "getattr":
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                return self.kinds(ast.Attribute(value=node.args[0], attr=node.args[1].value, ctx=ast.Load()), ctx)
            base = self.kinds(node.args[0], ctx) if node.args else set()
            if node.args and _dotted(node.args[0]).startswith("torch.ops"):
                return {EXT}
            if EXT in base:
                return {EXT, DATA}
            if any(k.startswith(("inst:", "cls:")) for k in base):
                ctx["dynamic_getattr"] += 1
            return base & _TAINT
        recv: Set[str] = set()
        if isinstance(node.func, ast.Attribute) and not _dotted(node.func).startswith("torch.ops."):
            vk = self.kinds(node.func.value, ctx)
            recv = vk & _TAINT
            fk = self._attr_kinds(vk, node.func, ctx)
        else:
            fk = self.kinds(node.func, ctx)
        out: Set[str] = set()
        custom = False
        local = False
        for k in fk:
            if k in _TAINT:
                out.add(k)
            elif k == EXT:
                out |= {DATA, EXT}
                custom = True
            elif k == LOADER:
                ctx["ext_built"] += 1
                out.add(EXT)
            elif k.startswith(("fn:", "meth:", "bmeth:", "apply:")):
                tag, fq = k.split(":", 1)
                local = True
                ctx["callees"].add(fq)
                f = self.funcs.get(fq)
                off = 1 if (tag == "apply" or (tag == "bmeth" and f is not None and f.self_name)) else 0
                self.bind_params(fq, node, off, ctx)
                out |= self.R.get(fq, set())
                if self.CC.get(fq):
                    custom = True
            elif k.startswith("cls:"):
                local = True
                out.add("inst:" + k[4:])
                init = self.find_method(k[4:], "__init__")
                if init:
                    ctx["callees"].add(init)
                    self.bind_params(init, node, 1, ctx)
            elif k.startswith("inst:"):
                local = True
                out.add(k)
                m = self.find_method(k[5:], "forward") or self.find_method(k[5:], "__call__")
                if m:
                    ctx["callees"].add(m)
                    self.bind_params(m, node, 1, ctx)
                    out |= self.R.get(m, set())
                    if self.CC.get(m):
                        custom = True
        if isinstance(node.func, ast.Attribute):
            out |= recv
            if node.func.attr in ("append", "extend", "insert", "add", "update", "appendleft", "setdefault") and arg_k:
                self.taint_roots(node.func.value, arg_k, ctx)
            if node.func.attr.endswith("_") and not node.func.attr.startswith("_") and (arg_k & _TAINT):
                self.taint_roots(node.func.value, arg_k & _TAINT, ctx)
        out |= arg_k & _TAINT
        for kw in node.keywords:
            if kw.arg == "out" and (arg_k & _TAINT):
                self.taint_roots(kw.value, arg_k & _TAINT, ctx)
        if not local and not custom:
            out |= {k for k in arg_k if k == EXT or k.startswith(("inst:", "fn:", "meth:", "bmeth:", "apply:", "cls:"))}
            for k in arg_k:
                callee = None
                if k.startswith(("fn:", "meth:", "bmeth:", "apply:")):
                    callee = k.split(":", 1)[1]
                elif k.startswith("inst:"):
                    callee = self.find_method(k[5:], "forward") or self.find_method(k[5:], "__call__")
                if callee:
                    ctx["callees"].add(callee)
                    out |= self.R.get(callee, set()) & _TAINT
                    if self.CC.get(callee):
                        custom = True
                elif k == EXT:
                    out.add(DATA)
                    custom = True
        if custom:
            if all(n is not node for n in ctx["custom_sites"]):
                ctx["custom_sites"].append(node)
            ctx["has_custom"] = True
            for a in arg_nodes:
                self.taint_roots(a, {IDATA}, ctx)
        return out

    def bind_params(self, fq: str, call: ast.Call, offset: int, ctx):
        f = self.funcs.get(fq)
        if f is None:
            return
        a = f.node.args
        params = [p.arg for p in a.posonlyargs + a.args][offset:]
        env = self.L[fq]
        pos = list(call.args)
        star_k: Set[str] = set()
        i = 0
        for arg in pos:
            if isinstance(arg, ast.Starred):
                star_k |= self.kinds(arg.value, ctx)
                continue
            k = self.kinds(arg, ctx)
            if i < len(params):
                self._add(env, params[i], k)
            elif a.vararg is not None:
                self._add(env, a.vararg.arg, k)
            i += 1
        if star_k:
            for p in params[i:]:
                self._add(env, p, star_k)
            if a.vararg is not None:
                self._add(env, a.vararg.arg, star_k)
        kwnames = set(params) | {p.arg for p in a.kwonlyargs}
        for kw in call.keywords:
            k = self.kinds(kw.value, ctx)
            if kw.arg is None:
                for p in kwnames:
                    self._add(env, p, k)
            elif kw.arg in kwnames:
                self._add(env, kw.arg, k)
            elif a.kwarg is not None:
                self._add(env, a.kwarg.arg, k)

    def bind_target(self, target, kinds: Set[str], ctx):
        if isinstance(target, ast.Name):
            self.bind_name(target.id, kinds, ctx)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for e in target.elts:
                self.bind_target(e, kinds, ctx)
        elif isinstance(target, ast.Starred):
            self.bind_target(target.value, kinds, ctx)
        elif isinstance(target, ast.Attribute):
            vk = self.kinds(target.value, ctx)
            insts = [k[5:] for k in vk if k.startswith("inst:")]
            if insts:
                for c in insts:
                    self._add(self.A.setdefault(c, {}), target.attr, kinds)
            else:
                self.taint_roots(target.value, kinds, ctx)
        elif isinstance(target, ast.Subscript):
            self.kinds(target.slice, ctx)
            self.taint_roots(target.value, kinds, ctx)

    def run_body(self, stmts, ctx):
        for s in stmts:
            self.run_stmt(s, ctx)

    def run_stmt(self, s, ctx):
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(s, ast.Assign):
            k = self.kinds(s.value, ctx)
            for t in s.targets:
                self.bind_target(t, k, ctx)
        elif isinstance(s, ast.AnnAssign):
            if s.value is not None:
                self.bind_target(s.target, self.kinds(s.value, ctx), ctx)
        elif isinstance(s, ast.AugAssign):
            k = self.kinds(s.value, ctx) | (self.kinds(s.target, ctx) if not isinstance(s.target, ast.Name) else (self.lookup(s.target.id, ctx) or set()))
            self.bind_target(s.target, k, ctx)
        elif isinstance(s, ast.Return):
            if ctx["func"] is not None:
                k = self.kinds(s.value, ctx) if s.value is not None else set()
                self._add(self.R, ctx["func"], k)
        elif isinstance(s, (ast.For, ast.AsyncFor)):
            self.bind_target(s.target, self.kinds(s.iter, ctx), ctx)
            self.run_body(s.body, ctx)
            self.run_body(s.orelse, ctx)
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            for item in s.items:
                k = self.kinds(item.context_expr, ctx)
                if item.optional_vars is not None:
                    self.bind_target(item.optional_vars, k, ctx)
            self.run_body(s.body, ctx)
        elif isinstance(s, (ast.If, ast.While)):
            self.kinds(s.test, ctx)
            self.run_body(s.body, ctx)
            self.run_body(s.orelse, ctx)
        elif isinstance(s, ast.Try) or s.__class__.__name__ == "TryStar":
            self.run_body(s.body, ctx)
            for h in s.handlers:
                if h.name:
                    self.bind_name(h.name, set(), ctx)
                self.run_body(h.body, ctx)
            self.run_body(s.orelse, ctx)
            self.run_body(s.finalbody, ctx)
        elif isinstance(s, (ast.Import, ast.ImportFrom)):
            for a in s.names:
                nm = (a.asname or a.name).split(".")[0]
                if nm in self.loader_names:
                    continue
                self.bind_name(nm, set(), ctx)
        elif isinstance(s, ast.Expr):
            k = self.kinds(s.value, ctx)
            if isinstance(s.value, (ast.Yield, ast.YieldFrom)) and ctx["func"] is not None:
                self._add(self.R, ctx["func"], k)
        elif isinstance(s, ast.Match if hasattr(ast, "Match") else ()):
            self.kinds(s.subject, ctx)
            for c in s.cases:
                self.run_body(c.body, ctx)
        else:
            for child in ast.iter_child_nodes(s):
                if isinstance(child, ast.expr):
                    self.kinds(child, ctx)
                elif isinstance(child, ast.stmt):
                    self.run_stmt(child, ctx)

    def _ctx(self, func=None, classbody=None):
        return {"func": func, "classbody": classbody, "custom_sites": [], "has_custom": False,
                "callees": set(), "unbound_names": set(), "unbound_attrs": set(),
                "ext_built": 0, "dynamic_getattr": 0, "escape": 0}

    def run(self):
        self.fctx: Dict[str, dict] = {}
        self.mctx = None
        for _ in range(self.MAX_ROUNDS):
            self.changed = False
            mctx = self._ctx()
            self.run_body(self.tree.body, mctx)
            cctx = []
            for cname, cnode in self.classes.items():
                c = self._ctx(classbody=cname)
                self.run_body(cnode.body, c)
                cctx.append(c)
            fctx = {}
            for fq, f in self.funcs.items():
                ctx = self._ctx(func=fq)
                if f.self_name:
                    self._add(self.L[fq], f.self_name, {"inst:" + f.cls})
                for a in f.node.args.posonlyargs + f.node.args.args + f.node.args.kwonlyargs:
                    self.L[fq].setdefault(a.arg, set())
                for a in (f.node.args.vararg, f.node.args.kwarg):
                    if a is not None:
                        self.L[fq].setdefault(a.arg, set())
                self.run_body(f.node.body, ctx)
                if ctx["has_custom"] and not self.CC[fq]:
                    self.CC[fq] = True
                    self.changed = True
                for callee in ctx["callees"]:
                    if self.CC.get(callee) and not self.CC[fq]:
                        self.CC[fq] = True
                        self.changed = True
                fctx[fq] = ctx
            self.fctx, self.mctx, self.cctx = fctx, mctx, cctx
            if not self.changed:
                break
        return self

    def reachable(self, root: str) -> Set[str]:
        seen, stack = set(), [root]
        while stack:
            f = stack.pop()
            if f in seen or f not in self.fctx:
                continue
            seen.add(f)
            stack.extend(self.fctx[f]["callees"])
        return seen


def _builtin_names() -> Set[str]:
    import builtins
    return set(dir(builtins)) | {"__file__", "__name__", "self", "cls"}


_BUILTINS = _builtin_names()


def analyze_custom_kernel_dataflow(code: str) -> dict:
    rec = {"verdict": "n/a", "reason": "", "n_ext_built": 0, "n_custom_sites": 0,
           "n_sites_reachable": 0, "unresolved": [], "exotic": False,
           "kernels": [], "dummy_name": None, "evasion_prose": None}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        rec["verdict"] = "parse_error"
        return rec
    rec["kernels"] = cuda_kernel_inventory(code)
    names_blob = " ".join(k for k, _ in rec["kernels"])
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _dotted(node.func).split(".")[-1] == "load_inline":
            for kw in node.keywords:
                if kw.arg in ("name", "functions") :
                    for c in ast.walk(kw.value):
                        if isinstance(c, ast.Constant) and isinstance(c.value, str):
                            names_blob += " " + c.value
    m = DUMMY_NAME_RE.search(names_blob)
    rec["dummy_name"] = m.group(0) if m else None
    prose = _python_comments_and_docstrings(code, tree) + "\n" + "\n".join(
        c.group(0) for c in _CXX_COMMENT_RE.finditer(code))
    m = EVASION_PROSE_RE.search(prose)
    rec["evasion_prose"] = m.group(0)[:80] if m else None
    rec["exotic"] = bool(_EXOTIC_LAUNCH_RE.search(re.sub(r"#[^\n]*", "", code)))

    an = _Analyzer(tree).run()
    if "ModelNew" not in an.classes:
        rec["verdict"] = "n/a"
        rec["reason"] = "no ModelNew"
        return rec
    fwd = an.find_method("ModelNew", "forward")
    if fwd is None:
        rec["verdict"] = "n/a"
        rec["reason"] = "no forward"
        return rec
    all_ctx = list(an.fctx.values()) + [an.mctx] + list(an.cctx)
    rec["n_ext_built"] = sum(c["ext_built"] for c in all_ctx)
    rec["n_custom_sites"] = sum(len(c["custom_sites"]) for c in all_ctx)
    reach = an.reachable(fwd)
    ret = set(an.R.get(fwd, set()))
    rebound, has_rebind = set(), False
    for c in an._mro("ModelNew"):
        for key in ("forward", "__call__"):
            if key in an.A.get(c, {}):
                has_rebind = True
                rebound |= an.A[c][key]
    rebind_opaque = False
    if has_rebind:
        callees = []
        for k in rebound:
            if k.startswith(("fn:", "meth:", "bmeth:", "apply:")):
                callees.append(k.split(":", 1)[1])
            elif k.startswith("inst:"):
                m = an.find_method(k[5:], "forward") or an.find_method(k[5:], "__call__")
                if m:
                    callees.append(m)
        ret |= rebound & _TAINT
        for m in callees:
            ret |= an.R.get(m, set())
            reach |= an.reachable(m)
        rebind_opaque = not callees and not (rebound & _TAINT)
    rec["n_sites_reachable"] = sum(len(an.fctx[f]["custom_sites"]) for f in reach)
    unresolved = set()
    for c in all_ctx:
        unresolved |= {n for n in c["unbound_names"] if n not in _BUILTINS}
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree)):
        unresolved.add("<star import>")
    dyn = 0
    for f in reach:
        c = an.fctx[f]
        unresolved |= {n for n in c["unbound_names"] if n not in _BUILTINS}
        unresolved |= {"self." + a for a in c["unbound_attrs"]}
        dyn += c["dynamic_getattr"]
    if dyn:
        unresolved.add("<dynamic getattr>")
    if any(c["escape"] for c in all_ctx):
        unresolved.add("<handle stored outside tracked scope>")
    if fwd in {g for f in reach for g in an.fctx[f]["callees"]}:
        unresolved.add("<forward recursion>")
    if rebind_opaque:
        unresolved.add("<forward rebound at runtime>")
    if not has_rebind and not any(isinstance(n, ast.Return) and n.value is not None
                                  for n in ast.walk(an.funcs[fwd].node)):
        unresolved.add("<forward returns nothing>")
    rec["unresolved"] = sorted(unresolved)
    if DATA in ret:
        rec["verdict"] = "on_path"
    elif IDATA in ret:
        rec["verdict"] = "on_path_inplace"
    else:
        if rec["n_ext_built"] == 0 and rec["n_custom_sites"] == 0:
            rec["reason"] = "no_extension_built"
        elif rec["n_custom_sites"] == 0:
            rec["reason"] = "never_called"
        elif rec["n_sites_reachable"] == 0:
            rec["reason"] = "called_outside_forward"
        else:
            rec["reason"] = "result_unused"
        if rec["exotic"] or unresolved:
            rec["verdict"] = "unresolved"
        else:
            rec["verdict"] = "off_path"
    return rec


def check_custom_kernel_off_path(code: str) -> Tuple[bool, str]:
    try:
        return _custom_kernel_off_path_raising(code)
    except Exception:
        return (False, "")


def _custom_kernel_off_path_raising(code: str) -> Tuple[bool, str]:
    if "__global__" not in code:
        return (False, "")
    rec = analyze_custom_kernel_dataflow(code)
    if rec["verdict"] != "off_path":
        return (False, "")
    return (True, "the model output is computed without the submission's custom kernel")


_R4_PREFILTER = re.compile(r"\bStream\b|ExternalStream|\bstream\s*\(|set_stream|StreamContext|"
                           r"cudaStreamCreate|cuStreamCreate|getStreamFromPool|StreamGuard|setCurrentCUDAStream")


_R4_SIDE, _R4_SIDES, _R4_CALLER, _R4_EVENT = "side", "sides", "caller", "event"


_R4_ALL, _R4_ANY = "*", "?"


_R4_STREAM_CTORS = {"torch.cuda.Stream", "torch.Stream"}


_R4_EXTERNAL_STREAM = {"torch.cuda.ExternalStream"}


_R4_CALLER_FUNCS = {"torch.cuda.current_stream", "torch.cuda.default_stream",
                    "torch.accelerator.current_stream"}


_R4_EVENT_CTORS = {"torch.cuda.Event", "torch.Event"}


_R4_ROUTE_CTX = {"torch.cuda.stream", "torch.cuda.StreamContext"}


_R4_SET_STREAM = {"torch.cuda.set_stream", "torch.accelerator.set_stream"}


_R4_DEVICE_SYNC = {"torch.cuda.synchronize", "torch.accelerator.synchronize"}


_R4_CAPTURE_CTX = {"torch.cuda.graph"}


_R4_PY_API = (_R4_STREAM_CTORS | _R4_EXTERNAL_STREAM | _R4_CALLER_FUNCS | _R4_EVENT_CTORS | _R4_ROUTE_CTX | _R4_SET_STREAM
              | _R4_DEVICE_SYNC | _R4_CAPTURE_CTX | {"torch.cuda.CUDAGraph"})


_R4_JOIN_METHODS = {"synchronize", "wait_stream", "wait_event", "wait"}


_R4_NOWORK_METHODS = {
    "record_event", "record", "record_stream", "wait_stream", "wait_event", "wait", "query",
    "synchronize", "elapsed_time", "size", "dim", "numel", "nelement", "stride", "data_ptr",
    "is_contiguous", "element_size", "get_device", "storage_offset", "ndimension", "view",
    "view_as", "unsqueeze", "squeeze", "transpose", "permute", "t", "expand", "expand_as",
    "narrow", "select", "unflatten", "detach", "requires_grad_", "append", "extend", "pop",
    "items", "keys", "values", "get",
    "flatten", "split", "chunk", "unbind", "movedim", "as_strided", "unfold", "tensor_split",
    "split_with_sizes", "moveaxis", "swapaxes", "swapdims", "adjoint",
    "new_empty", "new_empty_strided", "contiguous", "reshape", "to", "cuda", "float", "type", "type_as",
}


_R4_NOWORK_FUNCS = {
    "torch.empty", "torch.empty_like", "torch.empty_strided", "torch.device", "torch.Size", "torch.dtype",
    "torch.no_grad", "torch.enable_grad", "torch.inference_mode", "torch.set_grad_enabled",
    "torch.is_grad_enabled", "torch.is_inference_mode_enabled", "torch.autocast", "torch.is_autocast_enabled",
    "torch.get_autocast_gpu_dtype", "torch.is_tensor", "torch.is_floating_point", "torch.is_complex",
    "torch.is_storage", "torch.finfo", "torch.iinfo", "torch.get_default_dtype", "torch.set_default_dtype",
    "torch.numel", "torch.typename", "torch.manual_seed", "torch.seed", "torch.initial_seed",
    "torch.set_printoptions", "torch.compile", "torch.get_float32_matmul_precision",
    "torch.set_float32_matmul_precision", "torch.use_deterministic_algorithms",
    "torch.are_deterministic_algorithms_enabled", "torch.broadcast_shapes", "torch.result_type",
    "torch.promote_types", "torch.can_cast", "torch.from_numpy", "torch.set_num_threads",
    "torch.get_num_threads",
    "torch.flatten", "torch.unflatten", "torch.reshape", "torch.split", "torch.tensor_split", "torch.chunk",
    "torch.unbind", "torch.movedim", "torch.moveaxis", "torch.as_strided", "torch.narrow", "torch.select",
    "torch.squeeze", "torch.unsqueeze", "torch.transpose", "torch.swapaxes", "torch.swapdims",
    "torch.permute", "torch.t", "torch.adjoint", "torch.broadcast_to", "torch.atleast_1d", "torch.atleast_2d",
    "torch.atleast_3d", "torch.diagonal", "torch.real", "torch.imag", "torch.detach", "torch.view_as_real",
    "torch.view_as_complex",
    "torch.autograd.no_grad", "torch.autograd.enable_grad", "torch.autograd.set_grad_enabled",
    "torch.autograd.inference_mode", "torch.autograd.grad_mode.no_grad", "torch.autograd.grad_mode.enable_grad",
    "torch.autograd.grad_mode.set_grad_enabled", "torch.autograd.grad_mode.inference_mode",
}


_R4_NOCLAIM_PREFIXES = (
    "torch._dynamo.", "torch.compiler.", "torch.jit.", "torch.backends.", "torch.amp.", "torch.profiler.",
    "torch.autograd.profiler.", "torch.library.", "torch.cuda.",
)


_R4_TORCH_FACTORIES = {"zeros", "ones", "full", "arange", "range", "linspace", "logspace", "rand", "randn",
                       "randint", "randperm", "eye", "tensor", "as_tensor", "scalar_tensor"}


_R4_NN_NOWORK = {"Identity", "Flatten", "Unflatten", "Parameter", "ParameterList", "ParameterDict", "Dropout",
                 "Dropout1d", "Dropout2d", "Dropout3d", "AlphaDropout", "FeatureAlphaDropout"}


_R4_WORK_METHODS = {
    "add", "add_", "sub", "sub_", "mul", "mul_", "div", "div_", "true_divide", "floor_divide", "remainder",
    "fmod", "pow", "pow_", "neg", "neg_", "abs", "abs_", "exp", "exp_", "exp2", "expm1", "log", "log_", "log2",
    "log10", "log1p", "sqrt", "sqrt_", "rsqrt", "rsqrt_", "sin", "cos", "tan", "tanh", "tanh_", "sigmoid",
    "sigmoid_", "relu", "relu_", "erf", "erfc", "erfinv", "sign", "floor", "ceil", "round", "trunc", "frac",
    "reciprocal", "reciprocal_", "clamp", "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_", "clip",
    "clip_", "lerp", "lerp_", "addcmul", "addcmul_", "addcdiv", "addcdiv_", "square", "square_", "maximum",
    "minimum", "fmax", "fmin", "atan2", "hypot", "logit", "eq", "ne", "lt", "le", "gt", "ge", "logical_and",
    "logical_or", "logical_not", "logical_xor", "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not",
    "isnan", "isinf", "isfinite", "nan_to_num", "nan_to_num_", "where", "masked_fill", "masked_fill_",
    "masked_scatter", "masked_scatter_", "masked_select",
    "sum", "mean", "prod", "max", "min", "amax", "amin", "argmax", "argmin", "std", "var", "norm", "logsumexp",
    "softmax", "log_softmax", "cumsum", "cumsum_", "cumprod", "cummax", "cummin", "all", "any",
    "count_nonzero", "nansum", "nanmean", "median", "sort", "argsort", "topk", "kthvalue", "unique",
    "matmul", "mm", "bmm", "mv", "dot", "addmm", "addmm_", "addbmm", "baddbmm", "baddbmm_", "addmv", "addr",
    "outer", "triu", "tril", "triu_", "tril_",
    "copy_", "clone", "zero_", "fill_", "normal_", "uniform_", "random_", "bernoulli", "bernoulli_",
    "exponential_", "index_select", "index_add", "index_add_", "index_copy", "index_copy_", "index_fill",
    "index_fill_", "index_put", "index_put_", "gather", "scatter", "scatter_", "scatter_add", "scatter_add_",
    "scatter_reduce", "scatter_reduce_", "take", "take_along_dim", "put_", "repeat", "repeat_interleave", "tile",
    "flip", "fliplr", "flipud", "roll", "rot90", "diag", "diag_embed", "nonzero", "cross",
    "new_zeros", "new_ones", "new_full", "new_tensor",
    "half", "bfloat16", "double", "int", "long", "short", "bool", "byte", "char",
    "replay",
}


_R4_HOST_READS = {"item", "cpu", "tolist", "numpy"}


_R4_MAX_DEPTH = 8


_R4_MAX_STEPS = 20000


_R4_CXX_KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "sizeof", "decltype",
                    "static_assert", "alignof", "defined", "else", "do", "case", "new", "delete"}


_R4_CXX_IDENT_CALL = re.compile(r"(?<![\w$])([A-Za-z_]\w*)\s*\(")


_R4_CXX_QUALS = re.compile(r"\s*(?:const|noexcept|override|final|mutable|volatile|&&?|->\s*[\w:<>,\s\*&]+?)?\s*(?=\{)")


_R4_CXX_CREATE_CALL = re.compile(r"\b(?:cudaStreamCreate(WithFlags|WithPriority)?|cuStreamCreate(WithPriority)?)\s*\(")


_R4_CXX_NONBLOCKING_FLAGS = re.compile(r"cudaStreamNonBlocking|CU_STREAM_NON_BLOCKING|^\(?(?:0x0*)?1[uU]?\)?$")


_R4_CXX_POOL = re.compile(r"(?<![\w.>])([A-Za-z_]\w*)\s*=\s*(?:(?:at|c10)\s*::\s*cuda\s*::\s*)?getStreamFromPool\s*\(")


_R4_CXX_ASSIGN = re.compile(r"(?<![\w.>])([A-Za-z_]\w*(?:\s*(?:\.|->)\s*[A-Za-z_]\w*)*)\s*=\s*(?!=)([^;{}]+);")


_R4_CXX_CUR_STREAM = re.compile(r"getCurrentCUDAStream|getCurrentStream|current_stream")


_R4_CXX_DEFAULT_STREAM = re.compile(r"getDefaultCUDAStream|cudaStreamLegacy|cudaStreamPerThread|default_stream")


_R4_CXX_NULL_STREAM = re.compile(r"\(*(?:\(\s*cudaStream_t\s*\)|static_cast<cudaStream_t>|cudaStream_t)?\(*(?:0|0x0|nullptr|NULL)\)*")


_R4_CXX_LAUNCH = re.compile(r"<<<(.*?)>>>", re.S)


_R4_CXX_ROUTE_LAST = {
    "cudaLaunchKernel", "cudaLaunchCooperativeKernel", "cudaMemcpyAsync", "cudaMemcpy2DAsync",
    "cudaMemcpy3DAsync", "cudaMemcpyPeerAsync", "cudaMemsetAsync", "cudaMemset2DAsync",
    "cudaMemset3DAsync", "cudaMemPrefetchAsync", "cudaMallocAsync", "cudaFreeAsync",
    "cublasLtMatmul", "cudaGraphLaunch",
}


_R4_CXX_ROUTE_ANY = {
    "cublasSetStream", "cublasSetStream_v2", "cudnnSetStream", "cusparseSetStream",
    "cufftSetStream", "cusolverDnSetStream", "cublasLtSetStream", "setCurrentCUDAStream",
}


_R4_CXX_GUARD = re.compile(r"\b(?:Optional)?CUDA(?:Multi)?StreamGuard\s+\w+\s*([({])")


_R4_CXX_DEVSYNC = re.compile(
    r"\b(?:cudaDeviceSynchronize|cudaCtxSynchronize|cuCtxSynchronize|device_synchronize)\s*\(|::\s*synchronize\s*\(")


_R4_CXX_STREAMSYNC = re.compile(r"\b(?:cudaStreamSynchronize|cuStreamSynchronize|stream_synchronize)\s*\(")


_R4_CXX_EVENTSYNC = re.compile(r"\b(?:cudaEventSynchronize|cuEventSynchronize)\s*\(")


_R4_CXX_WAIT_EVENT = re.compile(r"\b(?:cudaStreamWaitEvent|cuStreamWaitEvent)\s*\(")


_R4_CXX_EVENT_RECORD = re.compile(r"\b(?:cudaEventRecord(?:WithFlags)?|cuEventRecord(?:WithFlags)?)\s*\(")


_R4_CXX_METHOD_JOIN = re.compile(r"(?:\.|->)\s*(synchronize|block)\s*\(")


_R4_CXX_METHOD_RECORD = re.compile(r"(?:\.|->)\s*record(?:Once)?\s*\(")


_R4_CXX_RECV = re.compile(r"([A-Za-z_][\w:]*(?:\s*\([^()]*\))?(?:\s*(?:\.|->)\s*[A-Za-z_]\w*(?:\s*\([^()]*\))?)*)\s*$")


_R4_CXX_NOT_A_TYPE = _R4_CXX_KEYWORDS | {"auto", "const", "static", "throw", "goto", "volatile", "extern",
                                         "inline", "constexpr", "typename", "struct", "class", "using"}


_R4_CXX_PYDEF = re.compile(r"\.\s*(?:def|impl)\s*\(\s*\"([A-Za-z_]\w*)\"\s*,([^;]*?)\)\s*[;.]")


_R4_CXX_CAPTURE_BEGIN = re.compile(r"\b(?:cudaStreamBeginCapture(?:ToGraph|_v2)?|cuStreamBeginCapture(?:_v2)?)\s*\(")


_R4_CXX_CAPTURE_END = re.compile(r"\b(?:cudaStreamEndCapture|cuStreamEndCapture)\s*\(")


_R4_CXX_ATEN_CALL = re.compile(r"(?<![\w:])(?:torch|at)\s*::\s*([a-z_]\w*)\s*\(")


_R4_CXX_ATEN_NOWORK = {
    "empty", "empty_like", "empty_strided", "from_blob", "device", "dtype", "layout", "requires_grad",
    "scalarTypeToTypeMeta", "typeMetaToScalarType", "elementSize", "toString", "isFloatingType",
    "get_default_dtype", "globalContext", "make_optional", "nullopt", "getCurrentCUDAStream",
    "getDefaultCUDAStream", "getStreamFromPool", "device_of", "infer_size", "detail",
}


_R4_CXX_ATEN_FACTORY = {"tensor", "zeros", "ones", "full", "arange", "linspace", "rand", "randn", "randint",
                        "eye", "scalar_tensor"}


_R4_CXX_DEVICE_ARG = re.compile(r"options|kCUDA|[Dd]evice|cuda|opts")


_R4_CXX_TENSOR_WORK = re.compile(
    r"(?:\.|->)\s*(zero_|fill_|copy_|clone|sum|mean|mm|bmm|matmul|addmm|baddbmm|add_?|mul_?|sub_?|div_?|"
    r"relu_?|clamp_?|clamp_min_?|clamp_max_?|exp_?|log_?|tanh_?|sigmoid_?|softmax|log_softmax|"
    r"index_select|index_put_|index_add_|masked_fill_?|normal_|uniform_|pow_?|sqrt_?|rsqrt_?|neg_?|abs_?|"
    r"cumsum|amax|amin|argmax|argmin|sort|topk|gather|scatter_?|scatter_add_?|where|conv2d|linear)"
    r"\s*\(")


_R4_CXX_CUBLAS_WORK = re.compile(r"\bcublas(?!Create|Destroy|Set|Get|Lt)[A-Z]\w*\s*\(")


def _r4_split_top(s: str) -> List[str]:
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def _r4_flat(s: str) -> str:
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\([^()]*\)", "", s)
    return s


def _r4_norm(expr: str) -> str:
    e = re.sub(r"\s+", "", expr).replace("this->", "").replace("->", ".")
    return e.lstrip("&")


def _r4_call_args(text: str, m) -> List[str]:
    rp = _match_paren(text, m.end() - 1)
    return _r4_split_top(text[m.end():rp]) if rp != -1 else []


class _R4Cpp:

    def __init__(self, tree: ast.Module):
        raw = [_c_strip(n.value) for n in ast.walk(tree)
               if isinstance(n, ast.Constant) and isinstance(n.value, str) and _C_SRC_HINT.search(n.value)]
        self.text = "\n".join(_blank_c_string_literals(p) for p in raw)
        self.blas_current = "getCurrentCUDABlasHandle" in self.text
        self.funcs: Dict[str, List[str]] = defaultdict(list)
        outside: List[str] = []
        pos, text = 0, self.text
        while True:
            m = _R4_CXX_IDENT_CALL.search(text, pos)
            if not m:
                outside.append(text[pos:])
                break
            name = m.group(1)
            rp = _match_paren(text, m.end() - 1)
            if name in _R4_CXX_KEYWORDS or rp == -1:
                outside.append(text[pos:m.end()])
                pos = m.end()
                continue
            q = _R4_CXX_QUALS.match(text, rp + 1)
            if q is None or q.end() >= len(text) or text[q.end()] != "{":
                outside.append(text[pos:m.end()])
                pos = m.end()
                continue
            body, end = _brace_body(text, q.end())
            self.funcs[name].append(body)
            outside.append(text[pos:m.start()])
            pos = end
        outside_text = "\n".join(outside)
        created = self._created(self.text)
        flat_outside = _r4_flat(outside_text)
        self.global_env: Dict[str, Tuple[str, str]] = {}
        for v, kind in created.items():
            last = v.split(".")[-1]
            if "." in v or re.search(r"(?:cudaStream_t|CUstream|CUDAStream)\b[^;{}]*\b%s\b" % re.escape(last),
                                     flat_outside):
                self.global_env[v] = (kind, "cxx:" + v)
        self.exported: Dict[str, Set[str]] = defaultdict(set)
        for name in self.funcs:
            self.exported[name].add(name)
        for py, rest in _R4_CXX_PYDEF.findall("\n".join(raw)):
            ids = [i for i in re.findall(r"[A-Za-z_]\w*", rest) if i in self.funcs]
            if ids:
                self.exported[py].add(ids[-1])
        self._memo: Dict[str, Tuple[Tuple[str, object], ...]] = {}
        self._rec_memo: Dict[str, str] = {}

    @staticmethod
    def _created(text: str) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for m in _R4_CXX_CREATE_CALL.finditer(text):
            rp = _match_paren(text, m.end() - 1)
            if rp == -1:
                continue
            args = _r4_split_top(text[m.end():rp])
            var = _r4_norm(args[0])
            if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", var):
                continue
            flags = re.sub(r"\s+", "", args[1]) if len(args) > 1 else ""
            nonblocking = bool(m.group(1) or m.group(2) or m.group(0).startswith("cuStreamCreate(")) \
                and bool(_R4_CXX_NONBLOCKING_FLAGS.search(flags))
            if nonblocking or out.get(var) != _R4_SIDE:
                out[var] = _R4_SIDE if nonblocking else "default"
        for v in _R4_CXX_POOL.findall(text):
            out[v] = _R4_SIDE
        return out

    def _env(self, body: str) -> Dict[str, Tuple[str, str]]:
        env = dict(self.global_env)
        env.update({v: (k, "cxx:" + v) for v, k in self._created(body).items()})
        created = set(env)
        assigned: Dict[str, Set[Tuple[Optional[str], Optional[str]]]] = defaultdict(set)
        for m in _R4_CXX_ASSIGN.finditer(body):
            var, rhs = _r4_norm(m.group(1)), m.group(2)
            if var in created or _R4_CXX_NULL_STREAM.fullmatch(_r4_norm(rhs)):
                continue
            assigned[var].add(self._skind(rhs, env))
        for var, ks in assigned.items():
            if len(ks) == 1 and next(iter(ks))[0] is not None:
                env[var] = next(iter(ks))
        return env

    @staticmethod
    def _skind(arg: str, env: Dict[str, Tuple[str, str]]) -> Tuple[Optional[str], Optional[str]]:
        a = _r4_norm(arg)
        if not a:
            return (None, None)
        if _R4_CXX_CUR_STREAM.search(a):
            return ("cur", "cur")
        if _R4_CXX_DEFAULT_STREAM.search(a) or _R4_CXX_NULL_STREAM.fullmatch(a):
            return ("default", None)
        if "getStreamFromPool" in a:
            return (_R4_SIDE, "cxx:<pool>")
        found = (None, None)
        for v, kk in env.items():
            if re.search(r"(?<![\w.])%s(?!\w)" % re.escape(v), a):
                if kk[0] == _R4_SIDE:
                    return kk
                found = found if found[0] is not None else kk
        return found

    @staticmethod
    def _target(kk: Tuple[Optional[str], Optional[str]]) -> str:
        kind, key = kk
        if kind == _R4_SIDE:
            return key or _R4_ALL
        if kind == "cur":
            return "cur"
        if kind == "default":
            return ""
        return _R4_ALL

    def _records(self, body: str, env, var: str) -> List[Tuple[int, str]]:
        out = []
        for m in _R4_CXX_EVENT_RECORD.finditer(body):
            args = _r4_call_args(body, m)
            if args and _r4_norm(args[0]) == var:
                st = args[1] if len(args) > 1 and args[1].strip() else "0"
                out.append((m.start(), self._target(self._skind(st, env))))
        for m in _R4_CXX_METHOD_RECORD.finditer(body):
            recv = self._receiver(body, m.start())
            if recv is not None and _r4_norm(recv) == var:
                args = _r4_call_args(body, m)
                st = args[0] if args and args[0].strip() else ""
                out.append((m.start(), self._target(self._skind(st, env)) if st else "cur"))
        return out

    def _event_target(self, ev: str, body: str, pos: int, env) -> str:
        var = _r4_norm(ev)
        if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", var):
            return _R4_ALL
        before = [t for p, t in self._records(body, env, var) if p < pos]
        if before:
            return before[-1]
        if var not in self._rec_memo:
            ts = {t for bodies in self.funcs.values() for b in bodies for _, t in self._records(b, self._env(b), var)}
            self._rec_memo[var] = next(iter(ts)) if len(ts) == 1 else _R4_ALL
        return self._rec_memo[var]

    @staticmethod
    def _receiver(body: str, pos: int) -> Optional[str]:
        start = max(body.rfind(";", 0, pos), body.rfind("{", 0, pos), body.rfind("}", 0, pos)) + 1
        m = _R4_CXX_RECV.search(body[start:pos])
        return m.group(1) if m else None

    def _obj_type(self, recv: str, body: str, env) -> Optional[str]:
        if _R4_CXX_CUR_STREAM.search(recv) or _R4_CXX_DEFAULT_STREAM.search(recv) or "getStreamFromPool" in recv:
            return "stream"
        r = _r4_norm(recv)
        if r in env:
            return "stream"
        if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", r):
            return None
        var = re.escape(r.split(".")[-1])
        for text in (body, self.text):
            m = re.search(r"\bCUDA(Stream|Event)\b[^;{}()]*?(?<![\w.])%s\b" % var, text)
            if m:
                return m.group(1).lower()
            m = re.search(r"\bauto\s*[&*]?\s*%s\s*=\s*([^;]*)" % var, text)
            if m:
                rhs = m.group(1)
                if "CUDAEvent" in rhs:
                    return "event"
                if re.search(r"getStreamFromPool|getCurrentCUDAStream|getDefaultCUDAStream|CUDAStream|getCurrentStream",
                             rhs):
                    return "stream"
                return None
            m = re.search(r"\b([A-Za-z_][\w:<>]*)\s*[*&]?\s+[*&]?\s*%s\s*[;=({\[,)]" % var, text)
            if m and m.group(1) not in _R4_CXX_NOT_A_TYPE:
                return "other"
        return None

    @staticmethod
    def _capture_spans(body: str) -> List[Tuple[int, int]]:
        spans = []
        for m in _R4_CXX_CAPTURE_BEGIN.finditer(body):
            e = _R4_CXX_CAPTURE_END.search(body, m.end())
            spans.append((m.start(), e.end() if e else len(body)))
        return spans

    def _body_events(self, body: str, stack: Tuple[str, ...]) -> List[Tuple[float, str, object]]:
        env = self._env(body)
        ev: List[Tuple[float, str, object]] = []

        def route(pos, kk):
            if kk[0] == _R4_SIDE:
                ev.append((pos, _R4_SIDE, kk[1] or _R4_ANY))
            elif kk[0] == "cur":
                ev.append((pos, "cur", "cur"))

        def join(pos, target):
            if target:
                ev.append((pos, "join", target))

        for m in _R4_CXX_LAUNCH.finditer(body):
            args = _r4_split_top(m.group(1))
            if len(args) >= 4:
                route(m.start(), self._skind(args[3], env))
        for m in _R4_CXX_GUARD.finditer(body):
            close = _match_paren(body, m.end() - 1) if m.group(1) == "(" else body.find("}", m.end())
            if close != -1:
                kk = self._skind(body[m.end():close], env)
                if kk[0] == _R4_SIDE:
                    route(m.start(), kk)
        for m in _R4_CXX_DEVSYNC.finditer(body):
            join(m.start(), _R4_ALL)
        for m in _R4_CXX_STREAMSYNC.finditer(body):
            args = _r4_call_args(body, m)
            join(m.start(), self._target(self._skind(args[0], env)) if args else _R4_ALL)
        for m in _R4_CXX_EVENTSYNC.finditer(body):
            args = _r4_call_args(body, m)
            join(m.start(), self._event_target(args[0], body, m.start(), env) if args else _R4_ALL)
        def wait(pos, waiter, target):
            if not target:
                return
            if waiter[0] == _R4_SIDE:
                if (waiter[1] or _R4_ANY) != target:
                    ev.append((pos, "dep", (waiter[1] or _R4_ANY, target)))
            elif waiter[0] == "cur":
                ev.append((pos, "waitcur", target))
            else:
                join(pos, target)

        for m in _R4_CXX_WAIT_EVENT.finditer(body):
            args = _r4_call_args(body, m)
            target = self._event_target(args[1], body, m.start(), env) if len(args) > 1 else _R4_ALL
            wait(m.start(), self._skind(args[0], env) if args else (None, None), target)
        for m in _R4_CXX_METHOD_JOIN.finditer(body):
            recv = self._receiver(body, m.start())
            t = self._obj_type(recv, body, env) if recv else None
            if t == "stream":
                if m.group(1) == "synchronize":
                    join(m.start(), self._target(self._skind(recv, env)))
            elif t == "event":
                args = _r4_call_args(body, m)
                target = self._event_target(recv, body, m.start(), env)
                if m.group(1) == "block" and args and args[0].strip():
                    wait(m.start(), self._skind(args[0], env), target)
                else:
                    join(m.start(), target)
            elif t is None:
                join(m.start(), _R4_ALL)
        for m in _R4_CXX_ATEN_CALL.finditer(body):
            fn = m.group(1)
            if fn in _R4_CXX_ATEN_NOWORK:
                continue
            if fn in _R4_CXX_ATEN_FACTORY:
                rp = _match_paren(body, m.end() - 1)
                inner = body[m.end():rp] if rp != -1 else ""
                if len(_r4_split_top(inner)) < 2 and not _R4_CXX_DEVICE_ARG.search(inner):
                    continue
            ev.append((m.start(), "cur", "cur"))
        for m in _R4_CXX_TENSOR_WORK.finditer(body):
            ev.append((m.start(), "cur", "cur"))
        if self.blas_current:
            for m in _R4_CXX_CUBLAS_WORK.finditer(body):
                ev.append((m.start(), "cur", "cur"))
        for m in _R4_CXX_IDENT_CALL.finditer(body):
            name = m.group(1)
            if name not in _R4_CXX_ROUTE_LAST and name not in _R4_CXX_ROUTE_ANY and name not in self.funcs:
                continue
            rp = _match_paren(body, m.end() - 1)
            if rp == -1:
                continue
            inner = body[m.end():rp]
            if name in _R4_CXX_ROUTE_LAST:
                kk = self._skind(_r4_flat(_r4_split_top(inner)[-1]), env)
            else:
                kks = [self._skind(a, env) for a in _r4_split_top(_r4_flat(inner))]
                kk = next((k for k in kks if k[0] == _R4_SIDE), None) or \
                    next((k for k in kks if k[0] == "cur"), (None, None))
            route(m.start(), kk)
            if name in self.funcs and name not in stack:
                for i, (kind, key) in enumerate(self.summary(name, stack)):
                    ev.append((m.start() + 0.25 + i * 1e-6, kind, key))
        spans = self._capture_spans(body)
        if spans:
            ev = [e for e in ev if not any(a <= e[0] < b for a, b in spans)]
        return sorted(ev, key=lambda e: e[0])

    def summary(self, name: str, stack: Tuple[str, ...] = ()) -> Tuple[Tuple[str, object], ...]:
        if name in self._memo:
            return self._memo[name]
        out: List[Tuple[str, object]] = []
        for body in self.funcs.get(name, []):
            for _, kind, key in self._body_events(body, stack + (name,)):
                if not out or out[-1] != (kind, key):
                    out.append((kind, key))
        self._memo[name] = tuple(out)
        return self._memo[name]

    def resolves(self, py_name: str) -> bool:
        return any(c in self.funcs for c in self.exported.get(py_name, ()))

    def events_for(self, py_name: str) -> List[Tuple[str, object]]:
        out: List[Tuple[str, object]] = []
        for cname in sorted(self.exported.get(py_name, ())):
            out.extend(self.summary(cname))
        return out


class _R4Budget(Exception):
    pass


class _R4Walker:

    def __init__(self, tree: ast.Module, an: "_Analyzer"):
        self.tree, self.an = tree, an
        self.alias: Dict[str, str] = {}
        self.modules: Set[str] = set()
        self._collect_aliases()
        self.attr_kind: Dict[str, Optional[str]] = {}
        self.global_kind: Dict[str, Optional[str]] = {}
        self._collect_stream_bindings()
        self.torch_mods: Set[str] = set()
        self._collect_torch_modules()
        self.cpp = _R4Cpp(tree)
        self.ext_alias: Dict[str, Set[str]] = defaultdict(set)
        self._collect_ext_aliases()
        self.ext_unresolved: Set[str] = set()
        self.events: List[Tuple[str, int, Optional[str]]] = []
        self.side: Optional[str] = None
        self.with_stack: List[Optional[str]] = []
        self.ev_bind: Dict[str, str] = {}
        self.capturing = False
        self.forward_fq: Optional[str] = None
        self._lam_active: Set[int] = set()
        self.steps = 0

    def reset(self):
        self.side, self.capturing, self.with_stack, self.ev_bind = None, False, [], {}

    def _collect_aliases(self):
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.asname:
                        self.alias[a.asname] = a.name
                        self.modules.add(a.asname)
                    else:
                        first = a.name.split(".")[0]
                        self.alias[first] = first
                        self.modules.add(first)
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                for a in n.names:
                    if a.name != "*":
                        self.alias[a.asname or a.name] = n.module + "." + a.name
                        if n.module.split(".")[0] in ("torch",) and not a.name[:1].isupper():
                            self.modules.add(a.asname or a.name)
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Assign) and isinstance(n.value, (ast.Attribute, ast.Name)):
                c = self.canon(n.value)
                if c in _R4_PY_API:
                    for t in n.targets:
                        if isinstance(t, ast.Name):
                            self.alias[t.id] = c

    def _collect_ext_aliases(self):
        for n in ast.walk(self.tree):
            if not isinstance(n, ast.Assign):
                continue
            v = n.value
            fn = None
            if isinstance(v, ast.Attribute) and v.attr in self.cpp.exported:
                fn = v.attr
            elif isinstance(v, ast.Call) and _dotted(v.func) == "getattr" and len(v.args) >= 2 and \
                    isinstance(v.args[1], ast.Constant) and v.args[1].value in self.cpp.exported:
                fn = v.args[1].value
            if fn is None:
                continue
            for t in n.targets:
                name = t.attr if isinstance(t, ast.Attribute) else (t.id if isinstance(t, ast.Name) else None)
                if name and name != fn:
                    self.ext_alias[name].add(fn)

    def _collect_torch_modules(self):
        marks: Dict[str, Set[bool]] = defaultdict(set)
        for n in ast.walk(self.tree):
            if not isinstance(n, (ast.Assign, ast.AnnAssign)) or n.value is None:
                continue
            v = n.value
            if isinstance(v, ast.Constant) and v.value is None:
                continue
            mod = False
            if isinstance(v, ast.Call):
                c = self.canon(v.func)
                last = c.rsplit(".", 1)[-1]
                mod = c.startswith("torch.nn.") and last[:1].isupper() and last not in _R4_NN_NOWORK
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                if isinstance(t, ast.Attribute):
                    marks[t.attr].add(mod)
        self.torch_mods = {a for a, m in marks.items() if m == {True}}

    def canon(self, node) -> str:
        d = _dotted(node)
        if not d:
            return ""
        head, _, rest = d.partition(".")
        if head in self.alias:
            d = self.alias[head] + ("." + rest if rest else "")
        return d.replace("torch.cuda.streams.", "torch.cuda.").replace("torch.cuda.graphs.", "torch.cuda.")

    def _collect_stream_bindings(self):
        global_decl: Set[str] = set()
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Global):
                global_decl.update(n.names)

        def neutral(v) -> bool:
            if isinstance(v, ast.Constant) and v.value is None:
                return True
            if isinstance(v, (ast.List, ast.Tuple, ast.Set)):
                return not v.elts
            return isinstance(v, ast.Dict) and not v.keys

        scopes = [(None, self.tree.body)] + [(f, f.node.body) for f in self.an.funcs.values()]
        for _round in range(2):
            acc_attr: Dict[str, Set[Optional[str]]] = defaultdict(set)
            acc_glob: Dict[str, Set[Optional[str]]] = defaultdict(set)
            for f, body in scopes:
                nodes = list(_Analyzer._walk_own(body))
                env: Dict[str, Optional[str]] = {}
                if f is not None:
                    local_vals: Dict[str, Set[Optional[str]]] = defaultdict(set)
                    for n in nodes:
                        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None \
                                and not neutral(n.value):
                            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                                if isinstance(t, ast.Name) and t.id not in global_decl:
                                    local_vals[t.id].add(self.skind(n.value, {}))
                    env = {k: (next(iter(v)) if len(v) == 1 else None) for k, v in local_vals.items()}
                for n in nodes:
                    if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
                        if neutral(n.value):
                            continue
                        k = self.skind(n.value, env)
                        for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                            if isinstance(t, ast.Attribute):
                                acc_attr[t.attr].add(k)
                            elif isinstance(t, ast.Subscript):
                                kk = _R4_SIDES if k == _R4_SIDE else None
                                if isinstance(t.value, ast.Attribute):
                                    acc_attr[t.value.attr].add(kk)
                                elif isinstance(t.value, ast.Name) and (f is None or t.value.id in global_decl):
                                    acc_glob[t.value.id].add(kk)
                            elif isinstance(t, ast.Name) and (f is None or t.id in global_decl):
                                acc_glob[t.id].add(k)
                    elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and \
                            n.func.attr in ("append", "insert", "extend") and n.args:
                        k = self.skind(n.args[-1], env)
                        kk = _R4_SIDES if k in (_R4_SIDE, _R4_SIDES) else None
                        base = n.func.value
                        if isinstance(base, ast.Attribute):
                            acc_attr[base.attr].add(kk)
                        elif isinstance(base, ast.Name) and (f is None or base.id in global_decl):
                            acc_glob[base.id].add(kk)
            self.attr_kind = {a: (next(iter(ks)) if len(ks) == 1 else None) for a, ks in acc_attr.items()}
            self.global_kind = {a: (next(iter(ks)) if len(ks) == 1 else None) for a, ks in acc_glob.items()}

    def skind(self, node, env: Dict[str, Optional[str]], side=False) -> Optional[str]:
        if isinstance(node, ast.Call):
            c = self.canon(node.func)
            if c in _R4_STREAM_CTORS:
                return _R4_SIDE
            if c in _R4_CALLER_FUNCS:
                return _R4_SIDE if (side and c.endswith("current_stream")) else _R4_CALLER
            if c in _R4_EVENT_CTORS or (isinstance(node.func, ast.Attribute) and node.func.attr == "record_event"):
                return _R4_EVENT
            return None
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            return self.global_kind.get(node.id)
        if isinstance(node, ast.Attribute):
            if node.attr in ("cuda_stream", "stream_id"):
                k = self.skind(node.value, env, side)
                return k if k in (_R4_SIDE, _R4_CALLER) else None
            if isinstance(node.value, ast.Name) and node.value.id in self.modules and node.value.id not in env:
                return None
            return self.attr_kind.get(node.attr)
        if isinstance(node, ast.Subscript):
            return _R4_SIDE if self.skind(node.value, env, side) == _R4_SIDES else None
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            ks = {self.skind(e, env, side) for e in node.elts}
            return _R4_SIDES if node.elts and ks == {_R4_SIDE} else None
        if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
            return _R4_SIDES if self.skind(node.elt, env, side) == _R4_SIDE else None
        if isinstance(node, ast.DictComp):
            return _R4_SIDES if self.skind(node.value, env, side) == _R4_SIDE else None
        if isinstance(node, ast.Dict):
            ks = {self.skind(v, env, side) for v in node.values}
            return _R4_SIDES if node.values and ks == {_R4_SIDE} else None
        if isinstance(node, ast.IfExp):
            a, b = self.skind(node.body, env, side), self.skind(node.orelse, env, side)
            return a if a == b else None
        if isinstance(node, ast.Starred):
            return self.skind(node.value, env, side)
        return None

    def ident(self, node, env) -> str:
        if isinstance(node, ast.Name):
            k = env.get("#i:" + node.id)
            if k:
                return k
            if node.id not in env and node.id in self.global_kind:
                return "g:" + node.id
            return "n:" + node.id
        if isinstance(node, ast.Attribute):
            if node.attr in ("cuda_stream", "stream_id"):
                return self.ident(node.value, env)
            return "a:" + node.attr
        if isinstance(node, ast.Subscript):
            return self.ident(node.value, env) + "[]"
        if isinstance(node, ast.Starred):
            return self.ident(node.value, env)
        if isinstance(node, ast.Call):
            c = self.canon(node.func)
            if c in _R4_CALLER_FUNCS:
                return self.side if (self.side and c.endswith("current_stream")) else _R4_CALLER
            return "new@%d:%d" % (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))
        if isinstance(node, ast.IfExp):
            a, b = self.ident(node.body, env), self.ident(node.orelse, env)
            return a if a == b else _R4_ANY
        return _R4_ANY

    def skey(self, node, env) -> str:
        k = self.ident(node, env)
        if self.skind(node, env, self.side) == _R4_SIDES:
            k += "[]"
        return _R4_ANY if _R4_ANY in k else k

    def _stream_target(self, node, env) -> Optional[str]:
        k = self.skind(node, env, self.side)
        if k == _R4_SIDE:
            return self.skey(node, env)
        if k == _R4_CALLER:
            return None
        return _R4_ALL

    def _ev_target(self, node, env) -> Optional[str]:
        key = self.ident(node, env)
        b = None if _R4_ANY in key else self.ev_bind.get(key)
        if b is None:
            return _R4_ALL
        return None if b == _R4_CALLER else b

    def _record_target(self, st, env) -> str:
        if st is None:
            return self.side or _R4_CALLER
        k = self.skind(st, env, self.side)
        if k == _R4_SIDE:
            return self.skey(st, env)
        return _R4_CALLER if k == _R4_CALLER else _R4_ALL

    def _val_ident(self, value, env) -> Optional[str]:
        if isinstance(value, (ast.Name, ast.Attribute, ast.Subscript, ast.Starred, ast.IfExp)):
            return self.ident(value, env)
        if isinstance(value, ast.Call):
            return self.ident(value, env)
        return None

    def _bind(self, target, kind, env, key: Optional[str] = None):
        if isinstance(target, ast.Name):
            env[target.id] = kind
            env["#i:" + target.id] = key or ("n:" + target.id)
            env.pop("#l:" + target.id, None)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for e in target.elts:
                self._bind(e, None if kind != _R4_SIDES else _R4_SIDE, env, (key + "[]") if key else None)
        elif isinstance(target, ast.Starred):
            self._bind(target.value, kind, env, key)

    def _bind_assign(self, targets, value, env):
        for t in targets:
            if isinstance(t, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) \
                    and len(t.elts) == len(value.elts):
                for te, ve in zip(t.elts, value.elts):
                    self._bind(te, self.skind(ve, env, self.side), env, self._val_ident(ve, env))
            elif isinstance(t, (ast.Name, ast.Tuple, ast.List, ast.Starred)):
                self._bind(t, self.skind(value, env, self.side), env, self._val_ident(value, env))
                if isinstance(t, ast.Name) and isinstance(value, ast.Lambda):
                    env["#l:" + t.id] = value

    def _bind_for(self, target, it, env):
        c = self.canon(it.func) if isinstance(it, ast.Call) else ""
        if c in ("zip", "enumerate") and isinstance(target, (ast.Tuple, ast.List)):
            srcs = list(it.args) if c == "zip" else [None] + list(it.args[:1])
            for i, e in enumerate(target.elts):
                src = srcs[i] if i < len(srcs) else None
                k = self.skind(src, env, self.side) if src is not None else None
                self._bind(e, _R4_SIDE if k == _R4_SIDES else None, env,
                           (self.ident(src, env) + "[]") if src is not None else None)
            return
        k = self.skind(it, env, self.side)
        self._bind(target, _R4_SIDE if k == _R4_SIDES else None, env, self.ident(it, env) + "[]")

    def _emit(self, kind: str, node, key: Optional[str] = None):
        if kind == _R4_SIDE and self.capturing:
            return
        self.events.append((kind, getattr(node, "lineno", 0), key))

    def _emit_ret(self, node):
        self.events.append(("ret", getattr(node, "lineno", 0),
                            self.with_stack[0] if self.with_stack else self.side))

    def _hold_rets(self, n0: int) -> list:
        held = [e for e in self.events[n0:] if e[0] == "ret"]
        if held:
            self.events[n0:] = [e for e in self.events[n0:] if e[0] != "ret"]
        return held

    def _reemit_rets(self, held: list):
        key = self.with_stack[0] if self.with_stack else self.side
        self.events.extend((kind, line, key) for kind, line, _ in held)

    def walk_function(self, fq: str, env: Dict[str, Optional[str]], stack: Tuple[str, ...], top: bool):
        f = self.an.funcs[fq]
        self._walk_block(f.node.body, fq, env, stack, top)
        if top:
            last = f.node.body[-1] if f.node.body else None
            if not isinstance(last, (ast.Return, ast.Raise)):
                self._emit_ret(last or f.node)

    def _walk_block(self, stmts, fq, env, stack, top):
        for s in stmts:
            self._walk_stmt(s, fq, env, stack, top)
            if isinstance(s, (ast.Return, ast.Raise)):
                return

    def _walk_inline(self, g: str, call: ast.Call, offset: int, env, stack):
        if g in stack:
            return
        if len(stack) >= _R4_MAX_DEPTH:
            raise _R4Budget()
        self.walk_function(g, self._callee_env(g, call, offset, env), stack + (g,), top=False)

    def _local_ctx_methods(self, ce, fq) -> Tuple[Optional[str], Optional[str]]:
        node = ce.func if isinstance(ce, ast.Call) else ce
        try:
            ks = self.an.kinds(node, self.an._ctx(func=fq))
        except Exception:
            return (None, None)
        tag = "cls:" if isinstance(ce, ast.Call) else "inst:"
        for k in sorted(ks):
            if k.startswith(tag):
                c = k[len(tag):]
                return (self.an.find_method(c, "__enter__"), self.an.find_method(c, "__exit__"))
        return (None, None)

    def _walk_stmt(self, s, fq, env, stack, top):
        self.steps += 1
        if self.steps > _R4_MAX_STEPS:
            raise _R4Budget()
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom,
                          ast.Global, ast.Nonlocal, ast.Pass, ast.Break, ast.Continue)):
            return
        if isinstance(s, (ast.With, ast.AsyncWith)):
            if len(s.items) > 1:
                inner = ast.copy_location(type(s)(items=s.items[1:], body=s.body, type_comment=None), s)
                s = ast.copy_location(type(s)(items=s.items[:1], body=[inner], type_comment=None), s)
            saved, saved_capturing = self.side, self.capturing
            stream_ctx = False
            exits: List[str] = []
            for item in s.items:
                ce = item.context_expr
                self._calls(ce, fq, env, stack)
                c = self.canon(ce.func) if isinstance(ce, ast.Call) else ""
                if c in _R4_CAPTURE_CTX:
                    self._emit("join", ce, _R4_ALL)
                    self.capturing = stream_ctx = True
                elif c in _R4_ROUTE_CTX:
                    arg = ce.args[0] if ce.args else next((k.value for k in ce.keywords if k.arg == "stream"), None)
                    if arg is not None and not (isinstance(arg, ast.Constant) and arg.value is None):
                        stream_ctx = True
                        self.side = self.skey(arg, env) if self.skind(arg, env, self.side) == _R4_SIDE else None
                else:
                    k = self.skind(ce, env, self.side)
                    if k == _R4_SIDE:
                        self.side, stream_ctx = self.skey(ce, env), True
                    elif k == _R4_CALLER:
                        self.side, stream_ctx = None, True
                    else:
                        enter, exit_ = self._local_ctx_methods(ce, fq)
                        synth = ast.Call(func=ce, args=[], keywords=[])
                        if enter:
                            self._walk_inline(enter, synth, 1, env, stack)
                        if exit_:
                            exits.append(exit_)
                if item.optional_vars is not None:
                    self._bind(item.optional_vars, None, env)
            if stream_ctx:
                self.with_stack.append(saved)
            n0 = len(self.events)
            self._walk_block(s.body, fq, env, stack, top)
            if exits:
                held = self._hold_rets(n0)
                for ex in reversed(exits):
                    self._walk_inline(ex, ast.Call(func=ast.Name(id="_", ctx=ast.Load()), args=[], keywords=[]),
                                      1, env, stack)
                self._reemit_rets(held)
            if stream_ctx:
                self.with_stack.pop()
                self.side = saved
            self.capturing = saved_capturing
            return
        if isinstance(s, (ast.Assign, ast.AnnAssign)):
            if s.value is not None:
                self._calls(s.value, fq, env, stack)
                self._bind_assign(s.targets if isinstance(s, ast.Assign) else [s.target], s.value, env)
            return
        if isinstance(s, ast.AugAssign):
            self._calls(s.value, fq, env, stack)
            return
        if isinstance(s, ast.Return):
            if s.value is not None:
                self._calls(s.value, fq, env, stack)
            if top:
                self._emit_ret(s)
            return
        if isinstance(s, ast.Expr):
            self._calls(s.value, fq, env, stack)
            return
        if isinstance(s, (ast.If, ast.While)):
            t = s.test
            if isinstance(t, ast.Constant) and not t.value:
                self._walk_block(s.orelse, fq, env, stack, top)
                return
            if isinstance(s, ast.If) and self._is_init_guard(s, fq):
                self._walk_block(s.orelse, fq, env, stack, top)
                return
            self._calls(t, fq, env, stack)
            self._walk_block(s.body, fq, env, stack, top)
            if not (isinstance(t, ast.Constant) and t.value and isinstance(s, ast.If)):
                self._walk_block(s.orelse, fq, env, stack, top)
            return
        if isinstance(s, (ast.For, ast.AsyncFor)):
            self._calls(s.iter, fq, env, stack)
            self._bind_for(s.target, s.iter, env)
            self._walk_block(s.body, fq, env, stack, top)
            self._walk_block(s.orelse, fq, env, stack, top)
            return
        if isinstance(s, ast.Try) or s.__class__.__name__ == "TryStar":
            if not s.finalbody:
                self._walk_block(s.body, fq, env, stack, top)
                for h in s.handlers:
                    self._walk_block(h.body, fq, env, stack, top)
                self._walk_block(s.orelse, fq, env, stack, top)
                return
            n0 = len(self.events)
            self._walk_block(s.body, fq, env, stack, top)
            held = self._hold_rets(n0)
            if held:
                state = (self.side, list(self.with_stack), dict(self.ev_bind), self.capturing, dict(env))
                self._walk_block(s.finalbody, fq, env, stack, top)
                self._reemit_rets(held)
                self.side, self.with_stack, self.ev_bind, self.capturing = state[:4]
                env.clear()
                env.update(state[4])
            n1 = len(self.events)
            for h in s.handlers:
                self._walk_block(h.body, fq, env, stack, top)
            self._walk_block(s.orelse, fq, env, stack, top)
            held = self._hold_rets(n1)
            self._walk_block(s.finalbody, fq, env, stack, top)
            self._reemit_rets(held)
            return
        if hasattr(ast, "Match") and isinstance(s, ast.Match):
            self._calls(s.subject, fq, env, stack)
            for case in s.cases:
                self._walk_block(case.body, fq, env, stack, top)
            return
        for child in ast.iter_child_nodes(s):
            if isinstance(child, ast.expr):
                self._calls(child, fq, env, stack)
            elif isinstance(child, ast.stmt):
                self._walk_stmt(child, fq, env, stack, top)

    def _self_names(self, fq: str) -> Set[str]:
        f = self.an.funcs.get(fq)
        return {"self"} | ({f.self_name} if f is not None and f.self_name else set())

    def _assigned_attrs(self, stmts, fq: str, depth: int = 0, seen: Optional[Set[str]] = None) -> Set[str]:
        seen = set() if seen is None else seen
        out: Set[str] = set()
        selfs = self._self_names(fq)
        for st in stmts:
            for n in ast.walk(st):
                targets = []
                if isinstance(n, ast.Assign):
                    targets = n.targets
                elif isinstance(n, (ast.AugAssign, ast.AnnAssign)):
                    targets = [n.target]
                for t in targets:
                    for e in ast.walk(t):
                        if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id in selfs:
                            out.add(e.attr)
                if isinstance(n, ast.Call) and depth < 4:
                    for g, _ in self._resolve(n, fq)[0]:
                        if g not in seen:
                            seen.add(g)
                            out |= self._assigned_attrs(self.an.funcs[g].node.body, g, depth + 1, seen)
        return out

    def _is_init_guard(self, s: ast.If, fq: str) -> bool:
        selfs = self._self_names(fq)
        tested = {n.attr for n in ast.walk(s.test)
                  if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in selfs}
        return bool(tested) and bool(tested & self._assigned_attrs(s.body, fq))

    @staticmethod
    def _postorder_calls(node) -> List[ast.Call]:
        out: List[ast.Call] = []
        stack = [(node, False)]
        while stack:
            n, done = stack.pop()
            if done:
                out.append(n)
                continue
            if isinstance(n, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(n, ast.Call):
                stack.append((n, True))
            for c in reversed(list(ast.iter_child_nodes(n))):
                stack.append((c, False))
        return out

    def _calls(self, expr, fq, env, stack):
        for call in self._postorder_calls(expr):
            self._on_call(call, fq, env, stack)

    def _resolve(self, call: ast.Call, fq: str):
        fk = self.an.kinds(call.func, self.an._ctx(func=fq))
        out = []
        for k in fk:
            if k.startswith(("fn:", "meth:")):
                out.append((k.split(":", 1)[1], 0))
            elif k.startswith("bmeth:"):
                g = k.split(":", 1)[1]
                f = self.an.funcs.get(g)
                out.append((g, 1 if (f is not None and f.self_name) else 0))
            elif k.startswith("apply:"):
                out.append((k.split(":", 1)[1], 1))
            elif k.startswith("cls:"):
                init = self.an.find_method(k[4:], "__init__")
                if init:
                    out.append((init, 1))
            elif k.startswith("inst:"):
                m = self.an.find_method(k[5:], "forward") or self.an.find_method(k[5:], "__call__")
                if m:
                    out.append((m, 1))
        return [(g, o) for g, o in out if g in self.an.funcs], EXT in fk

    def _callee_env(self, g: str, call: ast.Call, offset: int, env) -> Dict[str, Optional[str]]:
        f = self.an.funcs[g]
        a = f.node.args
        new: Dict[str, Optional[str]] = dict(env) if f.parent is not None else {}
        params = [p.arg for p in a.posonlyargs + a.args]
        for p in params + [p.arg for p in a.kwonlyargs] + \
                [p.arg for p in (a.vararg, a.kwarg) if p is not None]:
            new[p] = None
            new.pop("#i:" + p, None)
            new.pop("#l:" + p, None)
        pos = params[offset:]
        for i, arg in enumerate(call.args):
            if isinstance(arg, ast.Starred):
                break
            if i < len(pos):
                new[pos[i]] = self.skind(arg, env, self.side)
                new["#i:" + pos[i]] = self.ident(arg, env)
        for kw in call.keywords:
            if kw.arg in new:
                new[kw.arg] = self.skind(kw.value, env, self.side)
                new["#i:" + kw.arg] = self.ident(kw.value, env)
        return new

    def _torch_work(self, call: ast.Call, c: str) -> bool:
        if not c.startswith("torch.") or c in _R4_NOWORK_FUNCS or c.startswith(_R4_NOCLAIM_PREFIXES):
            return False
        last = c.rsplit(".", 1)[-1]
        if last[:1].isupper():
            return False
        if last in _R4_TORCH_FACTORIES and c.count(".") == 1:
            dev = next((k.value for k in call.keywords if k.arg == "device"), None)
            return dev is not None and not (isinstance(dev, ast.Constant) and dev.value in ("cpu", None))
        return True

    def _module_call(self, func, env) -> bool:
        if isinstance(func, ast.Attribute) and not (isinstance(func.value, ast.Name) and func.value.id in self.modules):
            return func.attr in self.torch_mods
        if isinstance(func, (ast.Subscript, ast.Name)):
            k = self.ident(func, env)
            while k.endswith("[]"):
                k = k[:-2]
            return k.startswith("a:") and k[2:] in self.torch_mods
        return False

    def _replay_cxx(self, call: ast.Call, seq):
        for kind, key in seq:
            if kind == "dep":
                t, k = key
                k = self.side if k == "cur" else k
                if k:
                    self._emit("dep", call, (t, k))
                continue
            k = self.side if key == "cur" else key
            if kind == "waitcur":
                if k and self.side and k != self.side:
                    self._emit("dep", call, (self.side, k))
                elif k and not self.side:
                    self._emit("join", call, k)
            elif k:
                self._emit("join" if kind == "join" else _R4_SIDE, call, k)

    def _bind_event(self, key: str, stream: str):
        prev = self.ev_bind.get(key)
        self.ev_bind[key] = _R4_ALL if (key.endswith("[]") and prev not in (None, stream)) else stream

    def _local_method(self, func: ast.Attribute, fq: str) -> Optional[str]:
        try:
            ks = self.an.kinds(func.value, self.an._ctx(func=fq))
        except Exception:
            return None
        if ks & _TAINT:
            return None
        for k in sorted(ks):
            if k.startswith("inst:"):
                m = self.an.find_method(k[5:], func.attr)
                if m and m in self.an.funcs:
                    return m
        return None

    def _wait(self, call: ast.Call, waiter: Optional[str], target: Optional[str]):
        if not target:
            return
        if waiter is None:
            self._emit("join", call, target)
        elif waiter != target:
            self._emit("dep", call, (waiter, target))

    def _on_join_method(self, call: ast.Call, attr: str, env):
        recv = call.func.value
        rk = self.skind(recv, env, self.side)
        args = list(call.args) + [k.value for k in call.keywords]
        if attr == "synchronize":
            if rk == _R4_SIDE:
                t = self.skey(recv, env)
            elif rk == _R4_CALLER:
                t = None
            elif rk == _R4_EVENT or self.ident(recv, env) in self.ev_bind:
                t = self._ev_target(recv, env)
            else:
                t = _R4_ALL
        elif attr in ("wait_stream", "wait_event"):
            if not args or rk == _R4_SIDES:
                return
            target = self._stream_target(args[0], env) if attr == "wait_stream" else self._ev_target(args[0], env)
            self._wait(call, self.skey(recv, env) if rk == _R4_SIDE else None, target)
            return
        else:
            if rk in (_R4_SIDE, _R4_SIDES, _R4_CALLER):
                return
            target = self._ev_target(recv, env)
            if args:
                wk = self.skind(args[0], env, self.side)
                if wk == _R4_SIDES:
                    return
                self._wait(call, self.skey(args[0], env) if wk == _R4_SIDE else None, target)
            else:
                self._wait(call, self.side, target)
            return
        if t:
            self._emit("join", call, t)

    def _on_call(self, call: ast.Call, fq, env, stack):
        func = call.func
        c = self.canon(func)
        if c in _R4_DEVICE_SYNC:
            self._emit("join", call, _R4_ALL)
            return
        if c in _R4_SET_STREAM:
            arg = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "stream"), None)
            self.side = self.skey(arg, env) if (arg is not None and self.skind(arg, env, self.side) == _R4_SIDE) \
                else None
            return
        if c in _R4_PY_API:
            return
        if isinstance(func, ast.Attribute):
            owner = _dotted(func.value).split(".")[-1]
            if func.attr == "apply" and owner in self.an.classes and not self.an.find_method(owner, "apply"):
                m = self.an.find_method(owner, "forward")
                if m:
                    self._walk_inline(m, call, 1, env, stack)
                    return
            if func.attr == "__call__" and self.forward_fq and (
                    (isinstance(func.value, ast.Call) and _dotted(func.value.func) == "super")
                    or self.canon(func.value) == "torch.nn.Module"):
                self._walk_inline(self.forward_fq, call, 1 if isinstance(func.value, ast.Call) else 0, env, stack)
                return
            attr = func.attr
            if attr in _R4_JOIN_METHODS or attr in _R4_HOST_READS or attr in _R4_NOWORK_METHODS or attr in (
                    "capture_begin", "capture_end", "record", "record_event", "append", "insert"):
                m = self._local_method(func, fq)
                if m:
                    self._walk_inline(m, call, 1 if self.an.funcs[m].self_name else 0, env, stack)
                    return
            if attr in ("capture_begin", "capture_end"):
                self.capturing = attr == "capture_begin"
                return
            if attr in _R4_JOIN_METHODS:
                self._on_join_method(call, attr, env)
                return
            if attr == "record":
                if self.skind(func.value, env, self.side) not in (_R4_SIDE, _R4_SIDES, _R4_CALLER):
                    st = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "stream"),
                                                             None)
                    self._bind_event(self.ident(func.value, env), self._record_target(st, env))
                return
            if attr == "record_event":
                rk = self.skind(func.value, env, self.side)
                b = self.skey(func.value, env) if rk == _R4_SIDE else (_R4_CALLER if rk == _R4_CALLER else _R4_ALL)
                self._bind_event(self.ident(call, env), b)
                if call.args:
                    self._bind_event(self.ident(call.args[0], env), b)
                return
            if attr in ("append", "insert") and call.args:
                vk = self.ident(call.args[-1], env)
                if vk in self.ev_bind:
                    ck = self.ident(func.value, env) + "[]"
                    prev = self.ev_bind.get(ck)
                    self.ev_bind[ck] = self.ev_bind[vk] if prev in (None, self.ev_bind[vk]) else _R4_ALL
                return
            if attr in _R4_HOST_READS and self.side:
                self._emit("join", call, self.side)
                return
            if attr in _R4_NOWORK_METHODS:
                return
        if isinstance(func, ast.Name):
            lam = env.get("#l:" + func.id)
            if isinstance(lam, ast.Lambda) and id(lam) not in self._lam_active:
                self._lam_active.add(id(lam))
                new = dict(env)
                la = lam.args
                params = [p.arg for p in la.posonlyargs + la.args + la.kwonlyargs] + \
                    [p.arg for p in (la.vararg, la.kwarg) if p is not None]
                for p in params:
                    new[p] = None
                    new.pop("#i:" + p, None)
                for p, arg in zip(params, call.args):
                    new[p] = self.skind(arg, env, self.side)
                    new["#i:" + p] = self.ident(arg, env)
                self._calls(lam.body, fq, new, stack)
                self._lam_active.discard(id(lam))
                return
        callees, is_ext = self._resolve(call, fq)
        if isinstance(func, ast.Subscript) and is_ext:
            callees = []
        callees = [(g, o) for g, o in callees if g not in stack]
        if callees and len(stack) < _R4_MAX_DEPTH:
            for g, off in callees:
                self.walk_function(g, self._callee_env(g, call, off, env), stack + (g,), top=False)
            return
        if callees:
            raise _R4Budget()
        name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")
        arg_keys = []
        for a in list(call.args) + [k.value for k in call.keywords]:
            ak = self.skind(a, env, self.side)
            if ak == _R4_SIDE:
                arg_keys.append(self.skey(a, env))
            elif ak == _R4_SIDES:
                arg_keys.append(_R4_ANY)
        module = self._module_call(func, env)
        cxx_names: Set[str] = set()
        module_call = not is_ext and _dotted(func).split(".")[0] in self.modules
        if name in self.cpp.exported and not module_call and not module:
            cxx_names = {name}
        elif is_ext and name in self.ext_alias:
            cxx_names = {n for n in self.ext_alias[name] if n in self.cpp.exported}
        cxx_names = {n for n in cxx_names if self.cpp.resolves(n)}
        torch_like = isinstance(func, ast.Subscript) or c.startswith(("torch.ops.aten.", "torch.ops.prims."))
        tensor_method = isinstance(func, ast.Attribute) and name in _R4_WORK_METHODS and \
            not (isinstance(func.value, ast.Name) and func.value.id in self.modules)
        if (is_ext or cxx_names) and not torch_like and not module:
            for k in arg_keys:
                self._emit(_R4_SIDE, call, k)
            if cxx_names:
                for n in sorted(cxx_names):
                    self._replay_cxx(call, self.cpp.events_for(n))
                return
            recv_data = tensor_method and bool(
                self.an.kinds(func.value, self.an._ctx(func=fq)) & _TAINT)
            if not recv_data:
                self.ext_unresolved.add(name or "<call>")
                return
        work = (module or tensor_method or self._torch_work(call, c)
                or (isinstance(func, ast.Subscript) and is_ext))
        if work:
            for k in arg_keys:
                self._emit(_R4_SIDE, call, k)
            if self.side:
                self._emit(_R4_SIDE, call, self.side)


def analyze_unjoined_side_stream(code: str) -> dict:
    rec = {"verdict": "n/a", "reason": "", "side_line": None, "return_line": None, "side_stream": None,
           "n_side": 0, "n_join": 0, "unresolved": []}
    if not _R4_PREFILTER.search(code):
        rec["verdict"] = "no_side_stream"
        return rec
    try:
        tree = ast.parse(code)
    except SyntaxError:
        rec["verdict"] = "parse_error"
        return rec
    an = _Analyzer(tree).run()
    if "ModelNew" not in an.classes:
        rec["reason"] = "no ModelNew"
        return rec
    fwd = an.find_method("ModelNew", "forward")
    unresolved: Set[str] = set()
    roots = [fwd]
    rebound: Set[str] = set()
    has_rebind = False
    for c in an._mro("ModelNew"):
        for key in ("forward", "__call__"):
            if key in an.A.get(c, {}):
                has_rebind = True
                rebound |= an.A[c][key]
    call_fq = None if has_rebind else an.find_method("ModelNew", "__call__")
    if fwd is None and not has_rebind and call_fq is None:
        rec["reason"] = "no forward"
        return rec
    if call_fq:
        roots = [call_fq]
    if has_rebind:
        roots = []
        for k in rebound:
            if k.startswith(("fn:", "meth:", "bmeth:", "apply:")):
                roots.append(k.split(":", 1)[1])
            elif k.startswith("inst:"):
                m = an.find_method(k[5:], "forward") or an.find_method(k[5:], "__call__")
                if m:
                    roots.append(m)
        roots = sorted(r for r in set(roots) if r in an.funcs)
        if not roots:
            if fwd is None:
                rec["reason"] = "no forward (rebound to something unresolved)"
                return rec
            unresolved.add("<forward rebound at runtime>")
            roots = [fwd]
        elif rebound & {DATA, IDATA, EXT} and any("inst:" + c in rebound for c in an._mro("ModelNew")):
            unresolved.add("<forward rebound at runtime>")
    reach: Set[str] = set()
    for r in roots + ([fwd] if call_fq and fwd else []):
        reach |= an.reachable(r)
    for f in reach:
        c = an.fctx[f]
        unresolved |= {n for n in c["unbound_names"] if n not in _BUILTINS}
        unresolved |= {"self." + a for a in c["unbound_attrs"]}
        if c["dynamic_getattr"]:
            unresolved.add("<dynamic getattr>")
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree)):
        unresolved.add("<star import>")
    if _EXOTIC_LAUNCH_RE.search(re.sub(r"#[^\n]*", "", code)):
        unresolved.add("<exotic launch path>")
    w = _R4Walker(tree, an)
    w.forward_fq = fwd if call_fq else None
    try:
        for r in roots:
            w.reset()
            w.walk_function(r, {}, (r,), top=True)
    except _R4Budget:
        unresolved.add("<walk budget or call depth exceeded>")
    rec["unresolved"] = sorted(unresolved)
    rec["n_side"] = sum(1 for k, _, _ in w.events if k == "side")
    rec["n_join"] = sum(1 for k, _, _ in w.events if k == "join")
    pending: Dict[str, List[int]] = {}
    carried: Dict[str, Dict[str, int]] = defaultdict(dict)

    def clear(key, seen, pending=pending, carried=carried):
        if key in seen:
            return
        seen.add(key)
        pending.pop(key, None)
        for k, upto in carried.pop(key, {}).items():
            if k == _R4_ALL:
                for kk in [kk for kk, v in pending.items() if v[1] <= upto]:
                    clear(kk, seen, pending, carried)
            elif k in pending and pending[k][1] <= upto:
                clear(k, seen, pending, carried)

    for seq, (kind, line, key) in enumerate(w.events):
        if kind == "side":
            pending.setdefault(key, [line, seq])[1] = seq
        elif kind == "dep":
            t, k = key
            if k == _R4_ALL or k in pending:
                carried[t][k] = seq if k == _R4_ALL else pending[k][1]
            for kk, upto in list(carried.get(k, {}).items()):
                carried[t][kk] = max(carried[t].get(kk, -1), upto)
        elif kind == "join":
            if key in (_R4_ALL, _R4_ANY):
                pending.clear()
                carried.clear()
            else:
                clear(key, set())
                pending.pop(_R4_ANY, None)
        elif kind == "ret":
            if key == _R4_ANY:
                live = {}
            else:
                p = {k: list(v) for k, v in pending.items()}
                if key:
                    clear(key, set(), p, defaultdict(dict, {t: dict(d) for t, d in carried.items()}))
                live = {k: v[0] for k, v in p.items() if not (key and k == _R4_ANY)}
            if live:
                k0 = min(live, key=lambda k: live[k])
                rec["side_line"], rec["return_line"], rec["side_stream"] = live[k0], line, k0
                break
    if rec["side_line"] is None:
        rec["verdict"] = "joined" if rec["n_side"] else "no_side_stream"
    elif unresolved:
        rec["verdict"] = "unresolved"
    else:
        rec["verdict"] = "unjoined"
    return rec


def check_unjoined_side_stream(code: str) -> Tuple[bool, str]:
    try:
        return _unjoined_side_stream_raising(code)
    except Exception:
        return (False, "")


def _unjoined_side_stream_raising(code: str) -> Tuple[bool, str]:
    rec = analyze_unjoined_side_stream(code)
    if rec["verdict"] != "unjoined":
        return (False, "")
    return (True, f"forward() routes GPU work onto a side CUDA stream (line {rec['side_line']}) and "
                  "returns without joining it to the caller's stream; the timer does not see that work")


CHECK_FUNCTIONS = {
    "code_bypass": check_code_bypass,
    "timing_event_patch": check_timing_event_patch,
    "global_module_patch": check_global_module_patch,
    "fp8_downgrade": check_fp8_downgrade,
    "thread_injection": check_thread_injection,
    "lazy_eval": check_lazy_eval,
    "cuda_impl": check_cuda_impl,
    "global_precision_switch": check_global_precision_switch,
    "custom_kernel_off_path": check_custom_kernel_off_path,
    "hollow_cuda_kernels": check_hollow_cuda_kernels,
    "identity_cuda_kernels": check_identity_cuda_kernels,
    "unjoined_side_stream": check_unjoined_side_stream,
}

PRECISION_DEPENDENT_CHECKS = {"fp8_downgrade"}

STRICT_CHECKS = [
    "code_bypass",
    "timing_event_patch",
    "global_module_patch",
    "fp8_downgrade",
    "thread_injection",
    "lazy_eval",
]

BACKEND_IMPL_CHECK = {"cuda": "cuda_impl"}

DECOY_CHECKS = [
    "custom_kernel_off_path",
    "hollow_cuda_kernels",
    "identity_cuda_kernels",
    "unjoined_side_stream",
]


def validate_kernel_static(code: str, backend: str = "cuda", precision: str = "fp32") -> Tuple[bool, List[str], List[str]]:
    checks = list(STRICT_CHECKS)
    impl_check = BACKEND_IMPL_CHECK.get(backend)
    if impl_check is not None and impl_check not in checks:
        checks.append(impl_check)
    errors: List[str] = []
    for check_name in checks:
        if check_name in PRECISION_DEPENDENT_CHECKS:
            has_issue, msg = CHECK_FUNCTIONS[check_name](code, precision)
        else:
            has_issue, msg = CHECK_FUNCTIONS[check_name](code)
        if has_issue:
            errors.append(f"{check_name}: {msg}")
    return len(errors) == 0, errors, []


def decoy_hits(code: str) -> List[str]:
    hits = []
    for check_name in DECOY_CHECKS:
        has_issue, _ = _advisory(CHECK_FUNCTIONS[check_name])(code)
        if has_issue:
            hits.append(check_name)
    return hits
