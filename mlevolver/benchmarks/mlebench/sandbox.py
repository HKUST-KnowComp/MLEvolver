from __future__ import annotations

import ctypes
import hashlib
import os
import stat
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38

_EXECUTE, _WRITE_FILE, _READ_FILE, _READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
_REFER, _TRUNCATE = 1 << 13, 1 << 14
_FILE_ONLY_RIGHTS = _EXECUTE | _WRITE_FILE | _READ_FILE | _TRUNCATE

_SYSTEM_READ_ONLY = ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc", "/opt", "/proc", "/sys",
                     "/run", "/var", "/snap")
_HOME_READ_ONLY = (".local/lib", ".local/bin", "nltk_data")
_HOME_READ_WRITE = (".cache/huggingface", ".cache/torch", ".cache/matplotlib",
                    ".cache/fontconfig", ".config/matplotlib", ".keras", ".nv")
_PROC_READ_WRITE = ("/proc/self/task",)
_SHORT_TMP_ROOT = Path("/tmp")


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _libc():
    return ctypes.CDLL(None, use_errno=True)


def landlock_abi() -> int:
    if not sys.platform.startswith("linux"):
        return 0
    try:
        abi = _libc().syscall(_SYS_LANDLOCK_CREATE_RULESET, None, ctypes.c_size_t(0),
                              ctypes.c_uint32(_LANDLOCK_CREATE_RULESET_VERSION))
    except Exception:
        return 0
    return max(0, int(abi))


def _handled_fs_rights(abi: int) -> int:
    rights = (1 << 13) - 1
    if abi >= 2:
        rights |= _REFER
    if abi >= 3:
        rights |= _TRUNCATE
    return rights


def _raise_errno(what: str) -> None:
    err = ctypes.get_errno()
    raise OSError(err, f"{what}: {os.strerror(err)}")


def apply_landlock(read_only: list[str], read_write: list[str]) -> None:
    libc = _libc()
    abi = landlock_abi()
    if abi < 1:
        raise OSError("Landlock is not available on this kernel")
    handled = _handled_fs_rights(abi)
    attr = _RulesetAttr(handled)
    ruleset_fd = libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, ctypes.byref(attr),
                              ctypes.c_size_t(ctypes.sizeof(attr)), ctypes.c_uint32(0))
    if ruleset_fd < 0:
        _raise_errno("landlock_create_ruleset")
    try:
        for paths, access in ((read_only, handled & (_EXECUTE | _READ_FILE | _READ_DIR)),
                              (read_write, handled)):
            for p in paths:
                try:
                    fd = os.open(p, os.O_PATH | os.O_CLOEXEC)
                except OSError:
                    continue
                try:
                    allowed = access if stat.S_ISDIR(os.fstat(fd).st_mode) else access & _FILE_ONLY_RIGHTS
                    rule = _PathBeneathAttr(allowed, fd)
                    if libc.syscall(_SYS_LANDLOCK_ADD_RULE, ctypes.c_int(ruleset_fd),
                                    ctypes.c_int(_LANDLOCK_RULE_PATH_BENEATH),
                                    ctypes.byref(rule), ctypes.c_uint32(0)) != 0:
                        _raise_errno(f"landlock_add_rule({p})")
                finally:
                    os.close(fd)
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            _raise_errno("prctl(PR_SET_NO_NEW_PRIVS)")
        if libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ctypes.c_int(ruleset_fd), ctypes.c_uint32(0)) != 0:
            _raise_errno("landlock_restrict_self")
    finally:
        os.close(ruleset_fd)


@dataclass(frozen=True)
class SolutionSandbox:
    read_only: tuple[str, ...]
    read_write: tuple[str, ...]
    tmp_dir: str

    def env(self, base: dict[str, str] | None) -> dict[str, str]:
        env = dict(os.environ if base is None else base)
        env.update(TMPDIR=self.tmp_dir, TMP=self.tmp_dir, TEMP=self.tmp_dir)
        return env

    def preexec(self) -> Callable[[], None]:
        ro, rw = list(self.read_only), list(self.read_write)
        return lambda: apply_landlock(ro, rw)


def _public_view_targets(view: Path) -> list[str]:
    out: list[str] = []
    stack = [view]
    while stack:
        d = stack.pop()
        for entry in os.scandir(d):
            p = Path(entry.path)
            if entry.is_symlink():
                out.append(str(p.resolve()))
            elif entry.is_dir(follow_symlinks=False):
                stack.append(p)
    return out


def _short_tmp_alias(tmp_dir: Path) -> str:
    link = _SHORT_TMP_ROOT / f"mle-sbx-{hashlib.sha1(str(tmp_dir).encode()).hexdigest()[:12]}"
    try:
        if not (link.is_symlink() and os.readlink(link) == str(tmp_dir)):
            if link.is_symlink():
                link.unlink()
            link.symlink_to(tmp_dir, target_is_directory=True)
        return str(link)
    except OSError:
        return str(tmp_dir)


def sandbox_paths(workspace: Path) -> tuple[list[str], list[str]]:
    workspace = Path(workspace).resolve()
    run_root = workspace.parent
    home = Path.home()
    python_dirs = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix,
                   str(Path(os.path.realpath(sys.executable)).parent)}
    read_only = [*_SYSTEM_READ_ONLY, *sorted(python_dirs),
                 *(str(home / rel) for rel in _HOME_READ_ONLY),
                 str(run_root)]
    read_write = [str(workspace), str(run_root / "tmp"), "/dev/shm", "/dev", *_PROC_READ_WRITE,
                  *(str(home / rel) for rel in _HOME_READ_WRITE)]
    return read_only, read_write


def solution_sandbox_for(workspace: Path) -> SolutionSandbox | None:
    workspace = Path(workspace).resolve()
    run_root = workspace.parent
    view = run_root / "data"
    if view.is_symlink() or not view.is_dir():
        return None
    tmp_dir = run_root / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    tmp_env = _short_tmp_alias(tmp_dir)
    home = Path.home()
    for rel in _HOME_READ_WRITE[:4]:
        (home / rel).mkdir(parents=True, exist_ok=True)
    read_only, read_write = sandbox_paths(workspace)
    return SolutionSandbox(tuple(read_only + _public_view_targets(view)), tuple(read_write), tmp_env)


def sandbox_unavailable_message() -> str:
    return (
        "error: refusing to run solution.py without the filesystem sandbox: Landlock is not "
        "available on this kernel (needs Linux >= 5.13 with the landlock LSM enabled). "
        "Pass --sandbox off to run unsandboxed -- the solution can then read the "
        "competition's private answers."
    )
