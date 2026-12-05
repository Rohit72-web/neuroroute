from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from app.config import get_config

_BLOCKED_IMPORTS = {
    "os",
    "subprocess",
    "sys",
    "shutil",
    "socket",
    "requests",
    "urllib",
    "http",
    "ctypes",
    "importlib",
}

_MAX_OUTPUT_BYTES = 10 * 1024


@dataclass
class SandboxResult:
    ok: bool
    stdout: str
    stderr: str
    runtime_ms: int
    error: str | None = None


def check_ast_safety(code: str) -> str | None:
    """Return an error reason if code uses disallowed imports or builtins, else None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _BLOCKED_IMPORTS or root == "pathlib":
                    return f"Blocked import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _BLOCKED_IMPORTS or root == "pathlib":
                return f"Blocked import from: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"__import__", "eval", "exec", "open"}:
                return f"Blocked call: {node.func.id}"
    return None


_PREAMBLE = """
import socket as _nr_sock
def _nr_blocked(*args, **kwargs):
    raise RuntimeError("Network disabled in sandbox")
_nr_sock.socket = _nr_blocked
del _nr_sock
"""


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
    else:
        import signal

        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()


def run_in_sandbox(
    code: str,
    timeout_s: float | None = None,
    memory_mb: int | None = None,
) -> SandboxResult:
    cfg = get_config()
    t_limit = float(timeout_s or cfg.sandbox.get("timeout_s", 10))
    mem_mb = int(memory_mb or cfg.sandbox.get("memory_mb", 256))

    ast_err = check_ast_safety(code)
    if ast_err:
        return SandboxResult(ok=False, stdout="", stderr=ast_err, runtime_ms=0, error=ast_err)

    full_code = _PREAMBLE + "\n" + code
    if os.name != "nt":
        mem_bytes = mem_mb * 1024 * 1024
        rlimit_prefix = (
            "import resource\n"
            f"resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))\n"
        )
        full_code = rlimit_prefix + full_code

    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="nr_sandbox_") as tmpdir:
        script_path = Path(tmpdir) / "run.py"
        script_path.write_text(full_code, encoding="utf-8")

        env = {"PATH": os.environ.get("PATH", "")}
        if os.name == "nt" and "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

        popen_kwargs: dict = {
            "cwd": tmpdir,
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen([sys.executable, str(script_path)], **popen_kwargs)
        try:
            out_b, err_b = proc.communicate(timeout=t_limit)
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc)
            try:
                proc.communicate(timeout=2)
            except Exception:
                pass
            runtime_ms = int((time.perf_counter() - start) * 1000)
            return SandboxResult(
                ok=False,
                stdout="",
                stderr="TimeoutExpired",
                runtime_ms=runtime_ms,
                error=f"Timeout after {t_limit}s",
            )

        runtime_ms = max(1, int((time.perf_counter() - start) * 1000))
        stdout = out_b[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        stderr = err_b[:_MAX_OUTPUT_BYTES].decode("utf-8", errors="replace")
        ok = proc.returncode == 0
        return SandboxResult(
            ok=ok,
            stdout=stdout,
            stderr=stderr,
            runtime_ms=runtime_ms,
            error=None if ok else (stderr.strip() or f"Exit code {proc.returncode}"),
        )
