# SPDX-License-Identifier: Apache-2.0
"""Run generated benchmark code in a resource-limited Python subprocess.

The child sets its own limits. A ``preexec_fn`` child forked from the threaded
server can hang before exec while it holds the listening socket.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

_LAUNCHER = """\
import os, resource, sys
mem, cpu, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
for limit, value in ((resource.RLIMIT_AS, mem), (resource.RLIMIT_CPU, cpu)):
    try:
        resource.setrlimit(limit, (value, value))
    except (ValueError, OSError):
        pass
sys.argv = [path]
sys.path[0] = os.path.dirname(path)
with open(path) as f:
    code = compile(f.read(), path, "exec")
exec(code, {"__name__": "__main__", "__file__": path, "__builtins__": __builtins__})
"""

_PROFILE = """\
(version 1)
(allow default)
(deny network*)
(deny process-fork signal lsopen appleevent-send job-creation user-preference-write)
(deny process-exec*)
(allow process-exec (subpath (param "PYTHON_PREFIX")))
(deny file-write*)
(allow file-write* (subpath (param "WORK_DIR")) (literal "/dev/null"))
"""


def limited_python_command(
    script_path: str, memory_limit_bytes: int, cpu_limit_seconds: int
) -> list[str]:
    """Argv that runs ``script_path`` with RLIMIT_AS and RLIMIT_CPU applied.

    The profile denies network access, writes outside the script's directory,
    fork, exec outside the interpreter's installation, signals to other
    processes, LaunchServices opens, Apple events, launchd job creation and
    preference writes.
    """
    # Seatbelt matches resolved paths, e.g. /private/var rather than /var.
    work_dir = os.path.realpath(os.path.dirname(script_path))
    # A framework build's bin/python3.x re-execs Python.app inside its prefix.
    python_prefix = os.path.realpath(sys.base_prefix)
    return [
        "/usr/bin/sandbox-exec",
        "-D",
        f"WORK_DIR={work_dir}",
        "-D",
        f"PYTHON_PREFIX={python_prefix}",
        "-p",
        _PROFILE,
        sys.executable,
        "-c",
        _LAUNCHER,
        str(memory_limit_bytes),
        str(cpu_limit_seconds),
        script_path,
    ]


def run_limited_python(
    code: str, memory_limit_bytes: int, cpu_limit_seconds: int, **run_kwargs
) -> subprocess.CompletedProcess:
    """``subprocess.run`` of ``code`` under ``limited_python_command``.

    The script goes in a new private directory, which is removed with
    everything in it afterwards.
    """
    with tempfile.TemporaryDirectory(prefix="omlx-eval-") as run_dir:
        script_path = os.path.join(run_dir, "solution.py")
        with open(script_path, "w") as f:
            f.write(code)
        return subprocess.run(
            limited_python_command(script_path, memory_limit_bytes, cpu_limit_seconds),
            **run_kwargs,
        )
