# SPDX-License-Identifier: Apache-2.0
"""Run generated benchmark code in a resource-limited Python subprocess.

The child sets its own limits. A ``preexec_fn`` child forked from the threaded
server can hang before exec while it holds the listening socket.
"""

from __future__ import annotations

import os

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
(deny file-write*)
(allow file-write* (subpath (param "WORK_DIR")) (literal "/dev/null"))
"""


def limited_python_command(
    script_path: str, memory_limit_bytes: int, cpu_limit_seconds: int
) -> list[str]:
    """Argv that runs ``script_path`` with RLIMIT_AS and RLIMIT_CPU applied.

    The child has no network access and can write only inside the script's
    directory.
    """
    # Seatbelt matches resolved paths, e.g. /private/var rather than /var.
    work_dir = os.path.realpath(os.path.dirname(script_path))
    return [
        "/usr/bin/sandbox-exec",
        "-D",
        f"WORK_DIR={work_dir}",
        "-p",
        _PROFILE,
        "python3",
        "-c",
        _LAUNCHER,
        str(memory_limit_bytes),
        str(cpu_limit_seconds),
        script_path,
    ]
