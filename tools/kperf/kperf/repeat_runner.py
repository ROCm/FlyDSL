"""Run a kernel script with every host-side @flyc.jit launch repeated N times.

    python -m kperf.repeat_runner N script.py [script args...]

The script itself is unchanged: it is executed with runpy as __main__, after JitFunction.__call__
has been wrapped so that each top-level call launches N times with the same arguments. This is
how one run gets "launch 1 (cold), launch 2, ..." of the same kernel on the same data.

Only meaningful for kernels whose launch can be repeated on the same buffers (a GEMM that
overwrites its output can; one that accumulates into it cannot - its result check will fail).
"""

from __future__ import annotations

import runpy
import sys


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    repeat = int(sys.argv[1])
    script = sys.argv[2]
    sys.argv = sys.argv[2:]
    if repeat > 1:
        from flydsl.compiler.jit_function import JitFunction

        original = JitFunction.__call__
        depth = [0]

        def repeated(self, *args, **kwargs):
            if depth[0]:
                return original(self, *args, **kwargs)
            depth[0] += 1
            try:
                result = original(self, *args, **kwargs)
                for _ in range(repeat - 1):
                    original(self, *args, **kwargs)
                return result
            finally:
                depth[0] -= 1

        JitFunction.__call__ = repeated
        print(f"kperf: every host launch is repeated {repeat} times", file=sys.stderr)
    runpy.run_path(script, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
