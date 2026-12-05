# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors
"""Record the launch a shipped host function makes, with the compile hints it makes it under.

A case file for ``run_arm.py`` should not retype the launcher's arguments of a
kernel behind a host wrapper, and it must compile under the hints the wrapper
sets (``llvm_options``, fast math, ...): without them the case compiles another
build. ``record_launch`` calls the host function once with the callee it
launches through replaced by a recorder, and returns that call::

    from record_launch import record_launch

    launch = record_launch(host_fn, "launch_flash_attn_generic", q, k, v, o, B, S, lse=lse, stream=None)
    JIT = launch.callee
    ...
    return {"C": o, "args": launch.args, "hints": launch.hints}   # run_arm.py compiles under "hints"

The callee is found by name where the host function looks it up when it calls
it: a free variable of a closure (``host_fn.__code__.co_freevars``) or a global
of the host function's module, such as ``_run_compiled`` imported from
``kernels/common/tensor_shim.py``. A dispatcher like that takes the launcher as
its first argument: ``Launch.through()`` makes that argument ``callee`` and the
rest ``args``::

    launch = record_launch(host_fn, "_run_compiled", a, b, c).through()

``host_fn`` and ``name`` are positional only, so every keyword reaches the host
function, one named ``name`` too.
"""

from dataclasses import dataclass, field


@dataclass
class Launch:
    callee: object
    args: tuple
    kwargs: dict = field(default_factory=dict)
    hints: dict = field(default_factory=dict)

    def __call__(self):
        """Call the callee with the recorded arguments, under the recorded hints."""
        from flydsl.compiler.kernel_function import CompilationContext

        with CompilationContext.compile_hints(self.hints):
            return self.callee(*self.args, **self.kwargs)

    def through(self) -> "Launch":
        """The call a dispatcher makes: its first argument is the callee, the rest are the arguments."""
        if not self.args:
            raise TypeError(f"record_launch: {self.callee!r} was called without the launcher as its first argument")
        return Launch(self.args[0], tuple(self.args[1:]), self.kwargs, self.hints)


class _Recorded(Exception):
    """Raised by the recorder: it ends the host function at the launch, before anything runs."""


def _slot(host_fn, name):
    """``(get, put)`` of the binding of ``name`` that ``host_fn`` reads when it runs."""
    code = getattr(host_fn, "__code__", None)
    if code is None:
        raise TypeError(f"record_launch: {host_fn!r} is not a Python function")
    if name in code.co_freevars:
        cell = host_fn.__closure__[code.co_freevars.index(name)]

        def put(value):
            cell.cell_contents = value

        return (lambda: cell.cell_contents), put
    scope = host_fn.__globals__
    if name in scope:
        return (lambda: scope[name]), (lambda value: scope.__setitem__(name, value))
    raise LookupError(
        f"record_launch: {host_fn.__qualname__} has no free variable or module global {name!r}; "
        f"its free variables are: {', '.join(code.co_freevars) or 'none'}"
    )


def record_launch(host_fn, name, /, *args, **kwargs) -> Launch:
    """Call ``host_fn(*args, **kwargs)`` up to its call of ``name`` and return that call as a :class:`Launch`.

    ``hints`` is ``CompilationContext.get_compile_hints()`` at the call: what the
    host function entered around it, merged with what the caller had entered.
    The binding of ``name`` is restored before this returns, also on an error.
    """
    from flydsl.compiler.kernel_function import CompilationContext

    get, put = _slot(host_fn, name)
    original = get()

    def recorder(*call_args, **call_kwargs):
        raise _Recorded(call_args, call_kwargs, dict(CompilationContext.get_compile_hints()))

    put(recorder)
    try:
        host_fn(*args, **kwargs)
    except _Recorded as recorded:
        call_args, call_kwargs, hints = recorded.args
    else:
        raise RuntimeError(f"record_launch: {host_fn.__qualname__} returned without calling {name!r}")
    finally:
        put(original)
    return Launch(original, tuple(call_args), call_kwargs, hints)
