<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Copyright (c) 2026 FlyDSL Project Contributors -->

# Control Flow

In `@flyc.kernel` and `@flyc.jit` functions you write `if`, `for` and `while` as in Python. This page
lists where they behave differently, and the patterns to avoid.

The differences all come from one fact: FlyDSL runs your function once, as Python, to trace it. A
condition or loop bound that is a Python value, such as a `Constexpr` argument, is decided during that
run, as in Python. One that is known only when the kernel runs, such as a comparison with
`fx.thread_idx.x` or with an `fx.Int32` argument (see
[Compile-time and run-time values](arithmetic_types.md#compile-time-and-run-time-values)), cannot be.
The statement becomes a **runtime branch or loop**, and its body is traced once, however many times it
runs on the device. A Python `print` in such a loop prints once.

The statements are rewritten in the decorated function and the functions defined inside it. A helper
defined at module level and called from a kernel runs as plain Python: an `if` or `while` on a runtime
value raises `RuntimeError`, a `range(...)` loop in it is a Python loop, and `fx.range` raises
`RuntimeError`. Define such a helper inside the kernel, or decorate it with `@flyc.jit`.

## Which statements run at runtime

| You write                                                 | What happens                                      |
| --------------------------------------------------------- | ------------------------------------------------- |
| `if c:` or `a if c else b`, where `c` is a Python value   | Python: only the chosen branch is traced          |
| `if c:` or `a if c else b`, where `c` is a runtime value  | runtime branch: both branches are traced          |
| `for i in range_constexpr(...)`                           | Python loop, unrolled while tracing               |
| `for i in range(...)` or `for i in fx.range(...)`         | runtime loop, **even with Python int bounds**     |
| `for x in xs` over a list, tuple, `zip`, `enumerate`, ... | Python loop                                       |
| `while const_expr(c):`                                    | Python loop                                       |
| `while c:`                                                | runtime loop, **even when `c` is a Python value** |
| list, dict and set comprehensions, generator expressions  | Python                                            |

Wrap a condition you expect to be known while tracing in `const_expr(...)`, as in
`if const_expr(HAS_BIAS):` or `while const_expr(k < 3):`. The statement then is plain Python, names
assigned in it behave as in Python, and a condition that turns out to be a runtime value raises
`RuntimeError` instead of silently becoming a runtime branch. Each `elif` needs its own `const_expr`.

Conditions follow Python's truth rules: `if n:` on an integer means `if n != 0:`.

## Names across a runtime branch or loop

This is the main difference from Python. After a runtime branch, a name holds the value from the branch
that ran; in a runtime loop, each iteration sees the values the previous one left. This works for the
names that are **assigned before** the branch or loop and **reassigned inside** it:

```python
@flyc.kernel
def kernel(..., n: fx.Int32):
    acc = fx.Float32(0.0)      # assigned before the loop: carried through it
    for i in range(n):
        tmp = acc * 2.0        # first assigned inside: exists only in the loop body
        acc = tmp + 1.0
    if n > 4:
        acc = acc - 1.0
        big = fx.Int32(1)      # first assigned inside: exists only in the branch
    # acc holds the runtime result here; tmp, big and i are undefined
```

Because which branch runs, or how many iterations, is known only on the device, keep to these rules:

- **Assign before the block every name you use after it.** A name first assigned inside a runtime branch
  or loop does not exist after it, even when every branch assigns it: using it raises `NameError`. This
  includes the index of a runtime loop.
- **Keep one DSL type.** `acc = 0` followed by `acc = acc + x` with a `Float32` `x` raises `TypeError`;
  start with `acc = 0.0` or `fx.Float32(0.0)`. A Python `int` or `float` start becomes an `Int32` or
  `Float32`. A list, tuple or dict of DSL values is carried element by element, so `vals[0] = acc` works,
  as long as its length and keys stay the same.
- **Do not start with `None`.** `x = None` as a placeholder before a runtime branch or loop raises
  `TypeError`; start with a value of the right type.
- **Give temporaries their own names.** Reassigning, inside the block, a name defined before it with a
  value of another type raises `TypeError`, even when nothing reads the name afterwards.
- **Assign the starting value with a plain statement.** If the name is assigned before the block only
  inside an `if const_expr(...)` branch or a Python `for` loop, the runtime block may not see that
  assignment: its update is lost or raises `UnboundLocalError`. Pick the value with a conditional
  expression instead:

  ```python
  acc = bias if HAS_BIAS else fx.Float32(0.0)  # HAS_BIAS: fx.Constexpr[bool]
  for k in range(n):
      acc = acc + ...
  ```

An `if` without `const_expr` follows these rules even when its condition is a Python value, so a name
first assigned in it does not exist after it. Use `const_expr` for such conditions.

## Runtime `if`

- Both branches are traced, so the Python code of both runs while tracing: a Python error in the branch
  that will not run on the device still raises.
- `and`, `or` and `not` accept runtime values, but a runtime `and` or `or` does not short-circuit on
  the device: `if i < n and buf[i] > 0:` reads `buf[i]` even when `i >= n`. Guard such an access with
  a nested `if`:

  ```python
  if i < n:
      if buf[i] > 0:  # read only in bounds
          ...
  ```

- In `a if c else b` with a runtime `c`, both `a` and `b` are evaluated, and they must have the same
  DSL type: write `0.0`, not `0`, opposite a `Float32`.

## Loops

`range(...)` always gives a runtime loop. Use `range_constexpr(...)` when the body needs the index as a
Python `int`: to index a Python list or tuple, to test it with `const_expr`, or to build a different
Python object in each iteration. `range_constexpr` traces the body once per iteration, so a long one
slows tracing, which repeats in every new process even when the compiled kernel is cached.

The index of a runtime loop has the type its bounds promote to, as in arithmetic between them: `Int32`
for Python int bounds, `Int64` when a bound is `Int64`, an unsigned type when the widest bound is unsigned.

`fx.range` takes unroll directives, which must be Python constants; the builtin `range` accepts the same
keywords in a kernel:

```python
for i in fx.range(n, unroll=4):            # unroll by 4; unroll=1 disables unrolling
    ...
for k in fx.range(16, unroll_full=True):   # unroll completely; needs a constant trip count
    ...
```

`fx.range(..., unroll_full=True)` produces unrolled code like `range_constexpr`, but traces the body
once. The code is not identical, so compare register use and performance before switching a tuned
kernel.

A loop over a list, tuple, `zip(...)` or `enumerate(...)` is a Python loop whose body is still kernel
code: a `range(...)` loop inside it is a runtime loop. To loop over the elements of a `Tensor`, index it
in a `range_constexpr` or `range` loop.

Only DSL values can change from one iteration of a runtime loop to the next. To alternate Python-level
state, such as ping-pong buffers, step the runtime loop by the period and unroll one period with
`range_constexpr`:

```python
bufs = (buf0, buf1)
for kk in fx.range(0, n_steps, 2):           # n_steps is even
    for sub in range_constexpr(2):
        k = kk + sub                         # runtime step index
        cur, nxt = bufs[sub], bufs[1 - sub]  # chosen while tracing
        ...
```

`while c:` without `const_expr` is always a runtime loop: `i = 0` followed by `while i < 4: i += 1`
carries `i` as a runtime `Int32`, and `while True:` loops forever on the device. Do not use `:=` in the
condition of a runtime `while`; update the name in the body.

`from flydsl.expr import range` and `from flydsl.expr import *` replace the builtin `range` in the
importing module, so that module's host-side loops need `range_constexpr`. `import flydsl.expr as fx`
keeps the builtin.

## Comprehensions

Comprehensions run as Python while tracing:

- Iterate over `range_constexpr(...)`, a list or a tuple. `range(...)` raises `RuntimeError` on a
  runtime bound, and `fx.range(...)` always raises.
- An `if` filter cannot test a runtime value. Choose per element with a conditional expression instead.
- The builtins `any`, `all`, `max` and `min` raise on runtime values; use `fx.max` and `fx.min`. `sum`
  works.

```python
offs = [base + i * stride for i in range_constexpr(4)]  # four runtime values
offs = [v if v < limit else limit for v in offs]        # a runtime choice per element
```

## `break`, `continue`, `return` and `else`

A runtime branch or loop cannot be left from the middle:

- `break` and `continue` work only in a Python loop, and every `if` between them and that loop must use
  `const_expr`. Otherwise the decorator raises `SyntaxError` (`'break' outside loop`).
- `return` inside a runtime branch or loop raises `NotImplementedError`. Assign the result and return
  it after the block.
- A runtime `for` or `while` cannot have an `else` clause: it raises `NotImplementedError`.

To leave a runtime loop early, carry a flag and test it in a `while` condition. For an early exit from
the kernel, put the rest of the kernel in a branch:

```python
# Instead of `break`:
i = fx.Int32(0)
found = fx.Int32(0)
while i < n and found == 0:
    if keys[i] == key:
        found = fx.Int32(1)
    else:
        i += 1

# Instead of `if tid >= n: return`:
if tid < n:
    ...
```
