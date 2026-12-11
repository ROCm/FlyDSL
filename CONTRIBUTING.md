# Contributing to FlyDSL

Thank you for your interest in contributing to FlyDSL! FlyDSL is a Python DSL and MLIR compiler stack for authoring high-performance GPU kernels with explicit layouts and tiling, optimized for AMD GPUs with ROCm. We welcome contributions of all kinds.

## Ways to Contribute

There are several ways you can contribute to FlyDSL:

* **Report Issues**: Identify and report bugs, performance issues, or unexpected behavior
* **Add Kernels**: Implement new GPU kernels using the `@flyc.kernel` / `@flyc.jit` API
* **Add DSL Features**: Extend the Python DSL or Fly MLIR dialect with new operations
* **Optimize Performance**: Improve existing kernel performance or compiler pipeline
* **Documentation**: Improve docs, add tutorials, or write examples
* **Code Review**: Review pull requests and provide constructive feedback
* **Community Support**: Answer questions and help other users

---

## Getting Started

### Job Board

Not sure where to start? Check out these tasks:

* **Good First Issues**: Simple bugs or small enhancements labeled `good first issue`
* **Help Wanted**: Features or optimizations labeled `help wanted`
* **New Kernel Requests**: Missing kernels needed for new workloads

### Prerequisites

Before contributing, ensure you have:

* **ROCm**: Version 6.x or 7.x installed and configured
* **Build Tools**: `cmake` (≥3.20), C++17 compiler, optionally `ninja`
* **Python**: 3.10+
* **Git**: For version control

---

## Issue Discussion

Please use the [GitHub Issues](https://github.com/ROCm/FlyDSL/issues) tab to notify us of issues.

* Use your best judgement for issue creation. If your issue is already listed, upvote the issue and
  comment or post to provide additional details, such as how you reproduced this issue.
* If you're not sure if your issue is the same, err on the side of caution and file your issue.
  You can add a comment to include the issue number (and link) for the similar issue. If we evaluate
  your issue as being the same as the existing issue, we'll close the duplicate.
* If your issue doesn't exist, use the issue template to file a new issue.
  * When filing an issue, be sure to provide as much information as possible, including script output so
    we can collect information about your configuration (Python version, ROCm version, GPU architecture, etc.).
    This helps reduce the time required to reproduce your issue.
  * Check your issue regularly, as we may require additional information to successfully reproduce the
    issue.
* You may also open an issue to ask questions to the maintainers about whether a proposed change
  meets the acceptance criteria, or to discuss an idea pertaining to the library.

---

## Development Setup

### Build from Source

```bash
# Step 1: Clone the repository
git clone https://github.com/ROCm/FlyDSL.git
cd FlyDSL
git remote add upstream https://github.com/ROCm/FlyDSL.git

# Step 2: Build LLVM/MLIR (one-time, ~30min with -j64)
bash scripts/build_llvm.sh -j64

# Step 3: Build FlyDSL
bash scripts/build.sh -j64

# Step 4: Install in development mode
pip install -e .

# Step 5: Verify
bash scripts/run_tests.sh
```

For more details, see the [README](README.md).

---

## Acceptance Criteria

Contributions should align with FlyDSL's goal of providing a Python DSL and MLIR compiler stack for authoring high-performance GPU kernels with explicit layouts and tiling.

### Add a New Kernel

* Add the kernel implementation under `kernels/` following the existing module conventions.
* Ensure the kernel uses the `@flyc.kernel` / `@flyc.jit` API from `flydsl.compiler` and `flydsl.expr`.
* Add corresponding tests under `tests/` with pytest.

### Add a New DSL Feature or Dialect Op

* For Python DSL extensions, add the implementation under `python/flydsl/expr/` or `python/flydsl/compiler/`.
* For Fly dialect (C++/MLIR) changes, update headers in `include/flydsl/` and implementation in `lib/`.
* Add MLIR lit tests and/or Python-level pytest tests covering the new functionality.

### Add an LLVM Extension

FlyDSL's codegen quality is bounded by what LLVM does with the IR it emits, so
some end-to-end performance work lands in LLVM rather than in the DSL. This is
where those changes live: FlyDSL builds a stock upstream LLVM at the commit
pinned in `thirdparty/llvm-build-info.json` and applies a small series of local
extensions on top. The LLVM source tree is never forked or vendored.

**What belongs here.** Only two kinds of change:

1. A change already submitted upstream, carried locally while it is in review.
2. A change genuinely specific to FlyDSL that upstream would not accept.

Anything else belongs upstream first. A local extension is a maintenance cost paid
on every pin bump, by whoever bumps it — usually not its author — so the series
is kept small on purpose. Record which of the two cases an extension is, and
its upstream link, in its `upstream_status`; that is what tells the next person
whether it can be dropped.

Patches live in `thirdparty/llvm-extensions/`. The series is declared in
`thirdparty/llvm-build-info.json`, next to the pin it applies to, and **applied
in the order listed there** — a file that is not listed is not applied, and the
build fails rather than ignoring it:

```json
"upstream": {
  "llvm_hash": "<pin>",
  "required_patches": [
    {"file": "rocdl-lld-argv0.patch", "description": "...", "upstream_status": "..."}
  ],
  "extensions": [
    {"file": "my-fix.patch", "description": "...", "upstream_status": "submitted: <link>"}
  ]
}
```

Every entry needs a `description` and an `upstream_status`. Keep `llvm_hash`
first in the entry: the CI base-pin step reads it with `sed` on a runner with no
Python.

**Every extension must be switchable at run time.** An extension changes a
compiler FlyDSL does not own, and when one turns out to regress a kernel,
finding that out costs a full LLVM rebuild unless the behavior can be turned off
in place. So introduce an `llvm::cl::opt` (default off) or a `getenv` guard, and
branch on it — do not change behavior unconditionally:

```cpp
static cl::opt<bool> EnableFlyThing(
    "fly-thing", cl::Hidden, cl::init(false),
    cl::desc("FlyDSL: enable the thing"));

if (EnableFlyThing) { /* new behavior */ }
```

`scripts/check_llvm_extensions.py` enforces this and runs in CI through
`scripts/check_repo.py`. It checks that the diff adds a switch and branches on
it; it cannot tell a real switch from one wired to a constant, so that part is
on review. Only `required_patches` are exempt (see below) — a new extension
needs a switch, not a place in that array.

To add one:

```bash
# 1. Prepare llvm-project: reset to the pin, replay the existing patches
bash scripts/llvm_extension.sh my-fix-slug

# 2. Edit or add files under ../llvm-project/

# 3. Capture the edits as thirdparty/llvm-extensions/my-fix-slug.patch
bash scripts/llvm_extension.sh --finish

# 4. Add it to upstream.extensions in thirdparty/llvm-build-info.json
```

Do not generate it with a bare `git diff`. Because the preceding extensions
are left as uncommitted work-tree edits, a plain `git diff` produces a
*cumulative* diff that re-applies their hunks; replaying such a series fails
with `patch does not apply`, which looks like staleness but is not.
`scripts/llvm_extension.sh` makes a throwaway commit first so the diff is
incremental, and `--finish` captures new files as well as edits.

Order matters: each extension is a diff against the tree with its predecessors
applied. Append to the array rather than inserting, unless the new one genuinely
has to precede an existing one.

**Required patches are not extensions.** They make LLVM work at all for FlyDSL
rather than making it faster, so every build carries them and the run-time
switch rule does not apply. Keep `required_patches` closed: a new patch belongs
in `extensions` unless the build is broken without it.

**Building without the extensions.** To answer "is this regression ours?",
build the same pin with the required patches only, so the extensions are the
only variable:

```bash
FLYDSL_LLVM_NO_EXT=1 bash scripts/build_llvm.sh -j64

# Build any commit, optionally from another remote, without editing the pin.
FLYDSL_LLVM_REF=<sha> \
FLYDSL_LLVM_REMOTE=https://github.com/ROCm/llvm-project.git \
  bash scripts/build_llvm.sh -j64
```

`FLYDSL_LLVM_NO_EXT` drops the extensions but keeps the required patches — a
build without those cannot find lld, which would make the control arm broken
rather than clean. It is all-or-nothing by design; there is no per-extension
skip. A stale extension is meant to be rebased rather than routed around, and
two possible answers to "which extensions were in this build?" are easier to
reason about than many. The knob feeds the CI cache key, so a control build
never restores an install that has the extensions applied, and it does not
suppress the checks on the tree itself: an unlisted `.patch` file still fails
the build.

**When a pin bump breaks a patch**, CI names the one that failed. Either rebase
it with `bash scripts/llvm_extension.sh --rebase <name>` (required patches
included), or, if the change landed upstream, delete the file and drop its
entry.

> **Note**: `scripts/build_llvm.sh` resets the tracked files in `../llvm-project`
> on every run (`git checkout --force`) so the extensions always replay from a
> pristine tree. Uncommitted edits you made there by hand are discarded without
> a prompt, but it refuses to run while `llvm_extension.sh` has a patch in
> progress. Build outputs (`build-flydsl/`, `mlir_install/`) are left untouched.

---

## Testing

### Running Tests

For new features or bug fixes, it's mandatory to run the associated tests:

```bash
# Run the full test suite
bash scripts/run_tests.sh

# Run performance benchmarks
bash scripts/run_benchmark.sh

# Run specific test files directly
pytest tests/ -k "test_name" -v
```

Tiered pytest markers, env vars, and examples: **[`tests/README.md`](tests/README.md)**.

### Adding Tests

When adding new features or fixing bugs, include tests that cover the changes:

* Use pytest as the test framework
* Place kernel tests under `tests/kernels/`
* Place unit tests under `tests/unit/`
* Include both correctness and (where applicable) performance checks

### Testing on Different Hardware

If you don't have access to specific AMD GPU models, mention this in your PR. Our CI system will run tests on the supported hardware.

---

## Code Quality

### Commit Hooks

Install the style tools and enable the commit hook:

```bash
python3 -m pip install --upgrade "pip>=25.1"
python3 -m pip install --group style
pre-commit install
```

Before each commit, pre-commit formats and checks staged Python and C/C++ files.
It installs the pinned hook tools in isolated environments, so no system
`clang-format` installation is required. Third-party and build directories are
excluded, matching the CI style checks.

If a hook changes files, review the changes, stage them again, and retry the
commit. Ruff errors that cannot be fixed automatically must be corrected manually.

To run all hooks on selected files or across the repository:

```bash
pre-commit run --files path/to/file.py path/to/file.cpp
pre-commit run --all-files
```

### Python

FlyDSL uses [Black](https://black.readthedocs.io/) for formatting and
[Ruff](https://docs.astral.sh/ruff/) for linting and import sorting. Their
versions and configuration are defined in `pyproject.toml`:

* **Line length**: 120 characters
* **Target version**: Python 3.10+
* **Linting rules**: pycodestyle (E/W), pyflakes (F), isort (I)
* **Import sorting**: `flydsl` is treated as first-party

The hooks run Black 26.5.1, Ruff 0.16.6 with automatic fixes, and a final Black
pass to normalize Ruff's edits. These versions match the `style` dependency group
installed by GitHub Actions; keep `.pre-commit-config.yaml` in sync when updating it.

To format and check all branch-local Python changes manually, run:

```bash
bash scripts/check_python_style.sh --fix --include-local
```

### C++ (Fly Dialect)

* Tabs should be expanded to spaces. Use 2 spaces indentation (consistent with MLIR/LLVM style).
* Follow MLIR coding conventions for dialect implementation code.
* Use the repository's `.clang-format`: LLVM style with a 100-character line limit.
* The commit hook pins clang-format 18.1.8, matching the major version of
  `clang-format-18` installed by GitHub Actions. Keep the hook and CI versions aligned.
* The hook and CI cover `.c`, `.cc`, `.cpp`, `.cxx`, `.h`, `.hh`, `.hpp`, `.hxx`,
  `.cu`, and `.cuh` files. TableGen (`.td`) files are outside this check.

To format all tracked C/C++ files with the pinned tool:

```bash
pre-commit run clang-format --all-files
```

CI runs `clang-format-18 --dry-run --Werror` on changed files, reporting format
violations without modifying them.

### Docstrings

These conventions cover the public names of `flydsl.expr` and its backend
namespaces: the names in a module's `__all__`, the public members of exported
classes, and their constructors.

Every part is optional: a name without a docstring is still listed, with an
empty summary, and only a marker keeps it out. The template below, based on
`python/flydsl/expr/gpu.py` with the function bodies left out, shows every part;
its comments state the rules.

```python
# Module: the first paragraph summarizes the module in one sentence.
"""Thread and block indices, workgroup synchronization, cross-lane shuffles and the shared memory allocator.

Usage::

    tid = fx.thread_idx.x
"""

from __future__ import annotations  # annotations stay unevaluated; annotation-only imports go under TYPE_CHECKING


# signature: annotate every parameter and the return type, returning the concrete class (`-> Int32`, `-> None`).
#            A DSL type such as `Int32` also takes the covariant Python values;
#            `int` alone means a compile-time Python int. The `numeric` and `primitive` module docstrings
#            give the rules.
# summary:   the first paragraph: one sentence of about 120 characters or fewer, ending with a period.
#            Say what it does and returns in terms of the parameter names; the signature and the summary
#            alone should be enough to write a correct call. In a property, constant or class attribute,
#            the first line has no `name: text` colon outside code: Sphinx (napoleon) reads it as
#            `type: description`. Use a semicolon or a comma instead.
# body:      details for readers.
# sections:  Google style; list only the parameters that need a word, and keep types in the annotations.
# markers:   last, after a blank line (see the table below).
def shuffle(
    value: NumericT,
    offset: Int32,
    width: Int32,
    mode: Literal["xor", "up", "down", "idx"] = "xor",
) -> NumericT:
    """Give lane ``k`` the ``value`` of lane ``k ^ offset``, ``k - offset``, ``k + offset`` or ``offset`` by ``mode``.

    ``width`` must be uniform across the subgroup.

    Args:
        offset: The xor mask, lane distance or source lane, by ``mode``.
        width: The number of participating lanes.

    Returns:
        The ``value`` held by the source lane.

    Example:
        Add the value of the neighboring lane::

            pair_sum = x + fx.gpu.shuffle(x, 1, fx.gpu.num_warp_threads())
    """


# Constant or class attribute: the string on the next line documents it.
thread_idx: Tuple3D = Tuple3D(gpu.thread_id)
"""Index of the calling thread within its workgroup; ``thread_idx.x``, ``.y``, ``.z`` are ``Int32``."""


# Class: the class docstring says what the object is; `__init__` says what the constructor takes.
class SharedAllocator(Arena):
    """Allocator that places storage in the workgroup's shared memory; create at most one per kernel."""

    def __init__(self, base_alignment: int = Arena.DEFAULT_BASE_ALIGNMENT, *, static: bool = True) -> None:
        """Create the allocator; ``static=False`` places all allocations at offsets in one dynamic shared memory block.

        With the default ``static=True``, each allocation is a separate static shared memory object.
        """

    # A property is documented on its getter.
    @property
    def base_ptr(self) -> Pointer:
        """The dynamic shared memory base that allocations offset from; raises ``RuntimeError`` when static."""


# Markers (table below). A name hidden by a marker needs no summary.
# `:prefer:` takes a short free-text reason: what to use instead, and why.
def thread_id(*args, **kwargs):
    """:prefer: ``fx.thread_idx``; this returns a raw ``index``; ``thread_idx.x`` gives an ``Int32``"""
```

| Marker           | Use it for                                                                                                                                                                                                                    | Sphinx                      | Agent digest |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- | ------------ |
| `:prefer:`       | A form that another public API covers: a deprecated or misleading name, an alias of the common name, a fixed-parameter variant of a parameterized function, a free function that duplicates a member, a raw `ir.Value` result | Shown with a "Prefer" field | Hidden       |
| `:meta private:` | Internal plumbing, or a low-level interface with no replacement, that cannot take a leading underscore without breaking imports                                                                                               | Hidden                      | Hidden       |

- Write the `:prefer:` reason for human readers: Sphinx shows it as "Prefer: …",
  so it names the replacement and says why that one is better.
- For a deprecated API, add Sphinx's `.. deprecated::` directive to the body and
  `:prefer:` naming the replacement; `docs/api_stability.md` section 3 sets the
  deprecation window.
- A name that nothing outside its module imports takes a leading underscore
  instead of a marker.

### General Style Guidelines

* Prefer clear, descriptive naming for functions and variables.
* Keep kernel implementations self-contained and well-documented with docstrings.
* Use type hints for Python function signatures.
* `TODO` refers to a note that should be addressed in long-term.
* `FIXME` refers to a short-term bug that needs to be addressed.
* **Minimize external dependencies** — avoid adding new third-party libraries unless absolutely necessary. Prefer using existing dependencies (PyTorch, ROCm/HIP, MLIR). If a new dependency is essential, provide justification in the PR.

---

## Performance Testing

### Benchmarking

Always benchmark your changes for kernel-related PRs:

```bash
# Run the benchmark suite
bash scripts/run_benchmark.sh
```

### Performance Requirements

For kernel PRs, include in the PR description:

* **Hardware**: GPU model (e.g., MI300X)
* **Baseline**: Performance before changes
* **Optimized**: Performance after changes
* **Improvement**: Percentage gain

Example:

```markdown
## Performance Results (MI300X)

| Config | Baseline | Optimized | Improvement |
|--------|----------|-----------|-------------|
| BF16, M=1024, N=4096 | 180 μs | 150 μs | 16.7% |
| BF16, M=2048, N=8192 | 720 μs | 600 μs | 16.7% |
```

---

## Pull Request Guidelines

By creating a pull request, you agree to the statements made in the [License](#license) section. Your pull request should target the **main** branch.

### PR Title Format

Use one of these prefixes:

* `[Bugfix]` — Bug fixes
* `[Feature]` — New features or operators
* `[Kernel]` — Kernel additions or optimizations
* `[DSL]` — Python DSL changes
* `[Dialect]` — Fly MLIR dialect changes
* `[Perf]` — Performance optimizations
* `[Doc]` — Documentation improvements
* `[Test]` — Test additions or fixes
* `[CI]` — CI/CD improvements
* `[Misc]` — Miscellaneous changes

Examples:

* `[Kernel][Perf] Optimize RMSNorm kernel using vectorized loads`
* `[Feature] Add PagedAttention decode kernel`
* `[Bugfix] Fix numerical instability in FP16 softmax`
* `[DSL] Add support for async copy expressions`

### PR Description Template

```markdown
## Summary
Brief description of changes.

## Motivation
Why is this change needed?

## Changes
- Detailed list of changes
- Impact on existing code

## Performance (if applicable)
| Configuration | Before | After | Improvement |
|---------------|--------|-------|-------------|
| ...           | ...    | ...   | ...         |

## Testing
- [ ] Unit tests added/updated
- [ ] Performance benchmarks run
- [ ] Tested on MI300X

## Dependencies
- [ ] No new third-party dependencies added
- [ ] If new dependencies added, justification provided

## Breaking Changes
List any breaking changes and migration guide.
```

### Commit Message Guidelines

Follow existing best practice for writing a good Git commit message:

* http://chris.beams.io/posts/git-commit/
* https://robots.thoughtbot.com/5-useful-tips-for-a-better-commit-message

In particular:

* Use imperative voice, e.g. "Fix this bug", "Refactor the XYZ routine", "Add support for FP8 GEMM".
  Not: "Fixing the bug", "Fixed the bug", "Bug fix", etc.
* Subject should summarize the commit. Do not end subject with a period. Use a blank line
  after the subject.

### Code Review Process

1. **Reviewers**: `.github/CODEOWNERS` requests reviews from the maintainers of the modules your PR touches (see [MAINTAINERS.md](MAINTAINERS.md))
2. **Initial Review**: A maintainer will review within 3–5 business days
3. **Feedback**: Address comments and push updates
4. **Approval**: Each touched module needs an approval; dialect, compiler pipeline, public API, `thirdparty/`, and workflow changes need a module maintainer's approval
5. **Merge**: Once the required CI checks pass, a maintainer will squash-merge

The full merge, revert, and RFC rules are in [GOVERNANCE.md](GOVERNANCE.md). If your PR is urgent or hasn't been reviewed, ping maintainers on the issue or PR.

### CI Pipeline

PRs must pass through the CI checks (see `.github/workflows/flydsl.yaml`) and code review before they can be merged. The CI pipeline will:

1. Build LLVM/MLIR (or restore from cache)
2. Build FlyDSL
3. Run the full test suite
4. Run performance benchmarks

Checks may take some time to complete. You can view their progress in the table near the bottom of the pull request page. You may also be able to use the links in the table to view logs associated with a check if it fails.

To update the code in your PR (e.g. in response to a code review discussion), you can simply push another commit to the branch used in your pull request.

---

## Project Status and Compatibility Notice

FlyDSL is developed and maintained by Advanced Micro Devices, Inc. (AMD). AMD retains sole discretion over the project's roadmap, design, and release cadence. APIs, functionality, and behavior may change, be deprecated, or be removed at any time, with or without notice, and AMD makes no commitment to maintain backward compatibility or provide future updates. Neither use of nor contribution to FlyDSL confers any right to direct the project or any expectation of stability. FlyDSL is provided "AS IS", without warranties of any kind, and is distributed under the Apache License 2.0 (see below).

## License

FlyDSL is an open source project licensed under the [Apache License 2.0](LICENSE). Because of this, we include the following license header at the top of every new source file. If you create new source files in the repository, please include this text in them as well (replacing "20xx" with the digits for the current year):

**Python / Shell files:**

```python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 20xx FlyDSL Project Contributors
```

**C++ / TableGen / MLIR files:**

```cpp
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 20xx FlyDSL Project Contributors
```

### Developer Certificate of Origin (DCO)

By contributing to FlyDSL, you certify that your contribution was created in whole or in part by you and that you have the right to submit it under the Apache License 2.0, as specified in this project's [LICENSE](LICENSE).

You can sign off your commits using:

```bash
git commit -s -m "Your commit message"
```

This adds a `Signed-off-by` line to your commit message.

---

## FAQ

**Q: I don't have access to AMD GPU hardware. Can I still contribute?**

A: Yes! You can contribute documentation, Python DSL improvements, and compiler passes. For kernel changes, submit your PR and mention the hardware limitation — our CI will test on supported GPUs.

**Q: Can I add a new third-party library dependency?**

A: We strongly prefer to avoid new dependencies. If necessary, provide justification in your PR explaining why existing dependencies (PyTorch, HIP, MLIR) don't suffice.

**Q: How do I run only the tests related to my change?**

A: Use pytest's `-k` flag:

```bash
pytest tests/ -k "test_rmsnorm" -v
```

**Q: My PR conflicts with the main branch. How do I resolve?**

A:

```bash
git fetch upstream
git rebase upstream/main
# Resolve conflicts, then force-push
git push --force-with-lease
```

---

## Community

* **Issues**: [GitHub Issues](https://github.com/ROCm/FlyDSL/issues)
* **Governance**: roles, decision making, RFCs, and merge rules are in [GOVERNANCE.md](GOVERNANCE.md); the maintainers of each module are in [MAINTAINERS.md](MAINTAINERS.md)
* **Security**: report vulnerabilities privately as described in [SECURITY.md](SECURITY.md)

We follow the [Code of Conduct](CODE_OF_CONDUCT.md) (Contributor Covenant 2.1). Please be respectful and constructive in all interactions.

---

## Thank You

Thank you for contributing to FlyDSL! Whether you're optimizing a single kernel, adding a new DSL feature, or improving documentation, we appreciate your effort and dedication to the project.
