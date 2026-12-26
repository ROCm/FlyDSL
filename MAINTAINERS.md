# FlyDSL Maintainers

This file lists the people responsible for FlyDSL and for each of its modules. The
roles and how to join them are described in [GOVERNANCE.md](GOVERNANCE.md).
[`.github/CODEOWNERS`](.github/CODEOWNERS) maps the same modules to file paths so
that GitHub requests the right reviewers; keep the two files in sync.

Names are listed by GitHub handle, in alphabetical order within each group.

## Lead core maintainers

* Felix Li (coderfeli)
* Lixun Zhang (zhanglx13)

## Core maintainers

* Felix Li (coderfeli)
* Feng Shijie (sjfeng1999)
* Lixun Zhang (zhanglx13)

Core maintainers are also maintainers of every module below, and are code owners of
every path. The module lists name them only where they work on the module day to day.

## Module maintainers

### Fly dialect and C++ core

`include/`, `lib/`, `python/mlir_flydsl/`, `tools/`, `CMakeLists.txt`

* Maintainers: jli-melchior, Phil-amd, sjfeng1999, xudoyuan
* Reviewers: coderfeli

### Python DSL (`flydsl.expr`)

`python/flydsl/expr/`

* Maintainers: coderfeli, jli-melchior, Phil-amd, sjfeng1999
* Reviewers: aoli26, xudoyuan

### Compiler pipeline and JIT

`python/flydsl/compiler/`

* Maintainers: jli-melchior, Phil-amd, sjfeng1999
* Reviewers: coderfeli, xudoyuan, zhiding512

### Runtime and autotuning

`python/flydsl/runtime/`, `python/flydsl/autotune.py`

* Maintainers: jli-melchior, Phil-amd, sjfeng1999 (`autotune.py` also jhinpan)
* Reviewers: coderfeli, jhinpan

### LLVM pin and third-party

`thirdparty/`, `cmake/`

* Maintainers: jli-melchior, Phil-amd
* Reviewers: coderfeli

### GEMM kernels

`kernels/gemm/`

* Maintainers: coderfeli, jli-melchior, Phil-amd, solinzby1
* Reviewers: aoli26, xytpai

### MoE kernels

`kernels/moe/`, `kernels/mega_moe/`, `kernels/mega_moe_tp/`

* Maintainers: binding7012, yadaish
* Reviewers: aoli26, GwilliamHu, xudoyuan, Yaowu-Xiong

### Attention kernels

`kernels/attention/`

* Maintainers: binding7012, fsx950223, yanguahe
* Reviewers: coderfeli, JohnQin-llm

### Normalization and other kernels

`kernels/norm/`, `kernels/conv/`, `kernels/common/`, `kernels/monokernel/`

* Maintainers: jhinpan, Phil-amd
* Reviewers: coderfeli

### Communication kernels

`kernels/comm/`

* Maintainers: GwilliamHu, yanboshao
* Reviewers: Arist12, xudoyuan

### CI, release, and infrastructure

`.github/`, `scripts/`, `setup.py`, `pyproject.toml`

* Maintainers: coderfeli, jhinpan, jli-melchior, Phil-amd
* Reviewers: gyohuangxin

### Documentation

`docs/`, `README.md`, `CONTRIBUTING.md`

* Maintainers: coderfeli, Phil-amd, sjfeng1999
* Reviewers: jhinpan

### Tests

`tests/`

Changes to tests are reviewed by the maintainers of the module under test.
[`.github/CODEOWNERS`](.github/CODEOWNERS) maps kernel tests in `tests/kernels/` to
the kernel module by file name; other tests go to the Fly dialect and Python DSL
maintainers (coderfeli, jli-melchior, Phil-amd, sjfeng1999, xudoyuan).

### Everything else

Paths not listed above, and `GOVERNANCE.md`, `MAINTAINERS.md`, and
`.github/CODEOWNERS`, are owned by the core maintainers.

## Emeritus maintainers

None yet.
