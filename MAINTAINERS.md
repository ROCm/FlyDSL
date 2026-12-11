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
* Phil-amd
* Lixun Zhang (zhanglx13)

## Module maintainers

### Fly dialect and C++ core

`include/`, `lib/`, `python/mlir_flydsl/`

* Maintainers: coderfeli, Phil-amd, sjfeng1999
* Reviewers: jli-melchior, xudoyuan

### Python DSL (`flydsl.expr`)

`python/flydsl/expr/`

* Maintainers: coderfeli, sjfeng1999
* Reviewers: aoli26, jli-melchior, xudoyuan

### Compiler pipeline and JIT

`python/flydsl/compiler/`

* Maintainers: coderfeli, sjfeng1999
* Reviewers: jli-melchior, Phil-amd, xudoyuan, zhiding512

### Runtime and autotuning

`python/flydsl/runtime/`, `python/flydsl/autotune.py`

* Maintainers: coderfeli, Phil-amd
* Reviewers: jhinpan

### LLVM pin and third-party

`thirdparty/`, `cmake/`

* Maintainers: jli-melchior, Phil-amd
* Reviewers: coderfeli

### GEMM kernels

`kernels/gemm/`

* Maintainers: coderfeli, solinzby1
* Reviewers: aoli26, Phil-amd, xytpai

### MoE kernels

`kernels/moe/`, `kernels/mega_moe/`, `kernels/mega_moe_tp/`

* Maintainers: yadaish, binding7012
* Reviewers: aoli26, GwilliamHu, xudoyuan, Yaowu-Xiong

### Attention kernels

`kernels/attention/`

* Maintainers: yanguahe, binding7012, fsx950223
* Reviewers: coderfeli, JohnQin-llm

### Normalization and other kernels

`kernels/norm/`, `kernels/conv/`, `kernels/common/`, `kernels/monokernel/`

* Maintainers: jhinpan, Phil-amd
* Reviewers: coderfeli

### Communication kernels

`kernels/comm/`

* Maintainers: xudoyuan
* Reviewers: Arist12, GwilliamHu

### CI, release, and infrastructure

`.github/`, `scripts/`, `setup.py`, `pyproject.toml`

* Maintainers: coderfeli, jhinpan
* Reviewers: gyohuangxin, Phil-amd

### Documentation

`docs/`, `README.md`, `CONTRIBUTING.md`

* Maintainers: coderfeli, sjfeng1999
* Reviewers: jhinpan, Phil-amd

### Tests

`tests/`

Changes to tests are reviewed by the maintainers of the module under test.

## Emeritus maintainers

None yet.
