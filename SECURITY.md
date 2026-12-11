# Security Policy

## Reporting a vulnerability

Please do **not** report security vulnerabilities through public GitHub issues, pull
requests, or discussions.

Report them to the AMD Product Security Incident Response Team (PSIRT) instead, as
described at <https://www.amd.com/en/resources/product-security.html> (email:
psirt@amd.com). Include:

* the affected FlyDSL version or commit, and the ROCm version;
* a description of the issue and its impact;
* steps or a minimal reproducer, if you have one.

AMD PSIRT handles the report under its published process and works with the FlyDSL
maintainers on a fix and with you on disclosure.

## Supported versions

Security fixes are made on `main` and included in the next release. Older releases
are not patched unless the maintainers decide otherwise for a specific issue.

## Scope

FlyDSL compiles and runs code that the user supplies: a kernel written in FlyDSL
runs with the user's permissions on the GPU and host. Running untrusted kernel
code, or loading a JIT/AOT cache directory that another user can write to, is not
a FlyDSL vulnerability by itself. Reports about the compiler, runtime, cache
handling, build scripts, or CI workflows doing something beyond what the user asked
for are in scope.
