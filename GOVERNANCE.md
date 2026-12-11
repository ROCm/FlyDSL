# FlyDSL Governance

This document describes how the FlyDSL project is run: who makes decisions, how
people take on responsibility, and how changes get from a proposal into `main`.
It follows the model PyTorch uses (a small group of core maintainers plus module
maintainers who own parts of the code), scaled down to the size of this project.

FlyDSL is developed and maintained by Advanced Micro Devices, Inc. (AMD). The
roles below describe how the day-to-day work is organized; they do not change the
[Project Status and Compatibility Notice](CONTRIBUTING.md#project-status-and-compatibility-notice):
AMD keeps final authority over the roadmap, releases, and anything this document
does not cover.

## Principles

* **Ownership by module.** Every part of the code has named maintainers who review
  and are accountable for it. Contributors know whom to ask, and maintainers know
  what they are expected to look after.
* **Decisions in the open.** Design discussion, review, and the reasons for a
  decision happen in issues, RFCs, and pull requests, not only in private chats.
  When a decision is made elsewhere, the outcome and the reason are written back
  to the issue or PR.
* **Consensus first, escalation when needed.** Most questions are settled by the
  module maintainers. Disagreements go up one level, not around it.
* **Performance and correctness are both requirements.** A change that makes a
  kernel faster but less correct, or a compiler change that silently regresses
  tuned kernels, is not accepted.
* **Credit is earned by contribution, not by employer.** External contributors can
  become reviewers and module maintainers on the same terms as AMD engineers,
  subject to AMD's policy for granting repository access.

## Roles

### Contributors

Anyone who opens an issue, comments on a design, reviews a PR, or submits code or
documentation. Contributors follow [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md).

### Reviewers

Contributors trusted to review changes in one or more modules. Reviewers are
expected to review PRs in their modules, and module maintainers rely on their
reviews, but as in PyTorch a reviewer's approval is advisory: merging still needs
an approval from a module maintainer (see [Merge rules](#merge-rules)). Reviewers
are listed in [MAINTAINERS.md](MAINTAINERS.md) but not in
[`.github/CODEOWNERS`](.github/CODEOWNERS).

### Module maintainers

Module maintainers own an area listed in [MAINTAINERS.md](MAINTAINERS.md). They:

* review and approve PRs in their area, and keep the review backlog moving;
* triage issues in their area (see [Issue triage](#issue-triage));
* decide technical questions in their area, and write down the reasons;
* keep the area's tests, CI coverage, and documentation healthy;
* mentor reviewers and nominate new reviewers and maintainers.

Each module should have at least two maintainers so that review does not depend on
one person.

### Core maintainers

Core maintainers are responsible for the project as a whole. They:

* settle disagreements that module maintainers cannot resolve;
* approve RFCs that span several modules or change the public API, the Fly
  dialect, or the compiler pipeline in a way users will notice;
* add and remove module maintainers and update [MAINTAINERS.md](MAINTAINERS.md);
* own the release process, the CI policy, and this document.

### Lead core maintainers

Up to two core maintainers act as leads. The leads break ties among the core
maintainers when they cannot reach consensus, and appoint or remove core
maintainers after consulting the others. When there are two leads, they decide
together; if they cannot agree, AMD engineering management for FlyDSL decides. The
leads are expected to use this power rarely, and to explain the
decision publicly when they do.

## Becoming a reviewer or maintainer

There is no fixed quota or time requirement. Nominations are based on a track
record that can be seen in the repository:

* **Reviewer:** several merged, non-trivial PRs in the module, and reviews on
  other people's PRs that caught real problems.
* **Module maintainer:** sustained reviewing in the module, sound judgement on
  design questions there, and a history of following through on issues and
  regressions.
* **Core maintainer:** maintainer-level work across several modules and on
  project-wide concerns (CI, releases, API stability).

Process:

1. A maintainer of the module (or a core maintainer) opens a PR that adds the
   nominee to [MAINTAINERS.md](MAINTAINERS.md), with a short summary of their work
   and links to representative PRs and reviews.
2. The existing maintainers of the module have one week to comment. The nomination
   passes when at least two of them (or all of them, if there are fewer than two)
   approve and no core maintainer objects.
3. A core maintainer merges the PR and grants the matching repository permissions.

## Stepping down and emeritus status

Maintainers can step down at any time by opening a PR that moves them to the
emeritus list in [MAINTAINERS.md](MAINTAINERS.md).

A maintainer (module or core) who has not reviewed or contributed for six months is
contacted by a core maintainer. If they do not want to stay active, or do not reply
within four weeks, they become emeritus. Moving to emeritus removes them from
[`.github/CODEOWNERS`](.github/CODEOWNERS) and from the maintainer role's repository
permissions. Emeritus maintainers keep their credit, and can return through a
normal nomination with a shortened review.

A core maintainer may remove a maintainer for violating the Code of Conduct or for
repeated actions against these rules, after discussing it with the other core
maintainers.

## Decision making

1. **Routine changes** (bug fixes, kernels, tuning, tests, docs) are decided in the
   PR by the reviewers and module maintainers of the area.
2. **Design questions within a module** are decided by that module's maintainers.
   If they disagree, they try to reach consensus in the issue or PR; if they still
   disagree after a reasonable discussion, any of them can escalate to the core
   maintainers.
3. **Cross-module or user-visible changes** go through an [RFC](#rfcs).
4. **Escalation:** the core maintainers decide by consensus; if there is none, the
   lead core maintainers decide. The outcome and the reason are recorded in the
   issue, RFC, or PR.

A maintainer with a conflict of interest (for example, reviewing a change that
mainly benefits a product they are responsible for) says so in the discussion and
leaves the final call to another maintainer when the change is contested.

## RFCs

An RFC is required before implementation for changes that:

* add, remove, or change the meaning of a public API in `flydsl.expr`,
  `flydsl.compiler`, or the runtime (see [API stability](docs/api_stability.md));
* add or change ops, types, or attributes in the Fly MLIR dialect;
* change the compiler pass pipeline, the cache or AOT formats, or the pinned
  LLVM/MLIR version in a way downstream projects will notice;
* add a new required dependency or a new supported GPU architecture;
* change this governance document or the project-wide CI policy.

Process:

1. Open a GitHub issue titled `[RFC] <title>` using the RFC template. Describe the
   problem, the proposed design, alternatives considered, the effect on existing
   users and on performance, and the rollout plan.
2. Tag the maintainers of the affected modules. Discussion stays open for at least
   five business days so people in other time zones can respond.
3. The maintainers of the affected modules (core maintainers for project-wide
   RFCs) accept, reject, or ask for changes, and record the decision in the issue
   with the `rfc-accepted` or `rfc-rejected` label.
4. Implementation PRs link the accepted RFC.

Small, uncontroversial changes do not need an RFC; when in doubt, open an issue and
ask.

## Merge rules

* Every PR needs at least one approving review from a module maintainer of each
  module it touches, other than the author. [`.github/CODEOWNERS`](.github/CODEOWNERS)
  lists the module maintainers by path and requests these reviews automatically.
  Reviews from reviewers and other contributors are welcome and expected, but do
  not replace the maintainer approval.
* All required CI checks must pass. A maintainer may merge over a failing check
  only when the failure is shown to be unrelated to the PR (for example, the same
  failure on `main`). The PR must link the evidence, and an issue must track the
  failing check.
* PRs are squash-merged into `main`, with a title that follows the
  [PR title format](CONTRIBUTING.md#pr-title-format).
* Large changes should be split into reviewable PRs. A PR that cannot be reviewed
  in one sitting should explain why it is not split.
* Maintainers do not approve their own PRs, and do not merge a PR that another
  maintainer has requested changes on until that request is resolved or withdrawn.

## Reverts

Keeping `main` healthy comes before any single change. A maintainer may revert a
merged PR without waiting for the author when it:

* breaks the build or a required CI check on `main`;
* causes a correctness bug or a significant performance regression in a tuned
  kernel or a downstream integration (aiter, vLLM, SGLang, ATOM);
* was merged against these rules.

The revert PR links the original PR and the evidence, and tags the author. The
author can reland the change once the problem is fixed, with a link to the revert.

## Issue triage

Module maintainers share triage for their area, and aim to give a new issue a
first response within five business days. Triage means:

1. Check that the issue has enough information to act on (FlyDSL and ROCm
   versions, GPU architecture, a minimal reproducer). If not, ask for it and add
   `needs-info`. Issues that stay in `needs-info` for 30 days may be closed.
2. Add a type label (`bug`, `performance`, `enhancement`, `documentation`,
   `question`) and, where it applies, an area label (`kernels`, `compiler`).
3. Set the priority: `high-priority` for crashes, wrong results, or regressions on
   supported hardware; leave it unset otherwise.
4. Label issues that are good entry points with `good first issue` or
   `help wanted`.
5. Add `triaged` once the above is done.

Security issues are not triaged in public; see [SECURITY.md](SECURITY.md).

## Deprecation and compatibility

FlyDSL makes no promise of backward compatibility (see the
[Project Status and Compatibility Notice](CONTRIBUTING.md#project-status-and-compatibility-notice)
and [API stability](docs/api_stability.md)). Within that, maintainers aim to:

* mark public APIs as deprecated, with a warning that names the replacement, for at
  least one release before removing them;
* list breaking changes and migration steps in the PR description and the release
  notes;
* coordinate changes that break known downstream users with them before merging.

## Changes to this document

Changes to this document follow the RFC process and need approval from a majority
of the core maintainers, including the lead core maintainers.
