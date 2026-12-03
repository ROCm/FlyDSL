# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

import inspect
import linecache
import re
import sys
import traceback
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import List, Optional

from .._mlir import ir
from ..expr.meta import _is_framework_file
from ..utils import env
from .jit_argument import is_type_param_annotation
from .protocol import DslType

__all__ = [
    "DSLCompileError",
    "diag_records_from_mlir_error",
    "dsl_ir_diagnostics",
    "install_excepthook",
    "llvm_rejections",
    "llvm_rejections_in_text",
    "warn_annotation_value_mismatch",
    "warn_invalid_annotations",
]


@dataclass
class SourceFrame:
    filename: str
    line: int
    col: int = 0
    end_col: Optional[int] = None


@dataclass
class DiagRecord:
    message: str
    chain: List[SourceFrame] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


_MAX_NOTE_CHARS = 200


def _short_note(text: str, max_len: int = _MAX_NOTE_CHARS) -> str:
    # A note like MLIR's "see current operation: <op>" prints the op in generic form.
    # An op with regions (like a gpu.module) continues past "({" with its body.
    head, has_region, _ = text.partition("({")
    note = " ".join(head.split()) + (" ({...})" if has_region else "")
    return note if len(note) <= max_len else note[: max_len - 1] + "…"


def location_chain(loc) -> List[SourceFrame]:
    """Flatten an MLIR ``Location`` into ``[innermost, ..., outermost]`` frames.

    Handles call-site chains (``callee`` first, then ``caller`` recursively),
    name locations (unwrap ``child_loc``), and fused locations (each child in
    order).  Frames pointing at synthetic ``<...>`` sources are skipped.
    """
    if loc is None:
        return []
    # Diagnostics carried by an MLIRError hold a plain Location; rebuild it as its typed subclass.
    loc = ir.Location.from_attr(loc.attr, loc.context)
    if isinstance(loc, ir.CallSiteLoc):
        return location_chain(loc.callee) + location_chain(loc.caller)
    if isinstance(loc, ir.NameLoc):
        return location_chain(loc.child_loc)
    if isinstance(loc, ir.FusedLoc):
        out: List[SourceFrame] = []
        for child in loc.locations:
            out.extend(location_chain(child))
        return out
    if isinstance(loc, ir.FileLineColLoc):
        if not loc.filename or loc.filename.startswith("<") or not loc.start_line:
            return []  # synthetic source we cannot point a user at
        return [SourceFrame(loc.filename, loc.start_line, loc.start_col, loc.end_col or None)]
    return []  # unknown / opaque location: nothing locatable


def diag_record_from_diagnostic(d) -> DiagRecord:
    message = str(getattr(d, "message", "") or d)
    loc = getattr(d, "location", None)
    notes = [_short_note(str(n.message)) for n in getattr(d, "notes", ())]
    return DiagRecord(message=message, chain=location_chain(loc), notes=notes)


def diag_records_from_mlir_error(err) -> List[DiagRecord]:
    records: List[DiagRecord] = []
    for d in getattr(err, "error_diagnostics", None) or []:
        records.append(diag_record_from_diagnostic(d))
    return records


class DSLCompileError(RuntimeError):
    """Raised when MLIR verification or an MLIR pass pipeline fails."""

    def __init__(self, message: str, *, diagnostics: Optional[list] = None):
        self.diagnostics = diagnostics or []
        usable = [r for r in self.diagnostics if r and r.message]
        if not usable:
            super().__init__(message)
            return

        blocks = []
        for rec in usable:
            parts = [rec.message]
            parts.extend(f"  note: {note}" for note in rec.notes)
            if rec.chain:
                parts.append("")
                parts.append("DSL Traceback (most recent operation last):")
                # chain is innermost-first; print outermost-first so the offending op is last.
                for frame in reversed(rec.chain):
                    parts.append(f'  File "{frame.filename}", line {frame.line}')
                    src = linecache.getline(frame.filename, frame.line)
                    if src:
                        stripped = src.rstrip("\n")
                        parts.append(f"    {stripped.strip()}")
                        # caret aligned under the column within the stripped line
                        indent = len(stripped) - len(stripped.lstrip())
                        caret_col = max(frame.col - indent, 0)
                        width = frame.end_col - frame.col if (frame.end_col and frame.end_col > frame.col) else 1
                        parts.append("    " + " " * caret_col + "^" * width)
            blocks.append("\n".join(parts))
        super().__init__("\n\n".join(blocks))


_dsl_excepthook_installed = False


def install_excepthook() -> None:
    """Make an uncaught :class:`DSLCompileError` print as a clean Python-native error.

    The output keeps the user's own Python call stack (where they invoked the
    ``@flyc.jit``) -- with DSL-internal frames filtered out -- followed by
    ``DSLCompileError: <message>`` whose message already carries the kernel
    call-site chain and source snippet. Installed lazily and idempotently from
    the ``@flyc.jit`` / ``@flyc.kernel`` decorators.
    """
    global _dsl_excepthook_installed
    if _dsl_excepthook_installed:
        return
    _dsl_excepthook_installed = True
    previous = sys.excepthook

    def hook(exc_type, exc, tb):
        if not isinstance(exc, DSLCompileError) or env.debug.show_stacktrace:
            # Not dsl error, or the escape hatch is on: show the full raw traceback
            # (DSL-internal frames + the chained MLIRError).
            previous(exc_type, exc, tb)
            return
        # Keep only the user's frames from the Python call stack (drop the DSL
        # library frames between the launcher call and where the error is raised).
        user_frames = [fs for fs in traceback.extract_tb(tb) if not _is_framework_file(fs.filename)]
        out = ""
        if user_frames:
            # User's Python call stack, then a rule separating it from the DSL error.
            out += "Traceback (most recent call last):\n" + "".join(traceback.format_list(user_frames))
            out += "-" * 40 + "\n"
        out += f"{exc_type.__name__}: {exc}\n"
        sys.stderr.write(out)

    sys.excepthook = hook


@contextmanager
def dsl_ir_diagnostics(ctx):
    """Collect MLIR error diagnostics emitted during a ``with`` block.

    Yields a list of :class:`DiagRecord`.
    Only ``ERROR`` severity messages are captured.
    """
    records: list = []

    def _handler(d):
        if d.severity == ir.DiagnosticSeverity.ERROR:
            records.append(diag_record_from_diagnostic(d))
            return True
        return False

    handler = ctx.attach_diagnostic_handler(_handler)
    try:
        yield records
    finally:
        if handler.attached:
            handler.detach()


# Marks the diagnostic by which LLVM reports what it rejected: an op written on values (the fly-machine-op
# patch), and an instruction or the whole of a region written on registers (the fly-mir-raw patch).
RAW_REJECTION_MARK = "fly.mir.raw: "
_LLVM_REJECTION_MARKS = ("fly.mir: ", RAW_REJECTION_MARK)
_REJECTION_SEVERITIES = (ir.DiagnosticSeverity.WARNING, ir.DiagnosticSeverity.ERROR)
# The severity of a diagnostic as an LLVM tool prints it in front of the message.
_EXTERNAL_SEVERITY = re.compile(r": (?:warning|error): ")


def _is_llvm_rejection(message: str) -> bool:
    return any(mark in message for mark in _LLVM_REJECTION_MARKS)


@contextmanager
def llvm_rejections(ctx):
    """Collect what LLVM rejected during code generation in a ``with`` block.

    LLVM replaces an op it rejects, finishes code generation and reports the op
    as a warning, so the pass succeeds. What it rejects of a region written on
    registers it reports as an error, and the pass may succeed as well. Yields
    a list of :class:`DiagRecord` for the caller to raise.
    """
    records: list = []

    def _handler(d):
        if d.severity in _REJECTION_SEVERITIES and _is_llvm_rejection(str(d.message)):
            records.append(diag_record_from_diagnostic(d))
            return True
        return False

    handler = ctx.attach_diagnostic_handler(_handler)
    try:
        yield records
    finally:
        if handler.attached:
            handler.detach()


def llvm_rejections_in_text(stderr: str) -> List[DiagRecord]:
    """What LLVM rejected in a run of an external tool, from what the tool wrote to stderr.

    The diagnostics :func:`llvm_rejections` collects in process, each once. A
    tool prints them as ``<its input file>:<line>:<col>: warning: <message>``
    or ``...: error: <message>`` and may exit with success after either, so
    they have LLVM's text and no place in the kernel source.
    """
    found = ((line, _EXTERNAL_SEVERITY.search(line)) for line in stderr.splitlines())
    messages = (line[severity.end() :] for line, severity in found if severity)
    return [DiagRecord(message) for message in dict.fromkeys(messages) if _is_llvm_rejection(message)]


def warn_annotation_value_mismatch(param_name, annotation, actual_type, *, context):
    """Warn (do not fail) when a runtime parameter's value type contradicts its DSL annotation.

    The annotation is not enforced during tracing; the actual value type is what gets used.
    This surfaces the silent mismatch instead of letting a wrong annotation pass unnoticed.
    """
    warnings.warn(
        f"{context} parameter '{param_name}' is annotated as "
        f"'{getattr(annotation, '__name__', repr(annotation))}', but the argument resolves to "
        f"'{getattr(actual_type, '__name__', repr(actual_type))}'. "
        f"The annotation is not enforced; the actual value type is used.",
        stacklevel=3,
    )


def warn_invalid_annotations(sig, *, context):
    """Definition-time check: warn about runtime parameters whose annotation is not a DSL
    value type, or a Type[T] annotation.

    This depends only on the signature, not on any call's argument values, so it belongs at
    signature-resolution time and runs once per function. It is deliberately separate from
    the per-call value/annotation consistency check (``warn_annotation_value_mismatch``):
    whether an annotation *is* a DslValue is a property of the definition; whether an actual
    value *matches* it is a property of the call.
    """
    for name, param in sig.parameters.items():
        ann = param.annotation
        if ann is inspect.Parameter.empty:
            continue
        if isinstance(ann, DslType) or is_type_param_annotation(ann):
            continue
        if isinstance(ann, type) and issubclass(ann, SimpleNamespace):
            continue
        warnings.warn(
            f"{context} parameter '{name}' is annotated as '{getattr(ann, '__name__', repr(ann))}', which is not "
            f"a DSL value type.",
            stacklevel=3,
        )
