"""Offline EAL-Bench x TriGate-Persistent adapter package.

Provides a modal-free local encoder (BGE-M3 FP16 + DeBERTa-v3-NLI FP32),
Gate 3 NLI audit, 6-arm writer adapter producing frozen EAL-Bench v4/v3
artifacts, and an OpenAI-compatible evaluation CLI runner.
"""
from __future__ import annotations

from pathlib import Path
import os
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
EAL_BENCH_DIR = REPO_ROOT / "external" / "eal-bench"

ARMS: tuple[str, ...] = (
    "no_memory",
    "rag_bge",
    "trigate_full",
    "no_IG_provenance",
    "no_FG_supersession",
    "trigate_hchat_on",
)

DEFAULT_DOMAINS: tuple[str, ...] = (
    "procurement",
    "cybersecurity",
    "finance",
)

_CRLF_SHIM_INSTALLED = False


def _install_windows_crlf_corpus_shim() -> None:
    """Accept LF-identical procurement JSONL checked out with CRLF on Windows.

    Leaves ``external/eal-bench`` completely untouched on disk while preserving
    strict validation: any genuine byte difference beyond CRLF -> LF still raises
    the original ``ValueError``.
    """
    global _CRLF_SHIM_INSTALLED
    if _CRLF_SHIM_INSTALLED or os.name != "nt":
        return

    import domains.procurement.compile_corpus as cc

    orig_check_compiled = cc.check_compiled

    def _check_compiled_crlf_safe(
        version: str = "calibration_v1",
        *,
        source_dir: Path | None = None,
        output_path: Path | None = None,
    ) -> None:
        try:
            orig_check_compiled(version, source_dir=source_dir, output_path=output_path)
        except ValueError:
            target = output_path or cc.DATA_DIR / f"{version}.jsonl"
            if target.is_file():
                expected = cc.compile_version(version, source_dir=source_dir)
                actual = target.read_bytes()
                if actual.replace(b"\r\n", b"\n") == expected:
                    return
            raise

    cc.check_compiled = _check_compiled_crlf_safe
    _CRLF_SHIM_INSTALLED = True


def ensure_eal_bench_on_path() -> None:
    """Idempotently expose external/eal-bench on sys.path without modifying it."""
    for candidate in (EAL_BENCH_DIR / "src", EAL_BENCH_DIR):
        if candidate.is_dir():
            path_str = str(candidate)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
    _install_windows_crlf_corpus_shim()


__all__ = [
    "ARMS",
    "DEFAULT_DOMAINS",
    "EAL_BENCH_DIR",
    "REPO_ROOT",
    "ensure_eal_bench_on_path",
]
