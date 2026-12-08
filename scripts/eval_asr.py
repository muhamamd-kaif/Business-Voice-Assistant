"""Offline evaluation script for Phase 6 ASR (computes WER and CER over a folder of recordings)."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from contextlib import closing
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bva.asr import GroqWhisperTranscriber, build_shop_glossary
from bva.db import connect, init_db


def _levenshtein(ref: Sequence[str], hyp: Sequence[str]) -> int:
    if len(ref) < len(hyp):
        return _levenshtein(hyp, ref)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        curr = [i]
        for j, h_tok in enumerate(hyp, start=1):
            cost = 0 if r_tok == h_tok else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_wer(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return (word_edits, reference_word_count)."""
    ref_words = reference.strip().casefold().split()
    hyp_words = hypothesis.strip().casefold().split()
    return _levenshtein(ref_words, hyp_words), len(ref_words)


def compute_cer(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return (char_edits, reference_char_count)."""
    ref_chars = list(" ".join(reference.strip().casefold().split()))
    hyp_chars = list(" ".join(hypothesis.strip().casefold().split()))
    return _levenshtein(ref_chars, hyp_chars), len(ref_chars)


def evaluate_folder(
    audio_dir: Path,
    csv_path: Path,
    *,
    db_path: Path | None = None,
    model: str | None = None,
    language: str | None = None,
) -> None:
    """Transcribe recordings listed in csv_path and print WER and CER."""
    glossary: str | None = None
    if db_path is not None and db_path.is_file():
        with closing(connect(db_path)) as conn:
            init_db(conn)
            glossary = build_shop_glossary(conn) or None

    transcriber = GroqWhisperTranscriber(model=model, language=language)

    total_w_edits = 0
    total_w_len = 0
    total_c_edits = 0
    total_c_len = 0
    count = 0

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rel_file = (row.get("filename") or row.get("file") or "").strip()
            ref = (row.get("transcript") or row.get("reference") or "").strip()
            if not rel_file:
                continue
            audio_path = audio_dir / rel_file
            audio_bytes = audio_path.read_bytes()
            hyp = transcriber.transcribe(
                audio_bytes, filename=audio_path.name, prompt=glossary
            )

            w_edits, w_len = compute_wer(ref, hyp)
            c_edits, c_len = compute_cer(ref, hyp)
            total_w_edits += w_edits
            total_w_len += w_len
            total_c_edits += c_edits
            total_c_len += c_len
            count += 1

    wer = (total_w_edits / total_w_len) if total_w_len else 0.0
    cer = (total_c_edits / total_c_len) if total_c_len else 0.0
    print(f"Evaluated: {count} recordings")
    print(f"WER: {wer:.4f} ({total_w_edits}/{total_w_len})")
    print(f"CER: {cer:.4f} ({total_c_edits}/{total_c_len})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BVA ASR WER and CER.")
    parser.add_argument("--audio-dir", type=Path, required=True, help="Folder of audio files.")
    parser.add_argument("--csv", type=Path, required=True, help="CSV with filename,transcript.")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(os.environ.get("BVA_DB_PATH", "bva.db")),
        help="Optional SQLite DB path for shop glossary.",
    )
    parser.add_argument("--model", type=str, default=None, help="Whisper model override.")
    parser.add_argument("--language", type=str, default=None, help="Language code override.")
    args = parser.parse_args()
    evaluate_folder(
        args.audio_dir,
        args.csv,
        db_path=args.db,
        model=args.model,
        language=args.language,
    )


if __name__ == "__main__":
    main()
