"""Command line interface."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .llm import OllamaError
from .pipeline import Options, run

DESCRIPTION = """\
Anonymize documents with rules, NER and a local LLM. Every file gets an
anonymized copy in the same format; the same value gets the same placeholder
in every file.

Output: INPUT_anon/ (anonymized files) and INPUT_anon_review/ (report.md,
mapping.json, plain text of every output). The review folder contains the
original values: keep it private."""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="llm-doc-anonymizer", description=DESCRIPTION,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="folder or single file")
    ap.add_argument("-o", "--output-dir", type=Path,
                    help="output folder (default: INPUT_anon next to the input)")
    ap.add_argument("--terms", type=Path,
                    help="text file of values to always remove, one per line")
    ap.add_argument("--skip-types", default="",
                    help="comma-separated types to keep, e.g. DATA,URL")
    ap.add_argument("--mask-amounts", action="store_true",
                    help="also anonymize amounts of money (kept by default)")
    ap.add_argument("--no-ner", action="store_true", help="disable spaCy NER")
    ap.add_argument("--no-llm", action="store_true", help="rules and NER only")
    ap.add_argument("--model", default="gemma4:12b", help="Ollama model (default: %(default)s)")
    ap.add_argument("--host", default="http://localhost:11434", help="Ollama URL")
    ap.add_argument("--ctx", type=int, default=32768, help="LLM context in tokens")
    ap.add_argument("--chunk-tokens", type=int, default=8000,
                    help="tokens of text per LLM call: lower is more thorough and slower")
    ap.add_argument("--rounds", type=int, default=2, help="LLM verification rounds")
    ap.add_argument("--think", action="store_true", help="enable model reasoning (slow)")
    ap.add_argument("--no-ocr", action="store_true",
                    help="do not OCR scanned PDFs (they are then skipped)")
    ap.add_argument("--ocr-lang", default="ita+eng", help="Tesseract languages for OCR")
    ap.add_argument("--pdf-style", choices=["label", "black"], default="label",
                    help="label: white box with the placeholder; black: black bar")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    a = ap.parse_args(argv)

    terms = []
    if a.terms:
        terms = [t.strip() for t in a.terms.read_text(encoding="utf-8").splitlines() if t.strip()]
    opts = Options(
        output_dir=a.output_dir, terms=terms,
        skip_types={s.strip().upper() for s in a.skip_types.split(",") if s.strip()},
        mask_amounts=a.mask_amounts, use_ner=not a.no_ner, use_llm=not a.no_llm,
        model=a.model, host=a.host, ctx=a.ctx, chunk_tokens=a.chunk_tokens,
        rounds=a.rounds, think=a.think, ocr=not a.no_ocr, ocr_lang=a.ocr_lang,
        pdf_style=a.pdf_style)
    try:
        attention = run(a.input, opts)
    except (OllamaError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 1 if attention else 0


if __name__ == "__main__":
    sys.exit(main())
