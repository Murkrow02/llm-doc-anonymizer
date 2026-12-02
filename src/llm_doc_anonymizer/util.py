"""Small helpers shared by every module."""
from __future__ import annotations

import re
import sys
from pathlib import Path

# Characters trimmed from the ends of a detected value.
STRIP = " \t\r\n.,;:!?\"'«»()[]{}<>“”‘’*_-–—"


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def norm_key(s: str) -> str:
    """Whitespace-collapsed, case-folded form used to compare values."""
    return re.sub(r"\s+", " ", s).strip().casefold()


def apply_spans(s: str, spans) -> str:
    """Replace non-overlapping (start, end, replacement) spans in s."""
    out, last = [], 0
    for a, b, rep in spans:
        out.append(s[last:a])
        out.append(rep)
        last = b
    out.append(s[last:])
    return "".join(out)


def read_text(path: Path) -> str:
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")
