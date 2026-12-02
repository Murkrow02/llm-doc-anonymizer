"""Run: read every file, detect, write anonymized copies, verify, report."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from .detection import (Registry, csv_detect, load_spacy, ner_candidates, place_compounds,
                        regex_detect)
from .formats import OOXML_EXT, PANDOC_EXT, Formats
from .llm import LLM
from .util import STRIP, log, norm_key, read_text


@dataclass
class Options:
    output_dir: Path | None = None
    terms: list[str] = field(default_factory=list)
    skip_types: set[str] = field(default_factory=set)
    mask_amounts: bool = False
    use_ner: bool = True
    use_llm: bool = True
    model: str = "gemma4:12b"
    host: str = "http://localhost:11434"
    ctx: int = 32768
    chunk_tokens: int = 8000
    rounds: int = 2
    think: bool = False
    ocr: bool = True
    ocr_lang: str = "ita+eng"
    pdf_style: str = "label"


@dataclass
class Doc:
    src: Path
    rel: Path
    work: Path | None = None        # file actually processed (after OCR / conversion)
    planned: Path | None = None     # output path relative to the output dir, before renaming
    out: Path | None = None
    fmt: object = None
    text: str = ""
    notes: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    llm_added: list = field(default_factory=list)
    verify_added: list = field(default_factory=list)
    verify_ignored: list = field(default_factory=list)
    leaks: list = field(default_factory=list)
    prepared: bool = False
    ok: bool = False


def _prepare(d: Doc, formats: Formats, tmp: Path, opts: Options) -> bool:
    ext = d.src.suffix.lower()
    d.work, d.planned = d.src, d.rel
    try:
        if ext == ".pdf":
            d.fmt = formats.pdf
            scanned = d.fmt.scanned_pages(d.src)
            if scanned:
                if not (opts.ocr and shutil.which("ocrmypdf")):
                    d.notes.append(f"{scanned} scanned page(s) and OCR unavailable: "
                                   "file NOT written (install ocrmypdf)")
                    return False
                log(f"  OCR on {scanned} scanned page(s)...")
                ocr = tmp / f"{len(list(tmp.iterdir()))}_ocr.pdf"
                subprocess.run(["ocrmypdf", "--skip-text", "-l", opts.ocr_lang,
                                "--output-type", "pdf", "-q", str(d.src), str(ocr)],
                               check=True, capture_output=True)
                d.work = ocr
                d.notes.append(f"OCR on {scanned} page(s): review visually, "
                               "OCR can misread names")
        elif ext in OOXML_EXT:
            d.fmt = formats.ooxml
        elif ext in PANDOC_EXT:
            if not shutil.which("pandoc"):
                d.notes.append("unsupported without pandoc: file NOT written")
                return False
            conv = tmp / f"{len(list(tmp.iterdir()))}_{d.src.stem}.docx"
            subprocess.run(["pandoc", str(d.src), "-o", str(conv)], check=True, capture_output=True)
            d.work, d.fmt, d.planned = conv, formats.ooxml, d.rel.with_suffix(".docx")
            d.notes.append(f"converted from {ext} to .docx (formatting may differ)")
        else:
            d.fmt = formats.for_extension(ext)
            if d.fmt is None:
                d.notes.append("unsupported format: file NOT written")
                return False
        # the file name goes through detection too
        d.text = f"[[FILE]] {d.src.name}\n" + d.fmt.extract(d.work)
        return True
    except subprocess.CalledProcessError as e:
        d.notes.append(f"conversion/OCR failed: {e.stderr.decode(errors='replace')[-300:]}")
    except Exception as e:  # noqa: BLE001 - one bad file must not stop the run
        d.notes.append(f"read error: {type(e).__name__}: {e}")
    return False


def _safe_name(reg: Registry, name: str) -> str:
    suffix = Path(name).suffix
    stem = name[:-len(suffix)] if suffix else name
    new = reg.matcher.sub(stem).replace("/", "_").replace(":", "_")
    return (new or "file") + suffix


def _write(d: Doc, reg: Registry, out_dir: Path, opts: Options) -> None:
    target = out_dir.joinpath(*[_safe_name(reg, p) for p in d.planned.parts])
    if d.out and d.out != target and d.out.exists():
        d.out.unlink()  # name changed after a verification round
    d.out = target
    d.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        d.stats = d.fmt.write(d.work, d.out, reg.matcher, {"pdf_style": opts.pdf_style})
        d.ok = True
    except Exception as e:  # noqa: BLE001
        d.ok = False
        where = [ln.strip() for ln in traceback.format_exc().splitlines()
                 if ln.strip().startswith("File")][-2:]
        d.notes.append(f"write error: {type(e).__name__}: {e} ({' | '.join(where)})")
        if d.out.exists():
            d.out.unlink()  # never leave a half-written, possibly un-redacted file


def _leak_check(d: Doc, reg: Registry) -> str:
    out_text = d.fmt.extract(d.out)
    d.leaks = sorted({out_text[a:b] for a, b, _ in reg.matcher.spans(out_text)})
    return out_text


def _variant(t: str, low: str) -> str:
    """The LLM's text if it occurs in the document, else trimmed of punctuation."""
    for v in (t.strip(), t.strip(STRIP)):
        if v and norm_key(v) in low:
            return v
    return ""


def run(input_path: Path, opts: Options) -> int:
    """Anonymize a file or a folder. Returns the number of files that need
    attention (not written, or with residual values)."""
    inp = Path(input_path).expanduser().resolve()
    if inp.is_file():
        base, files = inp.parent, [inp]
    elif inp.is_dir():
        base, files = inp, None
    else:
        raise FileNotFoundError(inp)
    out_dir = Path(opts.output_dir or base.parent / f"{base.name}_anon").expanduser().resolve()
    review_dir = out_dir.parent / f"{out_dir.name}_review"
    if files is None:
        files = sorted(p for p in base.rglob("*")
                       if p.is_file() and not p.name.startswith((".", "~$"))
                       and out_dir not in p.parents and review_dir not in p.parents)
    if not files:
        raise FileNotFoundError(f"no files in {inp}")

    reg = Registry(opts.skip_types, keep_amounts=not opts.mask_amounts)
    llm = None
    if opts.use_llm:
        llm = LLM(opts.model, opts.host, opts.ctx, opts.chunk_tokens, opts.think)
        llm.check()
        log(f"LLM: {opts.model}, context {opts.ctx} tokens, chunks of ~{llm.chunk_chars} chars")
    reg.confirm_single = llm is not None
    nlp = load_spacy() if opts.use_ner else None
    formats = Formats()
    started = time.time()

    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)

        # 1. read every file, rule-based detection, NER candidates
        docs, ner = [], {}
        for f in files:
            d = Doc(f, f.relative_to(base))
            docs.append(d)
            log(f"[read] {d.rel}")
            d.prepared = _prepare(d, formats, tmp, opts)
            if not d.prepared:
                log(f"  skipped: {'; '.join(d.notes)}")
                continue
            regex_detect(d.text, reg, opts.terms)
            if d.src.suffix.lower() in (".csv", ".tsv"):
                csv_detect(read_text(d.work), reg)
            if nlp:
                ner[id(d)] = ner_candidates(d.text, nlp)
                for t, label in ner[id(d)]:
                    reg.add(t, label, "ner")
        ready = [d for d in docs if d.prepared]

        # 2. LLM detection: missed values, validation of NER candidates
        if llm:
            for d in ready:
                log(f"[detect] {d.rel}")
                known = [t for t, _ in reg.active_entities()]
                ents, rejected, shown = llm.detect(d.text, str(d.rel), known,
                                                   [t for t, _ in ner.get(id(d), [])])
                low = norm_key(d.text)
                for t, typ in ents:
                    t = _variant(t, low)
                    if t and reg.add(t, typ, "llm", strip=False):
                        d.llm_added.append(f"{t} ({typ})")
                reg.vote_ner(shown, rejected)
        for d in ready:
            place_compounds(d.text, reg)

        # 3. write: every value found anywhere is replaced everywhere
        reg.finalize()
        for d in ready:
            log(f"[write] {d.rel}")
            _write(d, reg, out_dir, opts)

        # 4. the LLM re-reads the output; new findings trigger a rewrite
        for rnd in range(1, (opts.rounds if llm else 0) + 1):
            new = 0
            for d in (d for d in ready if d.ok):
                log(f"[verify {rnd}] {d.rel}")
                out_text = _leak_check(d, reg)
                low, out_low = norm_key(d.text), norm_key(out_text)
                for raw, typ in llm.verify(out_text, str(d.rel)):
                    t = _variant(raw, low)
                    if t and "[" not in t and norm_key(t) in out_low:
                        if reg.add(t, typ, "verify", strip=False):
                            d.verify_added.append(f"{t} ({typ})")
                            new += 1
                    elif raw.strip() and "[" not in raw:
                        d.verify_ignored.append(f"{raw.strip()} ({typ})")
            if not new:
                log(f"[verify {rnd}] nothing left")
                break
            log(f"[verify {rnd}] {new} new value(s): rewriting")
            reg.finalize()
            for d in ready:
                _write(d, reg, out_dir, opts)

        # 5. deterministic final check, plain-text copies for review
        (review_dir / "text").mkdir(parents=True, exist_ok=True)
        for d in (d for d in ready if d.ok):
            out_text = _leak_check(d, reg)
            rel = d.out.relative_to(out_dir)
            txt = review_dir / "text" / rel.with_suffix(rel.suffix + ".txt")
            txt.parent.mkdir(parents=True, exist_ok=True)
            txt.write_text(out_text, encoding="utf-8")

    (review_dir / "mapping.json").write_text(
        json.dumps(reg.mapping(), ensure_ascii=False, indent=2), encoding="utf-8")
    _report(review_dir / "report.md", docs, reg, llm, time.time() - started, out_dir)

    attention = sum(1 for d in docs if not d.ok or d.leaks)
    log(f"\n{sum(d.ok for d in docs)}/{len(docs)} files anonymized -> {out_dir}")
    log(f"review files (report.md and mapping.json contain ORIGINAL values) -> {review_dir}")
    if attention:
        log(f"ATTENTION: {attention} file(s) not written or with residual values, see report.md")
    return attention


def _report(path: Path, docs, reg: Registry, llm, secs: float, out_dir: Path) -> None:
    lines = ["# Anonymization report", "",
             "This file contains ORIGINAL values. Do not share it.", "",
             f"- output: `{out_dir}`",
             f"- files: {len(docs)}, written: {sum(d.ok for d in docs)}, "
             f"with residual values: {sum(bool(d.leaks) for d in docs)}",
             f"- distinct values anonymized: {len(reg.mapping())}",
             f"- time: {secs / 60:.1f} min"]
    if llm:
        lines.append(f"- LLM calls: {llm.calls} ({llm.seconds / 60:.1f} min)")
    lines.append("")
    for d in sorted(docs, key=lambda d: (d.ok and not d.leaks, str(d.rel))):
        status = "NOT WRITTEN" if not d.ok else "RESIDUAL VALUES" if d.leaks else "ok"
        lines.append(f"## {d.rel} — {status}")
        if d.ok:
            lines.append(f"- output: `{d.out.relative_to(out_dir)}`")
        lines += [f"- {n}" for n in d.notes]
        s = d.stats
        if s:
            lines.append(f"- replacements: {s.get('replacements', 0)}")
            if s.get("html_simplified"):
                lines.append(f"- {s['html_simplified']} HTML bod(y/ies) converted to plain text "
                             "(a value was split by HTML tags)")
            if s.get("attachments_removed"):
                lines.append(f"- attachments removed (format not supported): {s['attachments_removed']}")
            if s.get("not_located"):
                lines.append(f"- found in the PDF text but not located on the page, check "
                             f"visually: {s['not_located']}")
        if d.leaks:
            lines.append(f"- **still present in the output**: {d.leaks}")
        if d.llm_added:
            lines.append(f"- added by the LLM: {d.llm_added}")
        if d.verify_added:
            lines.append(f"- added during verification: {d.verify_added}")
        if d.verify_ignored:
            lines.append(f"- reported during verification but not in the text (likely LLM "
                         f"errors): {d.verify_ignored}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
