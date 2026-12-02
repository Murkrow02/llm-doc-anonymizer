"""Readers/writers. Each format exposes:

    extract(path) -> str                      text used for detection
    write(src, dst, matcher, opts) -> dict    anonymized copy, same format; stats

Stats keys: replacements, not_located, attachments_removed, html_simplified.
"""
from __future__ import annotations

import csv
import email
import html
import io
import re
import tempfile
import zipfile
from email import policy
from email.utils import formataddr, getaddresses
from pathlib import Path

from .detection import Matcher, read_csv
from .util import apply_spans, norm_key, read_text

TEXT_EXT = {".txt", ".md", ".csv", ".tsv", ".json", ".xml", ".html", ".htm",
            ".log", ".yaml", ".yml", ".srt"}
OOXML_EXT = {".docx", ".docm", ".pptx", ".xlsx", ".xlsm"}
PANDOC_EXT = {".odt", ".rtf", ".epub"}


# ===================================================================== text

class TextFormat:
    def extract(self, path):
        return read_text(path)

    def write(self, src, dst, m: Matcher, opts):
        text = read_text(src)
        if Path(src).suffix.lower() in (".csv", ".tsv"):
            new, n = self._write_csv(text, m)
        else:
            spans = m.spans(text)
            new, n = apply_spans(text, spans), len(spans)
        Path(dst).write_text(new, encoding="utf-8")
        return {"replacements": n}

    @staticmethod
    def _write_csv(text, m: Matcher):
        """Cell by cell, so a replacement can never swallow a separator."""
        rows, dialect = read_csv(text)
        n, out = 0, []
        for row in rows:
            new = []
            for cell in row:
                sp = m.spans(cell)
                n += len(sp)
                new.append(apply_spans(cell, sp))
            out.append(new)
        first = text.splitlines()[0] if text else ""
        d = dialect.delimiter
        quote_all = first.startswith('"') and f'"{d}"' in first
        buf = io.StringIO()
        csv.writer(buf, delimiter=d, quotechar='"',
                   quoting=csv.QUOTE_ALL if quote_all else csv.QUOTE_MINIMAL,
                   lineterminator="\r\n" if "\r\n" in text[:20000] else "\n").writerows(out)
        return buf.getvalue(), n


# ====================================================== Office Open XML
# docx / pptx / xlsx are zip files of XML parts: edit the text nodes in place
# and copy every other byte untouched, so layout and formatting are preserved.

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
X = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"
CONTAINERS = {f"{{{W}}}p", f"{{{A}}}p", f"{{{X}}}si", f"{{{X}}}is", f"{{{X}}}text"}
TEXT_TAGS = [f"{{{W}}}t", f"{{{W}}}delText", f"{{{W}}}instrText", f"{{{A}}}t", f"{{{X}}}t"]
WORD_TEXT = {f"{{{W}}}t", f"{{{W}}}delText", f"{{{W}}}instrText"}
SKIP_PART = re.compile(r"(styles|theme|fontTable|settings|webSettings|numbering|"
                       r"\[Content_Types\]|media/|calcChain)", re.I)
DOC_PROPS = {"title", "subject", "description", "keywords", "creator",
             "lastModifiedBy", "Company", "Manager", "category", "lpwstr"}
CLEARED_PROPS = {"creator", "lastModifiedBy", "Company", "Manager"}
AUTHOR_ATTRS = {"author": "Author", "initials": "A", "userId": "Author"}


class OoxmlFormat:
    def __init__(self):
        from lxml import etree
        self.etree = etree
        self.parser = etree.XMLParser(resolve_entities=False, huge_tree=True)

    @staticmethod
    def _is_text_part(name):
        return name.endswith((".xml", ".rels")) and not SKIP_PART.search(name)

    @staticmethod
    def _groups(root):
        """Text nodes grouped by paragraph, so a value split across runs
        ("Ma" in bold + "rio Rossi") is still found."""
        groups, order = {}, []
        for t in root.iter(*TEXT_TAGS):
            c = t.getparent()
            while c is not None and c.tag not in CONTAINERS:
                c = c.getparent()
            key = c if c is not None else t
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(t)
        return [groups[k] for k in order]

    def extract(self, path):
        out = []
        q = self.etree.QName
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                if not self._is_text_part(info.filename):
                    continue
                try:
                    root = self.etree.fromstring(zf.read(info), self.parser)
                except self.etree.XMLSyntaxError:
                    continue
                out += ["".join(t.text or "" for t in g) for g in self._groups(root)]
                if info.filename.startswith("docProps/"):
                    out += [el.text for el in root.iter()
                            if isinstance(el.tag, str) and el.text and len(el) == 0
                            and q(el).localname in DOC_PROPS]
                if info.filename.endswith(".rels"):
                    out += [r.get("Target", "") for r in root
                            if r.get("TargetMode") == "External"]
        return "\n".join(out)

    @staticmethod
    def _redact_group(ts, m: Matcher) -> int:
        segs = [t.text or "" for t in ts]
        full = "".join(segs)
        spans = m.spans(full)
        if not spans:
            return 0
        owner = [i for i, s in enumerate(segs) for _ in s]
        out = [[] for _ in segs]
        i = k = 0
        while i < len(full):
            if k < len(spans) and spans[k][0] == i:
                a, b, ph = spans[k]
                out[owner[a]].append(ph)  # placeholder keeps the format of the first run
                i, k = b, k + 1
            else:
                out[owner[i]].append(full[i])
                i += 1
        for t, o in zip(ts, out):
            new = "".join(o)
            if new != (t.text or ""):
                t.text = new
                if t.tag in WORD_TEXT:
                    t.set(f"{{{XML_NS}}}space", "preserve")
        return len(spans)

    def _redact_tree(self, root, name, m: Matcher):
        n = sum(self._redact_group(g, m) for g in self._groups(root))
        changed = n > 0
        q = self.etree.QName
        for el in root.iter():
            if not isinstance(el.tag, str):
                continue
            for a in list(el.attrib):  # comment and revision authors
                local = q(a).localname
                if local in AUTHOR_ATTRS or (local == "name" and q(el).localname == "cmAuthor"):
                    el.set(a, AUTHOR_ATTRS.get(local, "Author"))
                    changed = True
            if q(el).localname == "author" and name.startswith("xl/comments") and el.text:
                el.text, changed = "Author", True
        if name.endswith(".rels"):  # hyperlink targets (mailto:, URLs)
            for rel in root:
                tgt = rel.get("Target")
                if rel.get("TargetMode") == "External" and tgt:
                    new = m.sub(tgt)
                    if new != tgt:
                        rel.set("Target", new)
                        n, changed = n + 1, True
        if name.startswith("docProps/"):
            for el in root.iter():
                if not isinstance(el.tag, str) or len(el) or not el.text:
                    continue
                local = q(el).localname
                if local in CLEARED_PROPS:
                    el.text, changed = "", True
                elif local in DOC_PROPS:
                    new = m.sub(el.text)
                    if new != el.text:
                        el.text, changed, n = new, True, n + 1
        return n, changed

    def write(self, src, dst, m: Matcher, opts):
        total = 0
        with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info)
                if self._is_text_part(info.filename):
                    try:
                        root = self.etree.fromstring(data, self.parser)
                    except self.etree.XMLSyntaxError:
                        root = None
                    if root is not None:
                        cnt, changed = self._redact_tree(root, info.filename, m)
                        total += cnt
                        if changed:
                            data = self.etree.tostring(root, xml_declaration=True,
                                                       encoding="UTF-8", standalone=True)
                zout.writestr(info, data)
        return {"replacements": total}


# ======================================================================= PDF

class PdfFormat:
    """True redaction: the text is removed from the content stream and a box
    with the placeholder is drawn in its place. On scanned pages (after OCR)
    the image pixels under each hit are blanked too."""

    def __init__(self):
        import pymupdf
        self.p = pymupdf

    def extract(self, path):
        with self.p.open(path) as doc:
            parts = [page.get_text(sort=True) for page in doc]
            for page in doc:
                parts += [a.info.get("content", "") for a in page.annots()]
                parts += [ln.get("uri", "") for ln in page.get_links()]
                parts += [w.field_value for w in page.widgets() if isinstance(w.field_value, str)]
            parts += [t[1] for t in doc.get_toc()]
            meta = doc.metadata or {}
            parts += [meta.get(k) or "" for k in ("title", "author", "subject", "keywords")]
        return "\n".join(parts)

    def scanned_pages(self, path) -> int:
        with self.p.open(path) as doc:
            return sum(1 for page in doc if len(page.get_text().strip()) < 30 and page.get_images())

    @staticmethod
    def _merge(rects):
        """Join boxes of one hit split word by word (typical of OCR text)."""
        out = []
        for r in sorted(rects, key=lambda r: (round(r.y0), r.x0)):
            if out:
                q = out[-1]
                same_line = min(q.y1, r.y1) - max(q.y0, r.y0) > 0.5 * min(q.height, r.height)
                if same_line and 0 <= r.x0 - q.x1 < q.height * 0.8:
                    out[-1] = q | r
                    continue
            out.append(r)
        return out

    @staticmethod
    def _boundary_ok(r, piece, words) -> bool:
        """Reject a hit inside a longer word ("Rossi" in "Rossini")."""
        cy = (r.y0 + r.y1) / 2
        line = sorted((w for w in words
                       if abs((w[1] + w[3]) / 2 - cy) < max(r.height, 1) * 0.5
                       and w[2] > r.x0 + 0.5 and w[0] < r.x1 - 0.5), key=lambda w: w[0])
        if not line:
            return True

        def char_at(w, x, before):
            x0, x1, txt = w[0], w[2], w[4]
            if x1 <= x0 or not txt:
                return ""
            i = round((x - x0) / (x1 - x0) * len(txt)) - (1 if before else 0)
            return txt[i] if 0 <= i < len(txt) else ""

        first, last = line[0], line[-1]
        if piece[0].isalnum() and first[0] < r.x0 - 1 and char_at(first, r.x0, True).isalnum():
            return False
        if piece[-1].isalnum() and last[2] > r.x1 + 1 and char_at(last, r.x1, False).isalnum():
            return False
        return True

    def write(self, src, dst, m: Matcher, opts):
        P = self.p
        black = opts.get("pdf_style") == "black"
        fill = (0, 0, 0) if black else (1, 1, 1)
        doc = P.open(src)
        total, missing = 0, []
        for page in doc:
            # annotations, links and form fields first (redactions are annotations too)
            for a in page.annots():
                c = a.info.get("content", "")
                new = m.sub(c)
                if new != c or a.info.get("title"):
                    a.set_info(content=new, title="")
                    a.update()
            for ln in page.get_links():
                if m.spans(ln.get("uri") or ""):
                    page.delete_link(ln)
            for w in page.widgets():
                if isinstance(w.field_value, str) and m.spans(w.field_value):
                    w.field_value = m.sub(w.field_value)
                    w.update()

            text = page.get_text()
            words = page.get_text("words")
            uniq = {}
            for a, b, ph in m.spans(text):
                uniq.setdefault(norm_key(text[a:b]), (text[a:b], ph))
            labels, done = [], []
            # longest first, so "Mario Rossi" wins over the "Rossi" inside it
            for orig, ph in sorted(uniq.values(), key=lambda x: -len(x[0])):
                pieces = [p for p in (re.sub(r"\s+", " ", x).strip() for x in orig.split("\n")) if p]
                found = False
                for idx, piece in enumerate(pieces):
                    hits = [r for r in page.search_for(piece) if self._boundary_ok(r, piece, words)]
                    for r in self._merge(hits):
                        if any((r & q).get_area() > 0.3 * r.get_area() for q in done):
                            continue
                        done.append(r)
                        # slightly smaller box: MuPDF removes every glyph the box
                        # touches and would eat letters of the neighbouring words
                        dx, dy = r.height * 0.12, r.height * 0.2
                        page.add_redact_annot(P.Rect(r.x0 + dx, r.y0 + dy, r.x1 - dx, r.y1 - dy),
                                              fill=fill)
                        found = True
                        if idx == 0:
                            labels.append((r, ph))
                            total += 1
                if not found:
                    missing.append(orig)
            if done:
                page.apply_redactions(images=P.PDF_REDACT_IMAGE_NONE,
                                      graphics=P.PDF_REDACT_LINE_ART_NONE,
                                      text=P.PDF_REDACT_TEXT_REMOVE)
                if page.get_images():
                    # second pass, slightly larger boxes (OCR boxes are approximate)
                    for r in done:
                        g = r.height * 0.15
                        page.add_redact_annot(P.Rect(r.x0 - g, r.y0 - g, r.x1 + g, r.y1 + g),
                                              fill=fill)
                    page.apply_redactions(images=P.PDF_REDACT_IMAGE_PIXELS,
                                          graphics=P.PDF_REDACT_LINE_ART_NONE,
                                          text=P.PDF_REDACT_TEXT_NONE)
            if not black:
                for r, ph in labels:
                    fs = r.height * 0.75
                    width = P.get_text_length(ph, fontname="helv", fontsize=fs)
                    if width > r.width:
                        fs = max(4.0, fs * r.width / width)
                    page.insert_text((r.x0, r.y1 - r.height * 0.22), ph,
                                     fontsize=fs, fontname="helv", color=(0, 0, 0))
        toc = doc.get_toc(simple=False)
        if toc:
            doc.set_toc([[t[0], m.sub(t[1]), *t[2:]] for t in toc])
        doc.set_metadata({})
        doc.del_xml_metadata()
        doc.save(dst, garbage=4, deflate=True, clean=True)
        doc.close()
        return {"replacements": total, "not_located": missing}


# ===================================================================== e-mail

DROP_HEADERS = {"message-id", "in-reply-to", "references", "thread-index",
                "x-ms-exchange-messagesentrepresentingtype", "x-microsoft-original-message-id",
                "received", "dkim-signature", "arc-seal", "arc-message-signature",
                "arc-authentication-results", "authentication-results", "x-originating-ip",
                "x-received", "received-spf", "x-google-smtp-source", "x-gm-message-state",
                "x-ms-exchange-organization-authas", "x-ms-exchange-crosstenant-id",
                "x-sender", "x-mailer"}
ADDRESS_HEADERS = {"from", "to", "cc", "bcc", "reply-to", "sender", "delivered-to",
                   "return-path", "resent-from", "resent-to", "disposition-notification-to"}
KEEP_HEADERS = {"content-type", "content-transfer-encoding", "content-disposition",
                "content-id", "mime-version", "date"}
ANON_DOMAIN = "anonymized.invalid"


def html_to_text(h: str) -> str:
    h = re.sub(r"(?is)<(script|style).*?</\1>", " ", h)
    h = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>|</li>", "\n", h)
    return html.unescape(re.sub(r"<[^>]+>", " ", h))


class EmlFormat:
    """Headers, text and HTML bodies, attachments (in any supported format).
    Routing headers are dropped; other attachments are replaced by a note."""

    def __init__(self, get_format):
        self.get_format = get_format  # extension -> format, for attachments

    @staticmethod
    def _load(path):
        return email.message_from_bytes(Path(path).read_bytes(), policy=policy.default)

    @staticmethod
    def _attachments(msg):
        for part in msg.walk():
            if part.is_multipart() or part.get_content_maintype() == "message":
                continue
            if part.get_filename() or part.get_content_disposition() == "attachment":
                yield part

    @staticmethod
    def _header_items(part):
        for k, v in part.items():
            if k.lower() not in KEEP_HEADERS and k.lower() not in DROP_HEADERS:
                yield k, str(v)

    @staticmethod
    def _sub_addresses(v, m: Matcher) -> str:
        """'Mario Rossi <m.rossi@x.it>' -> '"[PERSONA_1]" <email_1@anonymized.invalid>',
        still a valid address so mail clients open the file."""
        out = []
        for name, addr in getaddresses([v]):
            new_addr = m.sub(addr)
            if new_addr != addr or "[" in new_addr:
                ph = re.search(r"\[([A-Z_]+_\d+)\]", new_addr)
                new_addr = f"{(ph.group(1) if ph else 'anonymized').lower()}@{ANON_DOMAIN}"
            out.append(formataddr((m.sub(name), new_addr)))
        return ", ".join(out)

    def extract(self, path):
        msg = self._load(path)
        attachments = list(self._attachments(msg))
        out = []
        for part in msg.walk():
            out += [f"{k}: {v}" for k, v in self._header_items(part)]
        for part in msg.walk():
            if part.is_multipart() or part in attachments:
                continue
            if part.get_content_maintype() == "text":
                body = part.get_content()
                out.append(html_to_text(body) if part.get_content_subtype() == "html" else body)
        with tempfile.TemporaryDirectory() as td:
            for i, part in enumerate(attachments):
                name = part.get_filename() or f"attachment_{i}"
                out.append(f"Attachment: {name}")
                fmt = self.get_format(Path(name).suffix.lower())
                if fmt is None or fmt is self:
                    continue
                f = Path(td) / f"{i}{Path(name).suffix.lower()}"
                f.write_bytes(part.get_payload(decode=True) or b"")
                try:
                    out.append(fmt.extract(f))
                except Exception:  # noqa: BLE001 - unreadable attachment: skip its text
                    pass
        return "\n".join(out)

    def write(self, src, dst, m: Matcher, opts):
        msg = self._load(src)
        attachments = list(self._attachments(msg))
        total, removed, simplified = 0, [], 0
        for part in msg.walk():
            for k in list(part.keys()):
                if k.lower() in DROP_HEADERS:
                    del part[k]
            for k, v in list(self._header_items(part)):
                new = self._sub_addresses(v, m) if k.lower() in ADDRESS_HEADERS else m.sub(v)
                if new == v:
                    continue
                total += 1
                del part[k]
                new = new.replace("\n", " ")
                for candidate in (new, re.sub(r"\[([A-Z_]+_\d+)\]", lambda x: x.group(1).lower(), new)):
                    try:
                        part[k] = candidate
                        break
                    except Exception:  # noqa: BLE001 - header grammar; drop it if both fail
                        continue
        with tempfile.TemporaryDirectory() as td:
            for part in msg.walk():
                if part.is_multipart() or part.get_content_maintype() == "message":
                    continue
                if part in attachments:
                    name = part.get_filename() or "attachment"
                    ext = Path(name).suffix.lower()
                    new_name = m.sub(name)
                    if ext and not new_name.lower().endswith(ext):
                        new_name = m.sub(Path(name).stem) + ext
                    fmt = self.get_format(ext)
                    if fmt is None or fmt is self:
                        removed.append(name)
                        part.set_content(f"[attachment removed: {ext or 'unknown'} files "
                                         "cannot be anonymized]\n", subtype="plain",
                                         disposition="attachment",
                                         filename=new_name + ".removed.txt")
                        continue
                    a, b = Path(td) / f"in{ext}", Path(td) / f"out{ext}"
                    a.write_bytes(part.get_payload(decode=True) or b"")
                    total += fmt.write(a, b, m, opts).get("replacements", 0)
                    mt, st = part.get_content_type().split("/", 1)
                    part.set_content(b.read_bytes(), maintype=mt, subtype=st,
                                     disposition="attachment", filename=new_name)
                elif part.get_content_maintype() == "text":
                    body = part.get_content()
                    sub = part.get_content_subtype()
                    spans = m.spans(body)
                    new = apply_spans(body, spans)
                    total += len(spans)
                    if sub == "html" and m.spans(html_to_text(new)):
                        # a value split by tags ("<b>Mario</b> Rossi"): use the
                        # anonymized plain text rather than leave it in the HTML
                        plain = m.sub(html_to_text(new))
                        new = ('<html><body><pre style="white-space:pre-wrap;'
                               'font-family:inherit">' + html.escape(plain) + "</pre></body></html>")
                        simplified += 1
                    if new != body:
                        part.set_content(new, subtype=sub, charset="utf-8")
        Path(dst).write_bytes(msg.as_bytes(policy=policy.default))
        stats = {"replacements": total}
        if removed:
            stats["attachments_removed"] = removed
        if simplified:
            stats["html_simplified"] = simplified
        return stats


# ==================================================================== lookup

class Formats:
    """Format handlers by file extension."""

    def __init__(self):
        self.text = TextFormat()
        self.ooxml = OoxmlFormat()
        self.pdf = PdfFormat()
        self.eml = EmlFormat(self.for_extension)

    def for_extension(self, ext: str):
        ext = ext.lower()
        if ext == ".pdf":
            return self.pdf
        if ext in OOXML_EXT:
            return self.ooxml
        if ext == ".eml":
            return self.eml
        if ext in TEXT_EXT:
            return self.text
        return None
