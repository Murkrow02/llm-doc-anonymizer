"""Rule-based detection, the shared registry of sensitive values and the matcher
that finds them again in any text."""
from __future__ import annotations

import csv
import html
import io
import re

from .util import STRIP, log, norm_key

MONTHS = (r"gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|"
          r"settembre|ottobre|novembre|dicembre")

# (label, pattern). Order matters: more specific patterns first.
PATTERNS = [
    ("EMAIL", r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    ("URL", r"\b(?:https?://|www\.)[^\s<>\"')\]]+"),
    ("IBAN", r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]){11,30}\b"),
    ("CODICE_FISCALE", r"\b[A-Z]{6}\s?\d{2}[A-EHLMPRST]\d{2}\s?[A-Z]\d{3}[A-Z]\b"),
    ("PARTITA_IVA", r"(?i:\b(?:p\.?\s?iva|partita\s+iva|vat)[\s.:n°]*)(?:IT)?\d{11}\b"),
    ("CARTA", r"\b(?:\d{4}[ -]?){3}\d{4}\b"),
    ("IP", r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    ("TELEFONO",
     r"(?<![\w])(?:\+|00)\d{1,3}[\s./-]?(?:\(?\d{1,4}\)?[\s./-]?){2,5}\d{2,4}\b"
     r"|\b3\d{2}[\s./-]?\d{3}[\s./-]?\d{3,4}\b"
     r"|\b0\d{1,4}[\s./-]?\d{5,8}\b"),
    ("DATA",
     r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"
     r"|\b\d{4}-\d{2}-\d{2}\b"
     rf"|(?i:\b\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}}\b)"),
    ("INDIRIZZO",
     r"(?i:\b(?:via|viale|v\.le|piazza|p\.zza|piazzale|corso|c\.so|largo|"
     r"vicolo|strada|località|loc\.|contrada)\s+)"
     r"[A-ZÀ-Ü][\w'À-ü. ]{1,40}?(?:,?\s*(?:n\.?\s*)?\d+[A-Za-z]?(?:/\d+)?)?"
     r"(?=[,\n;]|\s{2}|$)"),
    ("CAP", r"\b\d{5}\s+[A-ZÀ-Ü][a-zà-ü]+(?:\s+\(?[A-Z]{2}\)?)?"),
    ("TARGA", r"\b[A-Z]{2}\s?\d{3}\s?[A-Z]{2}\b"),
]
COMPILED = [(label, re.compile(p, re.MULTILINE)) for label, p in PATTERNS]

# Title followed by capitalized words: "Sig. Mario Rossi", "Dott.ssa Anna Bianchi".
TITLE_NAME = re.compile(
    r"(?i:\b(?:sig(?:\.|nor|nora)?|sig\.ra|dott(?:\.|or|ssa|\.ssa)?|avv\.?|"
    r"ing\.?|prof(?:\.|ssa|\.ssa)?|geom\.?|rag\.?|arch\.?|mr\.?|mrs\.?|ms\.?|"
    r"dr\.?)\s+)"
    r"((?:[A-ZÀ-Ü][a-zà-ü'’]+|[A-ZÀ-Ü]{2,})"
    r"(?:\s+(?:[A-ZÀ-Ü][a-zà-ü'’]+|[A-ZÀ-Ü]{2,})){0,3})")

# Value after a form label: "Nome: Mario", "Cognome e nome: ROSSI MARIO".
LABEL_NAME = re.compile(
    r"(?i:\b(?:nome|cognome|nominativo|cliente|paziente|intestatario|"
    r"sottoscritto|sottoscritta|firmato|referente|contatto)\b[^:\n]{0,15}:\s*)"
    r"([^\n,;]{2,60}?)(?=\s{2,}|[,;\n]|$)",
    re.MULTILINE)

# Company name ending with a legal form: "Rossi Costruzioni S.p.A.".
COMPANY = re.compile(
    r"((?:[A-ZÀ-Ü0-9][\w'’À-ÿ.-]*|&)"
    r"(?:[ \t]+(?:[A-ZÀ-Ü0-9][\w'’À-ÿ.-]*|&|di|de|e|del|della|dei|delle|and)){0,6}"
    r"[ \t]+(?:S\.?\s?r\.?\s?l\.?(?:s\.?)?|S\.?\s?p\.?\s?A\.?|S\.?\s?a\.?\s?s\.?|"
    r"S\.?\s?n\.?\s?c\.?|S\.?\s?c\.?\s?a\.?\s?r\.?\s?l\.?|Onlus|SRL|SPA|GmbH|Ltd\.?|Inc\.?))"
    r"(?!\w)")
# Leading words that are not part of a company name ("Tra Rossi S.r.l. e ...").
COMPANY_LEAD = {"tra", "fra", "con", "per", "la", "il", "lo", "gli", "le", "l'",
                "della", "dalla", "alla", "presso", "da", "di", "a", "e", "spett.",
                "spett.le", "spettabile", "società", "ditta", "azienda", "cliente",
                "fornitore", "riservato", "-"}

# Amounts of money are not personal data: "1.085,32 €", "161,33 € x 6 notti".
MONEY = re.compile(
    r"[-+]?\s*(?:€|\$|eur\b|euro\b|usd\b)?\s*[-+]?\d[\d.,\s]*"
    r"(?:\s*(?:€|\$|eur|euro|usd))?(?:\s*x\s*\d+\s*(?:notti|nights?))?", re.I)

# Chinese, Japanese and Korean names can be a single character ("瑶").
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")


def _min_len_ok(text: str) -> bool:
    return len(text) >= 2 or bool(CJK.fullmatch(text))


# Words NER often mistakes for names.
NER_NOISE = {"via", "viale", "corso", "piazza", "piazzale", "largo", "vicolo",
             "strada", "contrada", "località", "sig", "sig.ra", "dott", "dott.ssa",
             "avv", "ing", "prof", "geom", "nome", "cognome", "città", "email",
             "tel", "telefono", "cellulare", "firmato", "firma", "cliente",
             "pratica", "riservato", "gentile", "cordiali", "oggetto", "spett",
             "spettabile", "egregio", "data", "luogo", "allegato", "pagina"}

# Prefixes ignored when deciding whether two values are the same one.
LEAD_LABEL = re.compile(
    r"^(?:mailto:|tel:|\+39\s*|0039\s*)|^(?:iban|p\.?\s?iva|partita\s+iva|c\.?\s?f\.?|"
    r"codice\s+fiscale|sig\.ra|sig\.?|signor[ae]?|dott\.?ssa|dott\.?|avv\.?|ing\.?|"
    r"prof\.?ssa|prof\.?|geom\.?|rag\.?|arch\.?)(?:\s*[:.n°]\s*|\s+)", re.I)

# CSV headers whose values are always sensitive, whatever the LLM says.
CSV_COLUMNS = [
    (re.compile(r"^(guest|booker|customer|client)(\s*name)?$|nome dell'ospite|^ospite$|"
                r"^nome$|^cognome$|nominativo|^name$|full\s*name|first\s*name|last\s*name|"
                r"^intestatario$|^cliente$|^titolare$", re.I), "PERSONA"),
    (re.compile(r"e-?mail", re.I), "EMAIL"),
    (re.compile(r"phone|telefono|cellulare|^tel\.?$|mobile", re.I), "TELEFONO"),
    (re.compile(r"^contatt|^contact", re.I), "ALTRO"),
    (re.compile(r"indirizzo|address|^via$", re.I), "INDIRIZZO"),
]


def canon(s: str) -> str:
    """Canonical form: "Dott. Anna Bianchi", "Anna Bianchi." and "anna bianchi"
    are the same value and get the same placeholder."""
    t = s.strip(STRIP)
    while True:
        new = LEAD_LABEL.sub("", t).strip(STRIP)
        if new == t:
            break
        t = new
    if re.fullmatch(r"[\d\s./()-]+", t):  # numbers: ignore spacing
        t = re.sub(r"\D", "", t)
    return norm_key(t)


class Matcher:
    """Finds every known value in a string: longest first, whole words only,
    any whitespace between words, case-insensitive (single words: own
    capitalization or ALL CAPS only, so a flat called "Simply" does not hide
    the adverb "simply")."""

    def __init__(self, entries: dict[str, str], exact: dict[str, str] | None = None):
        self.lookup = entries
        exact = exact or {}
        pats = []
        for key in sorted(entries, key=len, reverse=True):
            if key in exact:
                t = exact[key]
                body = "(?-i:" + "|".join(re.escape(v) for v in dict.fromkeys([t, t.upper()])) + ")"
            else:
                body = r"\s+".join(re.escape(p) for p in key.split(" "))
            if key[0].isalnum():
                body = r"(?<!\w)" + body
            if key[-1].isalnum():
                body += r"(?!\w)"
            pats.append(body)
        self.rx = re.compile("|".join(pats), re.IGNORECASE) if pats else None

    def spans(self, s: str):
        if not self.rx or not s:
            return []
        return [(m.start(), m.end(), self.lookup.get(norm_key(m.group(0)), "[ALTRO]"))
                for m in self.rx.finditer(s)]

    def sub(self, s: str) -> str:
        from .util import apply_spans
        return apply_spans(s, self.spans(s))


class Registry:
    """Every sensitive value found, shared by all files of a run."""

    def __init__(self, skip_types: set[str] | None = None, keep_amounts: bool = True):
        self.skip = skip_types or set()
        self.keep_amounts = keep_amounts
        self.confirm_single = False  # True when an LLM validates NER candidates
        self.ents: dict[str, dict] = {}
        self.canons: dict[str, str] = {}
        self.votes: dict[str, list] = {}
        self.ner_rejected: set[str] = set()
        self.counters: dict[str, int] = {}
        self.matcher = Matcher({})

    def _acceptable(self, text: str, label: str) -> bool:
        if label in self.skip or not _min_len_ok(text) or "[" in text or "]" in text:
            return False
        if text.isdigit() and len(text) < 4:
            return False
        if re.search(r'[\t\n]|",|,"|";|;"', text):  # spans CSV cells or lines
            return False
        if (self.keep_amounts and MONEY.fullmatch(text)
                and re.search(r"€|\$|eur|usd|\d,\d{2}\b", text, re.I)):
            return False
        return True

    def add(self, text: str, label: str, source: str, strip: bool = True) -> bool:
        """Register a value. Returns True if it is a new active value."""
        text = re.sub(r"\s+", " ", text.strip(STRIP) if strip else text.strip())
        if not self._acceptable(text, label):
            return False
        k = norm_key(text)
        e = self.ents.get(k)
        if e:
            was_active = self._active(k)
            if source != "ner" and e["ph"] is None and e["sources"] <= {"ner"}:
                e["label"] = label  # NER only guessed the type
            e["sources"].add(source)
            return not was_active and self._active(k)
        c = canon(text)
        if not _min_len_ok(c):
            return False
        twin = self.canons.get(c)
        if twin and twin in self.ents:
            root = self.ents[twin].get("alias_of", twin)
            self.ents[k] = {"text": text, "label": self.ents[root]["label"],
                            "sources": {source}, "ph": None, "alias_of": root}
            return False
        self.canons[c] = k
        self.ents[k] = {"text": text, "label": label, "sources": {source}, "ph": None}
        if label == "PERSONA":
            # "Mario Rossi" also hides "Rossi" alone, with the same placeholder
            parts = [p for p in re.findall(r"[A-ZÀ-Ý][\wÀ-ÿ'’]{3,}", LEAD_LABEL.sub("", text))
                     if p.casefold() not in NER_NOISE]
            if len(parts) > 1:
                for p in parts:
                    pk = norm_key(p)
                    if pk not in self.ents:
                        self.ents[pk] = {"text": p, "label": label, "ph": None,
                                         "sources": {"alias"}, "alias_of": k}
        return self._active(k)

    def vote_ner(self, presented, rejected) -> None:
        """Drop a NER candidate only if the LLM rejected it in most of the chunks
        where it was shown: one bad answer must not un-hide a real name."""
        for t in presented:
            self.votes.setdefault(norm_key(t), [0, 0])[1] += 1
        for t in rejected:
            self.votes.setdefault(norm_key(t), [0, 0])[0] += 1
        self.ner_rejected = {k for k, (rej, shown) in self.votes.items()
                             if shown and rej * 2 > shown}

    def _active(self, k: str) -> bool:
        e = self.ents[k]
        if "alias_of" in e:
            return self._active(e["alias_of"])
        if e["sources"] <= {"ner"}:
            if k in self.ner_rejected:
                return False
            if self.confirm_single and " " not in e["text"]:
                return False  # one-word NER guess never confirmed by the LLM
        return True

    def is_active(self, text: str) -> bool:
        k = norm_key(text)
        return k in self.ents and self._active(k)

    def active_entities(self):
        return [(e["text"], e["label"]) for k, e in self.ents.items() if self._active(k)]

    def finalize(self) -> None:
        """Assign placeholders to new values and rebuild the matcher."""
        for k, e in self.ents.items():
            if "alias_of" in e or not self._active(k) or e["ph"]:
                continue
            n = self.counters.get(e["label"], 0) + 1
            self.counters[e["label"]] = n
            e["ph"] = f"[{e['label']}_{n}]"
        for e in self.ents.values():
            if "alias_of" in e:
                root = e["alias_of"]
                while "alias_of" in self.ents[root]:
                    root = self.ents[root]["alias_of"]
                e["alias_of"] = root
                e["ph"] = self.ents[root]["ph"]
        active = {k: e for k, e in self.ents.items() if self._active(k) and e["ph"]}
        for e in list(active.values()):
            for v in {html.escape(e["text"]), html.escape(e["text"], quote=False)}:
                active.setdefault(norm_key(v), {"text": v, "ph": e["ph"]})  # "&amp;" in HTML
        exact = {k: e["text"] for k, e in active.items()
                 if re.fullmatch(r"[^\W\d_][\w'’-]*", e["text"])}
        self.matcher = Matcher({k: e["ph"] for k, e in active.items()}, exact)

    def mapping(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for k, e in self.ents.items():
            if self._active(k) and e["ph"]:
                out.setdefault(e["ph"], []).append(e["text"])
        return dict(sorted(out.items()))


# ------------------------------------------------------------------ detectors

def regex_detect(text: str, reg: Registry, terms=()) -> None:
    for t in terms:
        rx = re.compile(r"(?<!\w)" + re.escape(t) + r"(?!\w)", re.IGNORECASE)
        for m in rx.finditer(text):
            reg.add(m.group(0), "TERMINE", "terms", strip=False)
    for label, rx in COMPILED:
        for m in rx.finditer(text):
            reg.add(m.group(0), label, "regex", strip=False)
    for rx in (TITLE_NAME, LABEL_NAME):
        for m in rx.finditer(text):
            reg.add(m.group(1), "PERSONA", "regex")
    for m in COMPANY.finditer(text):
        words = m.group(1).split()
        while len(words) > 1 and words[0].casefold() in COMPANY_LEAD:
            words.pop(0)
        if len(words) > 1:
            reg.add(" ".join(words), "ORGANIZZAZIONE", "regex", strip=False)


def place_compounds(text: str, reg: Registry) -> None:
    """"Marina di X" must go entirely once X is known, not leave "Marina di [LUOGO]"."""
    places = [t for t, label in reg.active_entities()
              if label in ("LUOGO", "CAP", "INDIRIZZO") and len(t) >= 4 and " " not in t]
    for pl in places:
        rx = (r"\b[A-ZÀ-Ü][\w'’]+\s+(?:di|del|della|dei|de|d'|sul|sulla|a|al)\s+"
              + re.escape(pl) + r"\b")
        for m in re.finditer(rx, text):
            reg.add(m.group(0), "LUOGO", "regex", strip=False)


def read_csv(text: str):
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    return list(csv.reader(io.StringIO(text), dialect)), dialect


def csv_detect(text: str, reg: Registry) -> None:
    """Every value of a column such as "Guest name" or "E-mail" is sensitive."""
    rows, _ = read_csv(text)
    if not rows:
        return
    cols = {}
    for i, h in enumerate(rows[0]):
        for rx, label in CSV_COLUMNS:
            if rx.search(h.strip()):
                cols[i] = label
                break
    for row in rows[1:]:
        for i, label in cols.items():
            if i < len(row) and row[i].strip() and not re.fullmatch(r"[\d\s.,-]*", row[i]):
                reg.add(row[i], label, "regex", strip=False)


def load_spacy(models=("it_core_news_lg", "it_core_news_md", "it_core_news_sm")):
    try:
        import spacy
    except ImportError:
        log("NER: spaCy not installed, skipped")
        return None
    for model in models:
        try:
            nlp = spacy.load(model, disable=["parser", "lemmatizer", "tagger"])
            nlp.max_length = 200_000
            log(f"NER: spaCy {model}")
            return nlp
        except OSError:
            continue
    log("NER: no spaCy model found (python -m spacy download it_core_news_lg)")
    return None


def ner_candidates(text: str, nlp):
    labels = {"PER": "PERSONA", "PERSON": "PERSONA", "ORG": "ORGANIZZAZIONE",
              "LOC": "LUOGO", "GPE": "LUOGO"}
    lowercase_words = set(re.findall(r"\b[a-zà-ÿ]{3,}\b", text))  # common words
    out = []
    for i in range(0, len(text), 100_000):
        for ent in nlp(text[i:i + 100_000]).ents:
            label = labels.get(ent.label_)
            if not label or re.search(r'[\n\t";|]', ent.text.strip()):
                continue
            t = re.sub(r"\s+", " ", ent.text).strip(STRIP)
            if len(t) < 3 or not t[0].isupper() or "[" in t:
                continue
            if " " not in t and (t.casefold() in lowercase_words
                                 or t.casefold().rstrip(".") in NER_NOISE
                                 or nlp.vocab[t.lower()].is_stop):
                continue
            out.append((t, label))
    return out
