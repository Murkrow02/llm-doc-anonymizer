"""Local LLM (Ollama) used to find what the rules miss and to verify the output.

Prompts are in Italian: the tool targets Italian documents (codice fiscale,
partita IVA, Italian addresses). The placeholder labels are the JSON enum below.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from .util import log, norm_key

TYPES = ["PERSONA", "ORGANIZZAZIONE", "LUOGO", "INDIRIZZO", "EMAIL", "TELEFONO",
         "CODICE_FISCALE", "PARTITA_IVA", "IBAN", "DOCUMENTO", "DATA", "CODICE", "ALTRO"]

CATEGORIES = """\
- PERSONA: nomi, cognomi, firme, iniziali con cognome, soprannomi
- ORGANIZZAZIONE: ragioni sociali di aziende, studi professionali, società, \
associazioni, banche, cliniche e strutture private
- LUOGO: città, comuni, frazioni quando indicano nascita, residenza, domicilio o sede
- INDIRIZZO: vie, piazze, numeri civici, CAP
- EMAIL, TELEFONO, CODICE_FISCALE, PARTITA_IVA, IBAN
- DOCUMENTO: numeri di carta d'identità, passaporto, patente, tessera sanitaria, targhe
- DATA: date di nascita e date che, insieme ad altri dati, identificano una persona
- CODICE: numeri di pratica, contratto, polizza, fattura, cliente, matricola, \
protocollo, prenotazione, codici interni
- ALTRO: qualsiasi altro dato identificativo (username, siti personali, numeri di conto)"""

RULES = """\
Regole:
1. Copia ogni dato ESATTAMENTE come appare nel testo (stesse maiuscole, spazi e \
punteggiatura), senza parole in più o in meno: verrà cercato e sostituito automaticamente.
2. Se lo stesso dato compare in forme diverse (es. "Mario Rossi", "ROSSI MARIO", \
"Rossi"), elenca ogni forma.
3. NON elencare: parole comuni, ruoli generici (il cliente, il paziente, il legale \
rappresentante), titoli (Dott., Sig.), nomi di leggi e norme, enti pubblici \
nazionali (INPS, Agenzia delle Entrate), prodotti o software di uso comune, \
intestazioni di moduli, importi in denaro.
4. Nomi di persona e ragioni sociali (es. "Studio X & Partners S.r.l.", \
"Rossi Costruzioni S.p.A.") vanno SEMPRE anonimizzati, anche se contengono parole \
comuni come Studio, Partners, Costruzioni.
5. Nel dubbio su un dato che potrebbe identificare qualcuno, includilo.
6. Rispondi solo con il JSON richiesto."""

DETECT_SYSTEM = f"""Sei un esperto di protezione dei dati personali (GDPR) \
incaricato di anonimizzare documenti prima della condivisione.
Individua nel testo OGNI dato che identifica, direttamente o indirettamente, una \
persona fisica, un'azienda o un ente privato, o un luogo riconducibile a loro.

Categorie:
{CATEGORIES}

{RULES}"""

VERIFY_SYSTEM = f"""Sei un revisore di privacy (GDPR). Il documento che ricevi è \
GIÀ stato anonimizzato: i dati personali sono stati sostituiti da segnaposto tra \
parentesi quadre come [PERSONA_1], [EMAIL_3], [CODICE_FISCALE_2]. I segnaposto \
sono corretti e vanno ignorati.
Trova i dati identificativi RIMASTI, sfuggiti all'anonimizzazione. Se non ne \
trovi, restituisci una lista vuota: non inventare.

Categorie:
{CATEGORIES}

{RULES}"""


def _schema(with_false_positives: bool) -> dict:
    props = {"entities": {"type": "array", "items": {
        "type": "object",
        "properties": {"text": {"type": "string"},
                       "type": {"type": "string", "enum": TYPES}},
        "required": ["text", "type"]}}}
    if with_false_positives:
        props["false_positives"] = {"type": "array", "items": {"type": "string"}}
    return {"type": "object", "properties": props, "required": list(props)}


class ContextOverflow(Exception):
    pass


class OllamaError(RuntimeError):
    pass


class LLM:
    """Ollama chat client with JSON-schema output and context-aware chunking."""

    def __init__(self, model: str, host: str = "http://localhost:11434",
                 ctx: int = 32768, chunk_tokens: int = 8000, think: bool = False):
        self.model, self.host, self.ctx, self.think = model, host.rstrip("/"), ctx, think
        # ~3 characters per token for Italian; leave room for prompt and answer
        self.chunk_chars = max(2000, min(chunk_tokens, ctx - 6000) * 3)
        self.calls = 0
        self.seconds = 0.0

    def check(self) -> None:
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=10) as r:
                names = {m["name"] for m in json.loads(r.read())["models"]}
        except (urllib.error.URLError, OSError) as e:
            raise OllamaError(f"Ollama not reachable at {self.host} ({e}). "
                              "Start Ollama or use --no-llm.") from e
        if self.model not in names and f"{self.model}:latest" not in names:
            raise OllamaError(f"Model {self.model} not found in Ollama "
                              f"(available: {', '.join(sorted(names)) or 'none'}). "
                              f"Run: ollama pull {self.model}")

    def _chat(self, system: str, user: str, schema: dict) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
            "format": schema,
            "think": self.think,
            "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 42, "num_ctx": self.ctx,
                        "num_predict": 4096},
        }
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=1800) as r:
            data = json.loads(r.read())
        self.calls += 1
        self.seconds += time.time() - t0
        if data.get("prompt_eval_count", 0) >= self.ctx - 64:
            raise ContextOverflow()
        return json.loads(data["message"]["content"])

    def _ask(self, system: str, user: str, schema: dict) -> dict:
        for attempt in range(3):
            try:
                return self._chat(system, user, schema)
            except json.JSONDecodeError:
                if attempt == 2:
                    log("    LLM: invalid answer, chunk skipped")
        return {}

    def chunks(self, text: str) -> list[str]:
        """Split on line boundaries, with a small overlap so that a value cut
        at a boundary is seen whole at least once."""
        size = self.chunk_chars
        if len(text) <= size:
            return [text]
        overlap = min(1500, size // 8)
        out, cur = [], ""
        for line in text.splitlines(keepends=True):
            while len(line) > size:
                if cur:
                    out.append(cur)
                cur, line = line[:size], line[size:]
            if cur and len(cur) + len(line) > size:
                out.append(cur)
                tail = cur[-overlap:]
                nl = tail.find("\n")
                cur = (tail[nl + 1:] if nl >= 0 else tail) + line
            else:
                cur += line
        if cur.strip():
            out.append(cur)
        return out

    def _run(self, system, build_user, chunk, schema) -> list[dict]:
        try:
            return [self._ask(system, build_user(chunk), schema)]
        except ContextOverflow:
            if len(chunk) < 2000:
                return []
            mid = chunk.rfind("\n", 0, len(chunk) // 2) + 1 or len(chunk) // 2
            log("    LLM: context full, splitting chunk")
            return (self._run(system, build_user, chunk[:mid], schema)
                    + self._run(system, build_user, chunk[mid:], schema))

    @staticmethod
    def _entities(res: dict) -> list[tuple[str, str]]:
        return [(e["text"], e.get("type", "ALTRO")) for e in res.get("entities", [])
                if isinstance(e, dict) and e.get("text")]

    def detect(self, text: str, name: str, known: list[str], candidates: list[str]):
        """Returns (entities, rejected candidates, candidates shown)."""
        ents, rejected, shown = [], [], []
        parts = self.chunks(text)
        for i, chunk in enumerate(parts, 1):
            low = norm_key(chunk)
            k_in = sorted({k for k in known if norm_key(k) in low})[:400]
            c_in = sorted({c for c in candidates if norm_key(c) in low})[:200]
            shown += c_in

            def build(c, i=i, k_in=k_in, c_in=c_in):
                return (f"File: {name} (parte {i}/{len(parts)})\n\n"
                        "Dati già individuati, non serve ripeterli:\n"
                        f"{json.dumps(k_in, ensure_ascii=False) if k_in else 'nessuno'}\n\n"
                        "Candidati trovati da un sistema automatico, possono essere errori. "
                        "Metti in \"false_positives\" quelli che NON sono dati "
                        "identificativi (es. parole comuni):\n"
                        f"{json.dumps(c_in, ensure_ascii=False) if c_in else 'nessuno'}"
                        f"\n\nTESTO:\n<<<\n{c}\n>>>")

            t0 = time.time()
            for res in self._run(DETECT_SYSTEM, build, chunk, _schema(True)):
                ents += self._entities(res)
                rejected += [f for f in res.get("false_positives", [])
                             if isinstance(f, str) and f in c_in]
            log(f"    LLM detection {i}/{len(parts)} ({time.time() - t0:.0f}s)")
        return ents, rejected, shown

    def verify(self, text: str, name: str) -> list[tuple[str, str]]:
        ents = []
        parts = self.chunks(text)
        for i, chunk in enumerate(parts, 1):
            def build(c, i=i):
                return (f"File: {name} (parte {i}/{len(parts)})\n\n"
                        f"TESTO ANONIMIZZATO:\n<<<\n{c}\n>>>")
            t0 = time.time()
            for res in self._run(VERIFY_SYSTEM, build, chunk, _schema(False)):
                ents += self._entities(res)
            log(f"    LLM verification {i}/{len(parts)} ({time.time() - t0:.0f}s)")
        return ents
