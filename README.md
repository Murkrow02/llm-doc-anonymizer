# llm-doc-anonymizer

Anonymize a folder of documents (PDF, Word, Excel, PowerPoint, e-mail, CSV,
text) **entirely on your machine** and get back a copy of every file in its
original format, with personal data replaced by consistent placeholders.

```
Gentile Mario Rossi, la contattiamo per la pratica PR-2024/00871.
Telefono: 333 123 4567 - IBAN IT60X0542811101000000123456
```
becomes
```
Gentile [PERSONA_1], la contattiamo per la pratica [CODICE_1].
Telefono: [TELEFONO_1] - [IBAN_1]
```

The same value gets the same placeholder in every file of a run, so documents
stay readable and cross-references survive (`[PERSONA_1]` is always the same
person).

Detection rules and LLM prompts are tuned for **Italian** documents (codice
fiscale, partita IVA, Italian addresses and titles); English names, e-mails,
phone numbers, IBANs and similar are covered as well.

## How it works

1. **Read** every file. Scanned PDF pages are OCRed first.
2. **Detect**, combining:
   - rules: e-mail, phone, IBAN, codice fiscale, partita IVA, card numbers,
     URL, IP, dates, addresses, postal codes, plates, company names with a
     legal form, names after titles (`Dott.`, `Sig.`) or form labels (`Nome:`),
     every value of CSV columns such as `Guest name` or `E-mail`;
   - an optional list of your own terms;
   - spaCy NER (optional), used only as *candidates*;
   - a local LLM through [Ollama](https://ollama.com), which reads each
     document in large overlapping chunks, confirms or rejects the NER
     candidates and finds what the rules missed. It only gets the text, and
     its answers are accepted only if they literally occur in the document.
3. **Write** an anonymized copy of every file. Values found in any file are
   replaced in all of them, including file names.
4. **Verify**: the LLM re-reads every output; anything still identifying is
   added and the files are rewritten (`--rounds`, default 2). A final
   deterministic check confirms that no known value is left in any output.

Nothing leaves the machine: the LLM is the local Ollama server.

## Supported formats

| Format | What is anonymized |
|---|---|
| `.pdf` | True redaction: text is removed from the file and a box with the placeholder is drawn in its place; layout is unchanged. Links, annotations, form fields, outline and metadata too. Scanned pages: OCR, then the image pixels under each value are blanked. |
| `.docx` `.docm` `.pptx` `.xlsx` `.xlsm` | Edited in place, formatting kept: body, tables, headers and footers, footnotes, comments, text boxes, tracked changes, hyperlinks, author and company metadata. |
| `.eml` | Headers (From, To, Cc, Subject...), text and HTML bodies, attachments in any supported format. Routing headers (Received, DKIM, Message-ID) are dropped; unsupported attachments (images...) are replaced by a note. |
| `.csv` `.tsv` | Cell by cell, columns preserved. |
| `.txt` `.md` `.json` `.xml` `.html` `.yaml` `.log` `.srt` | Plain text. |
| `.odt` `.rtf` `.epub` | Converted to `.docx` with pandoc, then as above. |

Other files (images, `.doc`, `.msg`...) are **not** copied to the output and
are listed in the report.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) with a model that supports structured output.
  Default: `gemma4:12b` (about 8 GB, runs on a 16 GB Mac). Any other model
  works with `--model`.
- Optional: `ocrmypdf` and Tesseract language data for scanned PDFs, `pandoc`
  for `.odt` `.rtf` `.epub`.

macOS:

```sh
brew install ollama ocrmypdf tesseract-lang pandoc
ollama serve &            # or open the Ollama app
ollama pull gemma4:12b
```

Debian / Ubuntu:

```sh
sudo apt install ocrmypdf tesseract-ocr-ita pandoc
curl -fsSL https://ollama.com/install.sh | sh
ollama pull gemma4:12b
```

## Install

```sh
git clone https://github.com/Murkrow02/llm-doc-anonymizer.git
cd llm-doc-anonymizer
python3 -m venv .venv
.venv/bin/pip install ".[ner]"
.venv/bin/python -m spacy download it_core_news_lg    # optional, NER
```

or, as a global command:

```sh
pipx install "llm-doc-anonymizer[ner] @ git+https://github.com/Murkrow02/llm-doc-anonymizer.git"
```

## Usage

```sh
llm-doc-anonymizer ~/Documents/to-share
```

Output, next to the input folder:

```
to-share_anon/            anonymized files: same names (anonymized), formats, subfolders
to-share_anon_review/
    report.md             per-file status, what was found, what to check by hand
    mapping.json          placeholder -> original values
    text/                 plain text of every anonymized file
```

> **`*_anon_review/` contains the original values.** Keep it private and do
> not pass it on with the anonymized files.

Exit code: `0` all files written and clean, `1` some files need attention (not
written or with residual values, see `report.md`), `2` error.

### Options

| Option | Default | |
|---|---|---|
| `-o, --output-dir` | `INPUT_anon` | output folder |
| `--terms FILE` | | values to always remove, one per line (client names, internal codes...) |
| `--skip-types DATA,URL` | | placeholder types to keep |
| `--mask-amounts` | off | also anonymize amounts of money |
| `--model` | `gemma4:12b` | Ollama model |
| `--host` | `http://localhost:11434` | Ollama URL |
| `--ctx` | `32768` | LLM context, tokens |
| `--chunk-tokens` | `8000` | text per LLM call; lower is more thorough and slower |
| `--rounds` | `2` | LLM verification rounds |
| `--think` | off | model reasoning (slower) |
| `--no-llm`, `--no-ner` | | rules only / no NER |
| `--no-ocr` | | skip OCR (scanned PDFs are then not written) |
| `--ocr-lang` | `ita+eng` | Tesseract languages |
| `--pdf-style label\|black` | `label` | white box with placeholder, or black bar |

Placeholder types: `PERSONA`, `ORGANIZZAZIONE`, `LUOGO`, `INDIRIZZO`, `CAP`,
`EMAIL`, `TELEFONO`, `CODICE_FISCALE`, `PARTITA_IVA`, `IBAN`, `CARTA`, `IP`,
`URL`, `TARGA`, `DOCUMENTO`, `DATA`, `CODICE`, `TERMINE`, `ALTRO`.

### Speed

Roughly 10-40 s per short document with `gemma4:12b` on Apple Silicon; long
documents and e-mails with many attachments take a few minutes each. Most of
the time is the LLM: `--rounds 1` or `--no-llm` are faster, with lower recall.

## Limitations

Automatic anonymization is never perfect. Before sharing, read `report.md`:

- **RESIDUAL VALUES** / **NOT WRITTEN** files need attention.
- OCRed PDFs: OCR can misread a name, which then cannot be found. Check them
  visually.
- Over-masking happens (a common word taken for a name); under-masking is rarer
  but possible, especially for indirect identifiers.
- Images inside documents (signatures, photos, logos) are not analyzed.

## Development

```sh
.venv/bin/pip install -e ".[dev,ner]"
.venv/bin/pytest
```

Tests use synthetic data and need neither Ollama nor spaCy models.

PyMuPDF is pinned below 2.0: version 2.2 shifts the text that follows a
redaction.

## License

MIT
