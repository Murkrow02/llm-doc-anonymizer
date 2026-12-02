from email.message import EmailMessage

import pymupdf
import pytest

from llm_doc_anonymizer.detection import Registry
from llm_doc_anonymizer.formats import Formats
from llm_doc_anonymizer.pipeline import Options, run


@pytest.fixture
def reg():
    r = Registry()
    for text, label in [("Mario Rossi", "PERSONA"), ("mario.rossi@example.com", "EMAIL"),
                        ("Studio Ferraresi & Partners S.r.l.", "ORGANIZZAZIONE"),
                        ("P.IVA 01234567890", "PARTITA_IVA")]:
        r.add(text, label, "regex", strip=False)
    r.finalize()
    return r


def test_docx_keeps_formatting(tmp_path, reg):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.sections[0].header.paragraphs[0].text = "Studio Ferraresi & Partners S.r.l."
    p = d.add_paragraph("Gentile ")
    p.add_run("Ma").bold = True
    p.add_run("rio Rossi").italic = True
    p.add_run(", grazie.")
    d.core_properties.author = "Mario Rossi"
    src, dst = tmp_path / "in.docx", tmp_path / "out.docx"
    d.save(src)

    Formats().ooxml.write(src, dst, reg.matcher, {})
    out = docx.Document(dst)
    runs = out.paragraphs[0].runs
    assert "".join(r.text for r in runs) == "Gentile [PERSONA_1], grazie."
    assert runs[1].text == "[PERSONA_1]" and runs[1].bold
    assert out.sections[0].header.paragraphs[0].text == "[ORGANIZZAZIONE_1]"
    assert out.core_properties.author == ""


def test_pdf_redaction_removes_text_and_keeps_layout(tmp_path, reg):
    line = "Tra Studio Ferraresi & Partners S.r.l., P.IVA 01234567890, con sede in"
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 80), line, fontsize=10)
    src, dst = tmp_path / "in.pdf", tmp_path / "out.pdf"
    doc.save(src)
    before = {w[4]: w[0] for w in pymupdf.open(src)[0].get_text("words")}

    Formats().pdf.write(src, dst, reg.matcher, {})
    page = pymupdf.open(dst)[0]
    text = page.get_text()
    assert "Ferraresi" not in text and "01234567890" not in text
    assert "[ORGANIZZAZIONE_1]" in text and "[PARTITA_IVA_1]" in text
    after = {w[4]: w[0] for w in page.get_text("words")}
    assert abs(after["con"] - before["con"]) < 0.5  # following text did not move


def test_eml_headers_body_attachment(tmp_path, reg):
    m = EmailMessage()
    m["From"] = "Mario Rossi <mario.rossi@example.com>"
    m["To"] = "someone@example.org"
    m["Subject"] = "Contratto Mario Rossi"
    m["Message-ID"] = "<abc@mail.example.com>"
    m["Received"] = "from mail.example.com (192.0.2.1)"
    m.set_content("Saluti, Mario Rossi")
    m.add_alternative("<p>Saluti, Mario Rossi, <b>Studio</b> Ferraresi &amp; Partners S.r.l.</p>",
                      subtype="html")
    m.add_attachment(b"\x89PNG", maintype="image", subtype="png", filename="firma.png")
    src, dst = tmp_path / "in.eml", tmp_path / "out.eml"
    src.write_bytes(bytes(m))

    stats = Formats().eml.write(src, dst, reg.matcher, {})
    raw = dst.read_text(errors="replace")
    for leaked in ("Mario", "Rossi", "Ferraresi", "mario.rossi@example.com", "192.0.2.1",
                   "abc@mail"):
        assert leaked not in raw, leaked
    assert '"[PERSONA_1]" <email_1@anonymized.invalid>' in raw
    assert stats["attachments_removed"] == ["firma.png"]
    assert stats["html_simplified"] == 1  # "<b>Studio</b> Ferraresi..." is split by a tag


def test_pipeline_without_llm(tmp_path):
    src = tmp_path / "docs"
    src.mkdir()
    (src / "Appunti Mario Rossi.txt").write_text(
        "Chiamare il Sig. Mario Rossi al 333 123 4567.\n", encoding="utf-8")
    (src / "foto.jpg").write_bytes(b"\xff\xd8")
    attention = run(src, Options(use_llm=False, use_ner=False))

    out = tmp_path / "docs_anon"
    files = [p.name for p in out.iterdir()]
    assert files == ["Appunti [PERSONA_1].txt"]  # name anonymized, jpg not copied
    assert (out / files[0]).read_text() == "Chiamare il Sig. [PERSONA_1] al [TELEFONO_1].\n"
    assert (tmp_path / "docs_anon_review" / "report.md").exists()
    assert attention == 1  # the unsupported jpg
