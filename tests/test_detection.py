from llm_doc_anonymizer.detection import Registry, canon, csv_detect, place_compounds, regex_detect
from llm_doc_anonymizer.formats import TextFormat

TEXT = """Il sottoscritto: Mario Rossi, nato il 12/03/1980
Codice fiscale RSSMRA80C12H501U   P.IVA 01234567890
Residente in Via Giuseppe Garibaldi 12, 00100 Roma (RM)
Email: mario.rossi@example.com  Tel: +39 333 123 4567
IBAN IT60X0542811101000000123456
Tra Studio Ferraresi & Partners S.r.l. e la Dott.ssa Anna Bianchi.
Rossi accetta le condizioni."""


def anonymize(text, **kw):
    reg = Registry(**kw)
    regex_detect(text, reg)
    reg.finalize()
    return reg, reg.matcher.sub(text)


def test_regex_values_are_replaced():
    _, out = anonymize(TEXT)
    for leaked in ("Mario", "Rossi", "RSSMRA80C12H501U", "01234567890", "Garibaldi",
                   "mario.rossi@example.com", "333 123 4567", "IT60X054", "Ferraresi",
                   "Bianchi", "12/03/1980"):
        assert leaked not in out, leaked


def test_same_value_same_placeholder():
    reg, out = anonymize(TEXT)
    # "Mario Rossi" and the bare "Rossi" share one placeholder
    ph = reg.mapping()
    person = next(k for k, v in ph.items() if "Mario Rossi" in v)
    assert out.count(person) == 2


def test_canonical_forms():
    assert canon("Dott.ssa Anna Bianchi") == canon("anna bianchi.")
    assert canon("IBAN IT60X0542811101000000123456") == canon("IT60X0542811101000000123456")
    assert canon("+39 02 1234567") == canon("02 1234567")


def test_single_word_keeps_case():
    reg = Registry()
    reg.add("Simply", "ORGANIZZAZIONE", "llm")
    reg.finalize()
    assert reg.matcher.sub("Simply flat. You can simply leave.") == \
        "[ORGANIZZAZIONE_1] flat. You can simply leave."


def test_amounts_are_kept_by_default():
    reg = Registry()
    assert not reg.add("1.085,32 €", "ALTRO", "llm")
    assert Registry(keep_amounts=False).add("1.085,32 €", "ALTRO", "llm")


def test_ner_single_word_needs_confirmation():
    reg = Registry()
    reg.confirm_single = True
    reg.add("Corso", "LUOGO", "ner")
    reg.add("Giulia Verdi", "PERSONA", "ner")
    reg.finalize()
    assert reg.matcher.sub("Corso, Giulia Verdi") == "Corso, [PERSONA_1]"


def test_ner_rejection_is_a_majority_vote():
    reg = Registry()
    reg.add("Lucia Neri", "PERSONA", "ner")
    reg.vote_ner(["Lucia Neri", "Lucia Neri", "Lucia Neri"], ["Lucia Neri"])
    assert reg.is_active("Lucia Neri")
    reg.vote_ner([], ["Lucia Neri", "Lucia Neri"])
    assert not reg.is_active("Lucia Neri")


def test_place_compounds():
    reg = Registry()
    reg.add("Pisa", "LUOGO", "llm")
    place_compounds("Residente a Marina di Pisa, PI", reg)
    reg.finalize()
    assert "Marina" not in reg.matcher.sub("Residente a Marina di Pisa, PI")


def test_csv_columns_and_cells(tmp_path):
    src = tmp_path / "in.csv"
    src.write_text('"Order","Guest name","City"\r\n"1","Ada Lovelace, Jr","Pisa"\r\n',
                   encoding="utf-8")
    reg = Registry()
    csv_detect(src.read_text(), reg)
    reg.add("Pisa", "LUOGO", "llm")
    reg.finalize()
    dst = tmp_path / "out.csv"
    TextFormat().write(src, dst, reg.matcher, {})
    lines = dst.read_text().splitlines()
    assert lines[1] == '"1","[PERSONA_1]","[LUOGO_1]"'


def test_single_character_cjk_name():
    reg = Registry()
    assert reg.add("瑶", "PERSONA", "llm")
    assert not reg.add("A", "PERSONA", "llm")
    reg.finalize()
    assert reg.matcher.sub("l'ospite, 瑶, ha cancellato") == "l'ospite, [PERSONA_1], ha cancellato"
