from datetime import date

from app.ingestion.loader import clean_text, is_single_ingredient, parse_date, parse_label

# A small fake openFDA record with the same shape as the real API's.
FAKE_ITEM = {
    "set_id": "abc-123",
    "version": "7",
    "effective_time": "20240115",
    "openfda": {"brand_name": ["GLUCOPHAGE"], "manufacturer_name": ["Example Pharma"]},
    "contraindications": ["4 CONTRAINDICATIONS <br/> Severe renal impairment.   Metabolic acidosis."],
    "boxed_warning": [""],
    "spl_unclassified_section": ["ignored"],
}


def test_clean_text_removes_html_and_spaces():
    assert clean_text("A <b>bold</b>   word") == "A bold word"


def test_clean_text_keeps_paragraphs():
    assert clean_text("one\n\n\n\ntwo") == "one\n\ntwo"


def test_parse_date():
    assert parse_date("20240115") == date(2024, 1, 15)
    assert parse_date("not a date") is None
    assert parse_date(None) is None


def test_parse_label_keeps_only_wanted_sections():
    label = parse_label(FAKE_ITEM, "Metformin ")
    assert label["generic_name"] == "metformin"
    assert label["brand_names"] == ["GLUCOPHAGE"]
    assert label["manufacturer"] == "Example Pharma"
    assert list(label["sections"]) == ["contraindications"]  # empty boxed_warning dropped
    assert "<br/>" not in label["sections"]["contraindications"]


def test_combination_medicines_are_detected():
    assert is_single_ingredient({"openfda": {"substance_name": ["METFORMIN HYDROCHLORIDE"]}})
    assert not is_single_ingredient({"openfda": {"substance_name": ["SITAGLIPTIN", "METFORMIN HYDROCHLORIDE"]}})
    assert is_single_ingredient({})  # unknown: keep it
