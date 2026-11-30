import pytest
from qa.answer import NOT_FOUND, LocalAnswerer, validate_response

EVIDENCE = [{"text": "Revenue from operations was INR 100 crore for the year.", "page_number": 7, "company_name": "Example"}]


def test_quote_and_citation_are_tied_to_supplied_evidence():
    result = validate_response('{"source": 1, "quote": "Revenue from operations was INR 100 crore for the year."}', EVIDENCE)
    assert result["citation"]["page_number"] == 7
    assert result["answer"] == EVIDENCE[0]["text"]


@pytest.mark.parametrize("raw", ['{"source": 2, "quote": "Revenue from operations was INR 100 crore for the year."}',
                                  '{"source": 1, "quote": "Revenue from operations was INR 200 crore for the year."}',
                                  '{"source": null, "quote": ""}', 'not json'])
def test_rejects_unsupported_output(raw):
    assert validate_response(raw, EVIDENCE) is None


def test_empty_evidence_refuses_without_model():
    answerer = LocalAnswerer(model=object(), tokenizer=object())
    assert answerer.answer("revenue?", [])["answer"] == NOT_FOUND
