import pytest

from xuexue_bot.research import extract_keywords, extract_urls, keyword_overlap


def test_extract_keywords_filters_stopwords():
    kws = extract_keywords("Will the Federal Reserve cut interest rates before June 2027?")
    assert "Federal" in kws
    assert "Reserve" in kws
    assert "will" not in [k.lower() for k in kws]
    assert "the" not in [k.lower() for k in kws]


def test_keyword_overlap_scoring():
    terms = ["Federal", "Reserve", "interest", "rates"]
    assert keyword_overlap(terms, "Federal Reserve interest rates decision") == 1.0
    assert keyword_overlap(terms, "Completely unrelated sports match") == 0.0


def test_extract_urls_skips_metaculus():
    urls = extract_urls(
        "See https://www.metaculus.com/questions/123 and https://fred.stlouisfed.org/series/CPIAUCSL.",
        "Also check https://www.who.int/data.",
    )
    assert urls == [
        "https://fred.stlouisfed.org/series/CPIAUCSL",
        "https://www.who.int/data",
    ]
