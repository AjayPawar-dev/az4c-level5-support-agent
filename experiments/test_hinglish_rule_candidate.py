"""Separate prototype checks; these do not alter or patch the production agent."""
import re


# Candidate narrow phrase for the observed Hinglish order-details request.
HINGLISH_DETAILS_CANDIDATE = re.compile(
    r"\border\b.{0,16}\bki\s+details?\s+(?:dikhao|batao|dikhaye)\b",
    re.IGNORECASE,
)


def test_candidate_recognizes_observed_hinglish_details_request():
    assert HINGLISH_DETAILS_CANDIDATE.search("BL-12345 order ki details dikhao.")


def test_candidate_recognizes_reasonable_hinglish_variants():
    assert HINGLISH_DETAILS_CANDIDATE.search("Order BL-12345 ki details batao")
    assert HINGLISH_DETAILS_CANDIDATE.search("BL-12345 order ki detail dikhaye")


def test_candidate_does_not_match_tracking_or_refund_phrases():
    assert not HINGLISH_DETAILS_CANDIDATE.search("Mera order BL-12345 kaha tak pahucha?")
    assert not HINGLISH_DETAILS_CANDIDATE.search("BL-12345 ka paisa wapas karo")
