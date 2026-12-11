"""Regression tests for spreadsheet vocabulary normalization."""
import pytest
from app.recommendation.disease_knowledge import ALL_CLASSES, _best_match, _to_risk


@pytest.mark.parametrize("value,expected", [
    ("critical", "high"), (" HIGH ", "high"), ("low", "low"),
    ("moderate", "medium"), ("unexpected", "medium"), (None, "medium"),
])
def test_risk_normalization(value, expected):
    assert _to_risk(value) == expected


@pytest.mark.parametrize("alias,expected", [
    ("Actinic Carcinoma", ALL_CLASSES[1]),
    ("Urticarial Hives", "Urticaria Hives"),
])
def test_spreadsheet_class_aliases(alias, expected):
    assert _best_match(alias, ALL_CLASSES) == expected
