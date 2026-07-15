from src.llm.validate_explanations import _direction_consistent, _mentions_feature


def test_mentions_feature_true_case():
    text = "Your cholesterol level appears to be a contributing factor."
    assert _mentions_feature(text, "heart", "chol") is True


def test_mentions_feature_false_case():
    text = "Your overall risk profile looks moderate."
    assert _mentions_feature(text, "heart", "chol") is False


def test_direction_consistent_matching_language():
    text = "Your glucose level increases your risk according to the model."
    assert _direction_consistent(text, "increases risk") is True


def test_direction_consistent_mismatched_language():
    # Claims "increases" language but the actual SHAP direction is "decreases risk".
    text = "Your chest pain type increases your risk according to the model."
    assert _direction_consistent(text, "decreases risk") is False


def test_direction_consistent_no_directional_language_returns_none():
    text = "The model considered several factors in this prediction."
    assert _direction_consistent(text, "increases risk") is None
