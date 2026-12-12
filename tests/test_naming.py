"""Extreme-word lists and the naming interface. No network."""

import numpy as np
import pytest

from embaxes.naming import FunctionProvider, OpenAIChatProvider, content_words, extreme_words, name_axes


def test_extreme_words_are_ordered_from_each_pole():
    words = ["a", "b", "c", "d", "e"]
    projections = np.array([[0.1], [3.0], [-2.0], [0.0], [1.0]])
    axes = extreme_words(words, projections, k=2)
    assert [word for word, _score in axes[0].top] == ["b", "e"]
    # Scores are b=3, e=1, a=0.1, d=0, c=-2, so the low pole is c then d.
    assert [word for word, _score in axes[0].bottom] == ["c", "d"]


def test_name_axes_uses_the_provider_and_not_the_scores():
    words = ["hot", "warm", "mild", "cool", "cold"]
    projections = np.arange(5, dtype=float).reshape(-1, 1)
    seen = {}

    def fake(top, bottom):
        seen["top"] = list(top)
        seen["bottom"] = list(bottom)
        return "hot vs cold"

    named = name_axes(extreme_words(words, projections, k=2), FunctionProvider(fake))
    assert named[0].name == "hot vs cold"
    assert seen["top"] == ["cold", "cool"]
    assert seen["bottom"] == ["hot", "warm"]


def test_content_words_drop_stopwords():
    assert content_words("The moral condemnation of cruelty.") == ["moral", "condemnation", "cruelty"]
    assert content_words("Unclear.") == ["unclear"]


def test_openai_provider_requires_an_env_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = OpenAIChatProvider()
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        provider.name_axis(["hot"], ["cold"])
