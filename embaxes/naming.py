"""Extreme words on an axis, and a pluggable LLM namer.

No API key is stored in this module. ``OpenAIChatProvider`` reads the key from
the environment at call time and talks to any OpenAI-compatible chat endpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

SYSTEM_PROMPT = (
    "You name one direction in a word-embedding space. "
    "You will be given words at the high end of the direction and words at the low end. "
    "Reply with a single short English name of the contrast, in the form "
    "'<high end> vs <low end>'. Name the dimension, not a list of examples. "
    "If the two ends are not a coherent contrast, reply with exactly: unclear."
)


@dataclass(frozen=True)
class AxisExtremes:
    """Highest and lowest words on one component. Rank 0 is the most extreme."""

    index: int
    top: tuple[tuple[str, float], ...]
    bottom: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class NamedAxis:
    index: int
    name: str
    extremes: AxisExtremes


class NamingProvider(Protocol):
    def name_axis(self, top_words: Sequence[str], bottom_words: Sequence[str]) -> str:
        """Return a short English name. ``top_words`` are the high end."""


class FunctionProvider:
    """Call ``fn(top_words, bottom_words) -> str``. Use this for a local model."""

    def __init__(self, fn) -> None:
        self.fn = fn

    def name_axis(self, top_words: Sequence[str], bottom_words: Sequence[str]) -> str:
        name = self.fn(list(top_words), list(bottom_words))
        if not isinstance(name, str) or not name.strip():
            raise RuntimeError("naming function returned an empty name")
        return name.strip()


class OpenAIChatProvider:
    """Name an axis via an OpenAI-compatible ``/chat/completions`` endpoint.

    Parameters
    ----------
    model:
        Model name. Defaults to the ``EMBAXES_NAMING_MODEL`` environment
        variable, then to ``gpt-4o-mini``. The default is only a starting
        label for the endpoint; override it.
    api_key_env:
        Environment variable that holds the key. Default ``OPENAI_API_KEY``.
    base_url:
        Endpoint root, without a trailing slash. Defaults to
        ``OPENAI_BASE_URL`` or ``https://api.openai.com/v1``.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str | None = None,
        timeout: int = 60,
    ) -> None:
        self.model = model or os.environ.get("EMBAXES_NAMING_MODEL") or "gpt-4o-mini"
        self.api_key_env = api_key_env
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.timeout = timeout

    def name_axis(self, top_words: Sequence[str], bottom_words: Sequence[str]) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(
                f"Set {self.api_key_env} to name axes. No API key is hard-coded."
            )
        if not top_words or not bottom_words:
            raise ValueError("both poles need at least one word")
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user_prompt(top_words, bottom_words)},
            ],
        }
        body = json.dumps(payload).encode()
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "embaxes/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                parsed = json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Naming request failed with HTTP {exc.code}: {detail}") from None
        try:
            content = parsed["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError("Naming response did not contain a message") from None
        text = str(content).strip()
        if not text:
            raise RuntimeError("Naming response was empty")
        return text


def extreme_words(words: Sequence[str], projections: np.ndarray, k: int = 10) -> list[AxisExtremes]:
    """Top-k and bottom-k words for each column of ``projections``.

    ``projections`` is ``(n_words,)`` or ``(n_words, n_axes)``. Top is the
    highest projection, bottom is the lowest. Ties break toward the smaller
    row index.
    """

    if k < 1:
        raise ValueError("k must be positive")
    matrix = np.asarray(projections, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2:
        raise ValueError("projections must be 1d or 2d")
    if matrix.shape[0] != len(words):
        raise ValueError(f"{len(words)} words but projections has {matrix.shape[0]} rows")
    if matrix.shape[0] < 2 * k:
        raise ValueError(f"need at least {2 * k} words to take {k} from each pole")

    axes: list[AxisExtremes] = []
    for index in range(matrix.shape[1]):
        column = matrix[:, index]
        bottom_idx = np.argpartition(column, k - 1)[:k]
        bottom_idx = bottom_idx[np.lexsort((bottom_idx, column[bottom_idx]))]
        top_idx = np.argpartition(column, -k)[-k:]
        top_idx = top_idx[np.lexsort((top_idx, -column[top_idx]))]
        axes.append(
            AxisExtremes(
                index=index,
                top=tuple((words[i], float(column[i])) for i in top_idx),
                bottom=tuple((words[i], float(column[i])) for i in bottom_idx),
            )
        )
    return axes


def name_axes(extremes: Sequence[AxisExtremes], provider: NamingProvider) -> list[NamedAxis]:
    """Ask ``provider`` to name each axis from its extreme words, scores omitted."""

    named: list[NamedAxis] = []
    for axis in extremes:
        top = [word for word, _score in axis.top]
        bottom = [word for word, _score in axis.bottom]
        name = provider.name_axis(top, bottom).strip()
        if not name:
            raise RuntimeError(f"empty name for component {axis.index}")
        named.append(NamedAxis(index=axis.index, name=name, extremes=axis))
    return named


# Function words that should not move a label's average vector.
CONTENT_STOPWORDS = frozenset(
    {
        "a", "an", "the", "of", "and", "or", "to", "in", "on", "for", "with",
        "from", "by", "as", "at", "vs", "versus", "than", "that", "this", "these",
        "those", "is", "are", "was", "were", "be", "been", "being", "not", "no",
        "do", "does", "did", "their", "its", "into", "over", "under", "between",
        "among", "about", "it", "they", "them", "he", "she", "we", "you", "your",
        "his", "her", "our", "but", "if", "so", "such", "also", "very", "more",
        "most", "other", "another", "same", "when", "where", "which", "who",
        "whom", "what", "how", "there", "here", "then", "too", "can", "may",
        "will", "just", "only", "own", "per", "via",
    }
)

_CONTENT_TOKEN = re.compile(r"[a-z]+(?:['-][a-z]+)*")


def naming_word_blob(word_lists: list[list[str]]) -> str:
    """Stable text of naming-split top words, one axis per line, most extreme first."""

    return "\n".join(f"{index}\t{' '.join(words)}" for index, words in enumerate(word_lists))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_words(text: str) -> list[str]:
    """Content tokens in a label or description, in order.

    Lowercased. Stopwords and tokens shorter than 2 characters are dropped.
    Repeats are kept; the vector average drops them.
    """

    tokens = _CONTENT_TOKEN.findall(text.lower())
    return [token for token in tokens if len(token) >= 2 and token not in CONTENT_STOPWORDS]


def _user_prompt(top_words: Sequence[str], bottom_words: Sequence[str]) -> str:
    high = "\n".join(f"- {word}" for word in top_words)
    low = "\n".join(f"- {word}" for word in bottom_words)
    return (
        "High end, most extreme first:\n"
        f"{high}\n\n"
        "Low end, most extreme first:\n"
        f"{low}"
    )
