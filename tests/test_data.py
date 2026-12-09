"""Loader tests on tiny files. No network."""

import zipfile

import numpy as np
import pytest

from embaxes.data import (
    GLOVE_6B_URLS,
    ensure_glove_6b,
    load_text_embeddings,
    load_word2vec_binary,
)


def test_official_glove_url_is_first():
    assert "nlp.stanford.edu" in GLOVE_6B_URLS[0]
    assert len(GLOVE_6B_URLS) >= 2


def test_text_loader_skips_header_and_honors_cap(tmp_path):
    path = tmp_path / "toy.vec"
    path.write_text("3 2\ncat 1 0\ndog 0 1\nfish 1 1\n", encoding="utf-8")
    embeddings = load_text_embeddings(path, vocab_cap=2)
    assert embeddings.words == ["cat", "dog"]
    assert embeddings.vectors.shape == (2, 2)
    assert embeddings.vectors.dtype == np.float32
    assert np.allclose(embeddings.vectors[1], [0, 1])


def test_glove_style_line_allows_a_space_in_the_word(tmp_path):
    path = tmp_path / "toy.txt"
    path.write_text("new york 0.5 0.25\ndog 0.1 0.2\n", encoding="utf-8")
    embeddings = load_text_embeddings(path, expected_dim=2)
    assert embeddings.words == ["new york", "dog"]
    assert np.allclose(embeddings.vectors[0], [0.5, 0.25])


def test_vocab_cap_larger_than_the_file_raises(tmp_path):
    path = tmp_path / "toy.txt"
    path.write_text("cat 1 0\ndog 0 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="vocab_cap"):
        load_text_embeddings(path, vocab_cap=5)


def test_word2vec_binary_roundtrip(tmp_path):
    path = tmp_path / "toy.bin"
    words = ["cat", "dog"]
    vectors = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    with path.open("wb") as handle:
        handle.write(b"2 3\n")
        for word, vector in zip(words, vectors):
            handle.write(word.encode() + b" ")
            handle.write(np.asarray(vector, dtype="<f4").tobytes())
    embeddings = load_word2vec_binary(path, vocab_cap=1)
    assert embeddings.words == ["cat"]
    assert embeddings.vectors.shape == (1, 3)
    assert np.allclose(embeddings.vectors[0], [1, 2, 3])


def test_ensure_glove_extracts_a_local_zip(tmp_path):
    zip_path = tmp_path / "glove.6B.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("glove.6B.50d.txt", "cat 1 2 3\n")
    extracted = ensure_glove_6b(dim=50, cache_dir=tmp_path)
    assert extracted.name == "glove.6B.50d.txt"
    assert extracted.read_text(encoding="utf-8").startswith("cat")
    again = ensure_glove_6b(dim=50, cache_dir=tmp_path)
    assert again == extracted
