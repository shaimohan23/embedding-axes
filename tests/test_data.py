"""Loader tests on tiny files. No network."""

import zipfile

import numpy as np
import pytest

from embaxes.data import (
    GLOVE_6B_URLS,
    choose_zipf_min,
    ensure_glove_6b,
    is_plain_english_token,
    load_filtered_text_embeddings,
    load_selected_text_embeddings,
    load_selected_word2vec_binary,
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


def test_selected_text_keeps_requested_words_in_file_order(tmp_path):
    path = tmp_path / "toy.vec"
    path.write_text("4 2\ncat 1 0\ndog 0 1\nfish 1 1\nbird 0 0\n", encoding="utf-8")
    embeddings = load_selected_text_embeddings(path, {"bird", "cat"}, expected_dim=2)
    assert embeddings.words == ["cat", "bird"]
    assert np.allclose(embeddings.vectors[1], [0, 0])


def test_selected_word2vec_prefers_the_exact_token(tmp_path):
    path = tmp_path / "toy.bin"
    rows = [("Cat", [9, 9]), ("cat", [1, 0]), ("DOG", [0, 1]), ("missing", [3, 3])]
    with path.open("wb") as handle:
        handle.write(f"{len(rows)} 2\n".encode())
        for word, vector in rows:
            handle.write(word.encode() + b" ")
            handle.write(np.asarray(vector, dtype="<f4").tobytes())
    embeddings, stats = load_selected_word2vec_binary(path, {"cat", "dog", "absent"})
    assert embeddings.words == ["cat", "dog"]
    assert np.allclose(embeddings.vectors[0], [1, 0])
    assert np.allclose(embeddings.vectors[1], [0, 1])
    assert stats["n_exact"] == 1
    assert stats["n_casefold"] == 1
    assert stats["n_missing"] == 1


def test_plain_english_token_rejects_urls_numbers_and_short_tokens():
    assert is_plain_english_token("cat")
    assert is_plain_english_token("don't")
    assert is_plain_english_token("well-known")
    assert not is_plain_english_token("a")
    assert not is_plain_english_token("Cat")
    assert not is_plain_english_token("http://x.com")
    assert not is_plain_english_token("user@host.com")
    assert not is_plain_english_token("123")
    assert not is_plain_english_token("abc123")
    assert not is_plain_english_token("202-555-0100")
    assert not is_plain_english_token("-cat")


def test_filtered_loader_keeps_common_english_tokens(tmp_path):
    path = tmp_path / "tiny.txt"
    path.write_text(
        "\n".join(
            [
                "cat 1 0",
                "dog 0 1",
                "a 1 1",
                "Cat 0 0",
                "http://x.com 1 1",
                "123 0 1",
                "don't 1 0",
                "xx 0 1",
                "well-known 1 1",
                "user@host.com 0 1",
                "202-555-0100 1 0",
                "cat 9 9",
            ]
        ),
        encoding="utf-8",
    )
    frequencies = {"cat": 5.0, "dog": 4.0, "don't": 5.0, "well-known": 4.0, "xx": 1.0}

    def fake_zipf(word: str) -> float:
        return frequencies.get(word, 0.0)

    loaded = load_filtered_text_embeddings(path, expected_dim=2, zipf_floor=3.0, zipf_fn=fake_zipf)
    assert loaded.embeddings.words == ["cat", "dog", "don't", "well-known"]
    assert loaded.n_duplicate == 1
    assert np.allclose(loaded.embeddings.vectors[0], [1, 0])


def test_choose_zipf_min_prefers_the_floor_when_it_is_in_range():
    values = np.array([3.0] * 25 + [4.0] * 5)
    chosen, counts = choose_zipf_min(values, floor=3.0, low=20, high=40)
    assert chosen == 3.0
    assert counts[3.0] == 30


def test_choose_zipf_min_raises_the_floor_until_the_count_fits():
    values = np.array([3.0] * 50 + [4.0] * 10)
    chosen, counts = choose_zipf_min(values, floor=3.0, low=8, high=12, steps=(3.0, 4.0))
    assert chosen == 4.0
    assert counts[3.0] == 60
    assert counts[4.0] == 10


def test_ensure_glove_extracts_a_local_zip(tmp_path):
    zip_path = tmp_path / "glove.6B.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("glove.6B.50d.txt", "cat 1 2 3\n")
    extracted = ensure_glove_6b(dim=50, cache_dir=tmp_path)
    assert extracted.name == "glove.6B.50d.txt"
    assert extracted.read_text(encoding="utf-8").startswith("cat")
    again = ensure_glove_6b(dim=50, cache_dir=tmp_path)
    assert again == extracted
