"""Norm loaders on tiny local tables."""

import pytest

from embaxes.norms import NORM_SOURCES, load_brysbaert, load_lancaster, load_warriner, load_binder


def test_sources_are_documented_and_not_auto_download_urls_only():
    assert "load_brysbaert" == NORM_SOURCES["brysbaert_concreteness"]["loader"]
    assert "osf.io/7emr6" in NORM_SOURCES["lancaster_sensorimotor"]["download"]
    assert NORM_SOURCES["binder_features"]["paper"].startswith("https://")


def test_load_brysbaert(tmp_path):
    path = tmp_path / "conc.csv"
    path.write_text("Word,Conc.M,Conc.SD\napple,4.5,0.2\njustice,1.5,0.3\n", encoding="utf-8")
    table = load_brysbaert(path)
    assert table["apple"] == pytest.approx(4.5)
    assert table["justice"] == pytest.approx(1.5)


def test_load_warriner(tmp_path):
    path = tmp_path / "vad.csv"
    path.write_text(
        "Word,V.Mean.Sum,A.Mean.Sum,D.Mean.Sum\nhappy,7.1,5.0,6.2\n",
        encoding="utf-8",
    )
    table = load_warriner(path)
    assert table["happy"]["valence"] == pytest.approx(7.1)
    assert table["happy"]["arousal"] == pytest.approx(5.0)
    assert table["happy"]["dominance"] == pytest.approx(6.2)


def test_load_lancaster_perceptual_means(tmp_path):
    header = ",".join(
        [
            "Word",
            "Auditory.mean",
            "Gustatory.mean",
            "Haptic.mean",
            "Interoceptive.mean",
            "Olfactory.mean",
            "Visual.mean",
            "Mouth.mean",
        ]
    )
    path = tmp_path / "lancaster.csv"
    path.write_text(header + "\nmusic,4,0,1,0,0,2,1\n", encoding="utf-8")
    table = load_lancaster(path)
    assert table["music"]["auditory"] == pytest.approx(4)
    assert table["music"]["visual"] == pytest.approx(2)
    assert table["music"]["mouth"] == pytest.approx(1)


def test_load_binder_skips_non_numeric_columns(tmp_path):
    path = tmp_path / "binder.csv"
    path.write_text("Word,vision,sound,note\ndog,4,1,animal\nbell,1,5,object\n", encoding="utf-8")
    table = load_binder(path)
    assert table["dog"] == {"vision": pytest.approx(4), "sound": pytest.approx(1)}
    assert "note" not in table["bell"]
