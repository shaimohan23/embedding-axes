"""Load human feature norms from local files.

These datasets are not downloaded. Several of them are supplementary files
behind a publisher page, or a click-through academic release, so this package
only reads a file the user has already saved. Do not commit the files.
``data/`` is gitignored.

Recognized formats are CSV or TSV with a header. If you have an Excel file,
export it to CSV first.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

NORM_SOURCES: dict[str, dict[str, str]] = {
    "brysbaert_concreteness": {
        "citation": "Brysbaert, Warriner, and Kuperman (2014), Behavior Research Methods",
        "paper": "https://doi.org/10.3758/s13428-013-0403-5",
        "download": (
            "Supplementary concreteness ratings linked from the paper. "
            "An earlier copy was hosted at http://crr.ugent.be/archives/1330"
        ),
        "loader": "load_brysbaert",
        "columns": "Word, Conc.M",
    },
    "warriner_vad": {
        "citation": "Warriner, Kuperman, and Brysbaert (2013), Behavior Research Methods",
        "paper": "https://doi.org/10.3758/s13428-012-0314-x",
        "download": (
            "Ratings file linked from the paper (valence, arousal, dominance). "
            "An earlier copy was hosted at http://crr.ugent.be/archives/1003"
        ),
        "loader": "load_warriner",
        "columns": "Word, V.Mean.Sum, A.Mean.Sum, D.Mean.Sum",
    },
    "lancaster_sensorimotor": {
        "citation": "Lynott, Connell, Brysbaert, Brand, and Carney (2020), Behavior Research Methods",
        "paper": "https://doi.org/10.3758/s13428-019-01316-z",
        "download": "https://osf.io/7emr6/",
        "loader": "load_lancaster",
        "columns": "Word plus perceptual *.mean columns (Auditory, Gustatory, Haptic, Interoceptive, Olfactory, Visual)",
    },
    "binder_features": {
        "citation": "Binder et al. (2016), Cognitive Neuropsychology",
        "paper": "https://doi.org/10.1080/02643294.2016.1147426",
        "download": "https://www.neuro.mcw.edu/index.php/resources/brain-based-semantic-representations/",
        "loader": "load_binder",
        "columns": "A word column plus one numeric column per feature. Export the MCW spreadsheet to CSV.",
    },
}


def load_brysbaert(path: Path | str) -> dict[str, float]:
    """Map word -> concreteness mean (``Conc.M``). First row wins on duplicates."""

    _fieldnames, rows = _read_table(path)
    word_col = _require(_fieldnames, ("Word", "word"), path)
    score_col = _require(_fieldnames, ("Conc.M", "Conc.Mean", "concreteness"), path)
    return _first_float_map(rows, word_col, score_col)


def load_warriner(path: Path | str) -> dict[str, dict[str, float]]:
    """Map word -> ``{"valence", "arousal", "dominance"}`` using the all-rater means."""

    fieldnames, rows = _read_table(path)
    word_col = _require(fieldnames, ("Word", "word"), path)
    columns = {
        "valence": _require(fieldnames, ("V.Mean.Sum", "Valence", "valence"), path),
        "arousal": _require(fieldnames, ("A.Mean.Sum", "Arousal", "arousal"), path),
        "dominance": _require(fieldnames, ("D.Mean.Sum", "Dominance", "dominance"), path),
    }
    table: dict[str, dict[str, float]] = {}
    for row in rows:
        word = (row.get(word_col) or "").strip()
        if not word or word in table:
            continue
        try:
            table[word] = {name: float(row[column]) for name, column in columns.items()}
        except (TypeError, ValueError):
            continue
    if not table:
        raise ValueError(f"{path} has no numeric Warriner rows")
    return table


def load_lancaster(path: Path | str) -> dict[str, dict[str, float]]:
    """Map word -> sensorimotor means.

    The six perceptual modalities are required. Action effectors are included
    when their columns exist. Column names may be ``Auditory.mean`` or ``Auditory``,
    and ``Foot_leg`` or ``Foot/leg``.
    """

    perceptual = {
        "auditory": ("Auditory.mean", "Auditory"),
        "gustatory": ("Gustatory.mean", "Gustatory"),
        "haptic": ("Haptic.mean", "Haptic"),
        "interoceptive": ("Interoceptive.mean", "Interoceptive"),
        "olfactory": ("Olfactory.mean", "Olfactory"),
        "visual": ("Visual.mean", "Visual"),
    }
    action = {
        "foot_leg": ("Foot_leg.mean", "Foot_leg", "Foot/leg.mean", "Foot/leg"),
        "hand_arm": ("Hand_arm.mean", "Hand_arm", "Hand/arm.mean", "Hand/arm"),
        "head": ("Head.mean", "Head"),
        "mouth": ("Mouth.mean", "Mouth"),
        "torso": ("Torso.mean", "Torso"),
    }
    fieldnames, rows = _read_table(path)
    word_col = _require(fieldnames, ("Word", "word"), path)
    columns: dict[str, str] = {}
    for name, aliases in perceptual.items():
        columns[name] = _require(fieldnames, aliases, path)
    for name, aliases in action.items():
        found = _find_column(fieldnames, aliases)
        if found is not None:
            columns[name] = found
    table: dict[str, dict[str, float]] = {}
    for row in rows:
        word = (row.get(word_col) or "").strip()
        if not word or word in table:
            continue
        try:
            table[word] = {name: float(row[column]) for name, column in columns.items()}
        except (TypeError, ValueError):
            continue
    if not table:
        raise ValueError(f"{path} has no numeric Lancaster rows")
    return table


def load_binder(path: Path | str, word_column: str = "word") -> dict[str, dict[str, float]]:
    """Load a word-by-feature CSV. Every numeric column other than the word column is a feature.

    The MCW release is a spreadsheet. Export it to CSV. The word column is matched
    case-insensitively; pass ``word_column`` if it is not ``Word``.
    """

    return load_word_feature_table(path, word_column=word_column)


def load_word_feature_table(path: Path | str, word_column: str = "word") -> dict[str, dict[str, float]]:
    """Generic word -> {feature: value} loader. Non-numeric columns are skipped."""

    fieldnames, rows = _read_table(path)
    word_col = _find_column(fieldnames, (word_column, "Word", "word", "concept", "Concept"))
    if word_col is None:
        raise ValueError(f"{path} has no word column among {list(fieldnames)}")
    feature_cols = []
    for name in fieldnames:
        if name == word_col:
            continue
        if _column_is_numeric(rows, name):
            feature_cols.append(name)
    if not feature_cols:
        raise ValueError(f"{path} has no numeric feature columns")
    table: dict[str, dict[str, float]] = {}
    for row in rows:
        word = (row.get(word_col) or "").strip()
        if not word or word in table:
            continue
        values: dict[str, float] = {}
        try:
            for name in feature_cols:
                values[name] = float(row[name])
        except (TypeError, ValueError):
            continue
        table[word] = values
    if not table:
        raise ValueError(f"{path} has no numeric feature rows")
    return table


def _read_table(path: Path | str) -> tuple[list[str], list[dict[str, str]]]:
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"{path} is empty")
    first = text.splitlines()[0]
    if path.suffix.lower() == ".csv":
        delimiter = ","
    elif "\t" in first:
        delimiter = "\t"
    elif ";" in first and "," not in first:
        delimiter = ";"
    else:
        delimiter = ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError(f"{path} has no header")
    fieldnames = list(reader.fieldnames)
    return fieldnames, list(reader)


def _find_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    lookup = {name.strip().lower(): name for name in fieldnames}
    for candidate in candidates:
        hit = lookup.get(candidate.strip().lower())
        if hit is not None:
            return hit
    return None


def _require(fieldnames: list[str], candidates: tuple[str, ...], path: Path | str) -> str:
    found = _find_column(fieldnames, candidates)
    if found is None:
        raise ValueError(
            f"{path} is missing one of {list(candidates)}. Header columns: {list(fieldnames)}"
        )
    return found


def _first_float_map(rows: list[dict[str, str]], word_col: str, score_col: str) -> dict[str, float]:
    table: dict[str, float] = {}
    for row in rows:
        word = (row.get(word_col) or "").strip()
        if not word or word in table:
            continue
        try:
            table[word] = float(row[score_col])
        except (TypeError, ValueError):
            continue
    if not table:
        raise ValueError("no numeric rows")
    return table


def _column_is_numeric(rows: list[dict[str, str]], name: str) -> bool:
    seen = 0
    for row in rows[:50]:
        raw = (row.get(name) or "").strip()
        if not raw:
            continue
        try:
            float(raw)
        except ValueError:
            return False
        seen += 1
    return seen > 0
