"""Download and load static word embeddings.

GloVe 6B, the Google News word2vec binary, and fastText wiki-news are
frequency-sorted in their public releases. ``vocab_cap`` keeps the first N
rows, which on those files is the N most frequent tokens. Nothing is dropped
after that: punctuation and function words stay.

Files are cached under ``data/``, which is gitignored. Pretrained vectors are
not part of this package and keep their upstream licenses.
"""

from __future__ import annotations

import gzip
import re
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Official Stanford release. About 862 MB. Contains 50d, 100d, 200d, and 300d.
GLOVE_6B_URL = "https://nlp.stanford.edu/data/glove.6B.zip"
# Same zip, used when the Stanford host cannot be reached.
GLOVE_6B_MIRROR_URL = "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip"
GLOVE_6B_URLS = (GLOVE_6B_URL, GLOVE_6B_MIRROR_URL)
GLOVE_6B_DIMS = (50, 100, 200, 300)

# gensim redistribution of the Google News skip-gram binary. About 1.7 GB gzipped.
WORD2VEC_GOOGLE_NEWS_URL = (
    "https://github.com/piskvorky/gensim-data/releases/download/"
    "word2vec-google-news-300/word2vec-google-news-300.gz"
)

# English wiki-news vectors, text format, 1M words, 300d. About 650 MB zip.
# The Common Crawl fastText file is larger and is not fetched by this helper.
FASTTEXT_WIKI_NEWS_URL = (
    "https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip"
)

_USER_AGENT = "embaxes/0.1"


@dataclass
class Embeddings:
    """A vocabulary and its matrix.

    ``vectors`` has shape ``(n_words, dim)`` and dtype float32. Row ``i`` is
    ``words[i]``.
    """

    words: list[str]
    vectors: np.ndarray
    source: str

    def __post_init__(self) -> None:
        self.vectors = np.asarray(self.vectors)
        if self.vectors.ndim != 2:
            raise ValueError("vectors must have shape (n_words, dim)")
        if self.vectors.shape[0] != len(self.words):
            raise ValueError(
                f"{len(self.words)} words but vectors has {self.vectors.shape[0]} rows"
            )

    def __len__(self) -> int:
        return len(self.words)

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])


def download(url: str, dest: Path, timeout: int = 180) -> None:
    """Stream ``url`` to ``dest``. A failed download leaves no final file."""

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    if partial.exists():
        partial.unlink()
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    read = 0
    reported = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, open(partial, "wb") as handle:
            total = int(response.headers.get("Content-Length") or 0)
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)
                read += len(chunk)
                if read - reported >= 50 * (1 << 20):
                    if total:
                        print(
                            f"download {dest.name}: {read // (1 << 20)} / {total // (1 << 20)} MiB",
                            file=sys.stderr,
                            flush=True,
                        )
                    else:
                        print(
                            f"download {dest.name}: {read // (1 << 20)} MiB",
                            file=sys.stderr,
                            flush=True,
                        )
                    reported = read
    except Exception:
        if partial.exists():
            partial.unlink()
        raise
    if read == 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"download of {url} was empty")
    partial.replace(dest)


def download_first(urls: tuple[str, ...], dest: Path) -> str:
    """Try each URL until one succeeds. Returns the URL that was used."""

    errors: list[str] = []
    for url in urls:
        try:
            print(f"fetching {url}", file=sys.stderr, flush=True)
            download(url, dest)
            return url
        except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            if Path(dest).exists():
                Path(dest).unlink()
    raise RuntimeError("All download URLs failed:\n" + "\n".join(errors))


def ensure_glove_6b(dim: int = 300, cache_dir: Path | str = "data") -> Path:
    """Return the path of ``glove.6B.{dim}d.txt``, downloading the zip if needed.

    The zip is cached at ``{cache_dir}/glove.6B.zip``. The text file is extracted
    to ``{cache_dir}/glove/``. Only the requested dimensionality is unpacked.
    """

    if dim not in GLOVE_6B_DIMS:
        raise ValueError(f"GloVe 6B provides dimensions {GLOVE_6B_DIMS}, got {dim}")
    cache = Path(cache_dir)
    dest = cache / "glove" / f"glove.6B.{dim}d.txt"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    zip_path = cache / "glove.6B.zip"
    if not zip_path.is_file():
        download_first(GLOVE_6B_URLS, zip_path)
    _extract_named_member(zip_path, f"glove.6B.{dim}d.txt", dest)
    return dest


def ensure_word2vec_google_news(cache_dir: Path | str = "data") -> Path:
    """Download the Google News word2vec binary into ``{cache_dir}/word2vec/``.

    The gzip is about 1.7 GB and the decompressed binary is larger. This is not
    called by the GloVe script.
    """

    cache = Path(cache_dir)
    dest = cache / "word2vec" / "GoogleNews-vectors-negative300.bin"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    gz_path = cache / "word2vec-google-news-300.gz"
    if not gz_path.is_file():
        download(WORD2VEC_GOOGLE_NEWS_URL, gz_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    with gzip.open(gz_path, "rb") as src, open(partial, "wb") as out:
        shutil.copyfileobj(src, out, length=1 << 20)
    partial.replace(dest)
    return dest


def ensure_fasttext_wiki_news(cache_dir: Path | str = "data") -> Path:
    """Download fastText wiki-news 300d vectors as a ``.vec`` text file.

    The zip is about 650 MB. Subword ``.bin`` models are not read by this package.
    """

    cache = Path(cache_dir)
    dest = cache / "fasttext" / "wiki-news-300d-1M.vec"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    zip_path = cache / "wiki-news-300d-1M.vec.zip"
    if not zip_path.is_file():
        download(FASTTEXT_WIKI_NEWS_URL, zip_path)
    _extract_named_member(zip_path, "wiki-news-300d-1M.vec", dest)
    return dest


def load_embeddings(
    path: Path | str,
    vocab_cap: int | None = None,
    fmt: str | None = None,
) -> Embeddings:
    """Load a text or word2vec-binary file.

    ``fmt`` is ``"text"`` or ``"word2vec-binary"``. When omitted, ``.bin`` paths
    are binary and everything else is text. GloVe has no header. fastText ``.vec``
    and word2vec text files start with ``count dim``.
    """

    path = Path(path)
    if fmt is None:
        fmt = "word2vec-binary" if path.name.endswith(".bin") or path.name.endswith(".bin.gz") else "text"
    if fmt == "word2vec-binary":
        return load_word2vec_binary(path, vocab_cap=vocab_cap)
    if fmt == "text":
        return load_text_embeddings(path, vocab_cap=vocab_cap)
    raise ValueError(f"unknown embedding format {fmt!r}")


def load_text_embeddings(
    path: Path | str,
    vocab_cap: int | None = None,
    expected_dim: int | None = None,
    source: str | None = None,
) -> Embeddings:
    """Load GloVe-style or fastText ``.vec`` text into a matrix.

    Stops after ``vocab_cap`` vectors. Raises if the file ends before that.
    A word may contain spaces: the last ``dim`` fields are the vector.
    """

    path = Path(path)
    if vocab_cap is not None and vocab_cap < 1:
        raise ValueError("vocab_cap must be positive")
    words: list[str] = []
    rows: list[np.ndarray] = []
    dim = expected_dim
    with _open_text(path) as handle:
        for line_no, line in enumerate(handle, 1):
            parts = line.split()
            if not parts:
                continue
            if not words and _is_count_header(parts):
                header_dim = int(parts[1])
                if dim is not None and header_dim != dim:
                    raise ValueError(f"{path}: header says dim {header_dim}, expected {dim}")
                dim = header_dim
                continue
            try:
                if dim is None:
                    word, vec = _parse_inferred(parts)
                    dim = int(vec.shape[0])
                else:
                    word, vec = _parse_vector_line(parts, dim)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from None
            words.append(word)
            rows.append(vec)
            if vocab_cap is not None and len(words) >= vocab_cap:
                break
    if not words:
        raise ValueError(f"no vectors in {path}")
    if vocab_cap is not None and len(words) < vocab_cap:
        raise ValueError(f"{path} contains {len(words)} vectors, fewer than vocab_cap={vocab_cap}")
    vectors = np.vstack(rows)
    return Embeddings(words=words, vectors=vectors, source=source or str(path))


def load_word2vec_binary(path: Path | str, vocab_cap: int | None = None, source: str | None = None) -> Embeddings:
    """Load the word2vec C binary format (optionally gzipped).

    Floats are little-endian float32, as written by the original word2vec tool.
    Reading stops after ``vocab_cap`` vectors. Google News is frequency-sorted,
    so the cap is the most frequent tokens.
    """

    path = Path(path)
    if vocab_cap is not None and vocab_cap < 1:
        raise ValueError("vocab_cap must be positive")
    opener = gzip.open if path.suffix == ".gz" else open
    words: list[str] = []
    rows: list[np.ndarray] = []
    with opener(path, "rb") as handle:
        header = handle.readline().decode("utf-8", errors="replace").split()
        if len(header) != 2:
            raise ValueError(f"{path}: expected a 'count dim' header")
        vocab_size, dim = int(header[0]), int(header[1])
        limit = vocab_size if vocab_cap is None else min(vocab_cap, vocab_size)
        for index in range(vocab_size):
            word = _read_binary_word(handle)
            raw = handle.read(dim * 4)
            if len(raw) != dim * 4:
                raise ValueError(f"{path}: truncated vector for {word!r} at row {index}")
            if index < limit:
                words.append(word)
                rows.append(np.frombuffer(raw, dtype="<f4").copy())
            elif vocab_cap is not None:
                break
    if vocab_cap is not None and len(words) < vocab_cap:
        raise ValueError(f"{path} contains {len(words)} vectors, fewer than vocab_cap={vocab_cap}")
    if not words:
        raise ValueError(f"no vectors in {path}")
    return Embeddings(words=words, vectors=np.vstack(rows), source=source or str(path))


def load_selected_text_embeddings(
    path: Path | str,
    wanted: set[str],
    expected_dim: int,
    source: str | None = None,
) -> Embeddings:
    """Keep the first exact token match for each word in ``wanted``.

    File order is preserved. A count header is skipped. Scanning stops once
    every requested word has been seen.
    """

    if expected_dim < 1:
        raise ValueError("expected_dim must be positive")
    if not wanted:
        raise ValueError("wanted must be non-empty")
    path = Path(path)
    words: list[str] = []
    rows: list[np.ndarray] = []
    remaining = set(wanted)
    header_checked = False
    with _open_text(path) as handle:
        for line in handle:
            if not line.strip():
                continue
            word, sep, rest = line.partition(" ")
            if sep == "":
                continue
            if not header_checked:
                header_checked = True
                if _is_count_header(line.split()):
                    continue
            if word not in remaining:
                continue
            vec = np.fromstring(rest, sep=" ", dtype=np.float32)
            if vec.shape[0] != expected_dim:
                raise ValueError(f"{path}: {word!r} does not have {expected_dim} floats")
            remaining.remove(word)
            words.append(word)
            rows.append(vec)
            if not remaining:
                break
    if not words:
        raise ValueError(f"none of the requested words are in {path}")
    return Embeddings(words=words, vectors=np.vstack(rows), source=source or str(path))


def load_selected_word2vec_binary(
    path: Path | str,
    wanted: set[str],
    source: str | None = None,
) -> tuple[Embeddings, dict[str, int]]:
    """Keep requested words from a word2vec binary, exact token first.

    If the lowercase token never occurs, the first other token whose
    ``str.lower()`` equals it is kept. The report counts exact hits, case
    fallbacks, and words that were absent. Underscore phrases are not rewritten.
    """

    if not wanted:
        raise ValueError("wanted must be non-empty")
    path = Path(path)
    exact: dict[str, np.ndarray] = {}
    fallback: dict[str, np.ndarray] = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        header = handle.readline().decode("utf-8", errors="replace").split()
        if len(header) != 2:
            raise ValueError(f"{path}: expected a 'count dim' header")
        vocab_size, dim = int(header[0]), int(header[1])
        for index in range(vocab_size):
            word = _read_binary_word(handle)
            raw = handle.read(dim * 4)
            if len(raw) != dim * 4:
                raise ValueError(f"{path}: truncated vector for {word!r} at row {index}")
            if len(exact) == len(wanted):
                break
            if word in wanted and word not in exact:
                exact[word] = np.frombuffer(raw, dtype="<f4").copy()
                continue
            lowered = word.lower()
            if lowered in wanted and lowered not in exact and lowered not in fallback:
                fallback[lowered] = np.frombuffer(raw, dtype="<f4").copy()
            if index and index % 500_000 == 0:
                print(
                    f"scanned {index} word2vec rows, exact {len(exact)}, fallback {len(fallback)}",
                    file=sys.stderr,
                    flush=True,
                )
    ordered_words = sorted(set(exact) | (set(fallback) & set(wanted)))
    ordered_rows = []
    n_casefold = 0
    for word in ordered_words:
        if word in exact:
            ordered_rows.append(exact[word])
        else:
            ordered_rows.append(fallback[word])
            n_casefold += 1
    if not ordered_words:
        raise ValueError(f"none of the requested words are in {path}")
    stats = {
        "n_exact": len(exact),
        "n_casefold": n_casefold,
        "n_missing": len(wanted) - len(ordered_words),
        "n_found": len(ordered_words),
    }
    embeddings = Embeddings(
        words=ordered_words,
        vectors=np.vstack(ordered_rows),
        source=source or str(path),
    )
    return embeddings, stats


def _extract_named_member(zip_path: Path, name: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        matches = [info for info in archive.namelist() if Path(info).name == name and not info.endswith("/")]
        if len(matches) != 1:
            raise RuntimeError(f"{zip_path} should contain exactly one {name}; found {matches}")
        partial = dest.with_name(dest.name + ".partial")
        with archive.open(matches[0]) as src, open(partial, "wb") as out:
            shutil.copyfileobj(src, out, length=1 << 20)
    partial.replace(dest)


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def _is_count_header(parts: list[str]) -> bool:
    return len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit()


def _parse_vector_line(parts: list[str], dim: int) -> tuple[str, np.ndarray]:
    if len(parts) < dim + 1:
        raise ValueError(f"expected at least {dim + 1} fields, got {len(parts)}")
    values = parts[-dim:]
    vec = np.fromstring(" ".join(values), sep=" ", dtype=np.float32)
    if vec.shape[0] != dim:
        raise ValueError(f"could not parse {dim} floats")
    word = " ".join(parts[:-dim])
    if word == "":
        raise ValueError("empty word")
    return word, vec


def _parse_inferred(parts: list[str]) -> tuple[str, np.ndarray]:
    index = len(parts) - 1
    while index >= 0:
        try:
            float(parts[index])
        except ValueError:
            break
        index -= 1
    if index < 0:
        if len(parts) < 2:
            raise ValueError("line has no vector")
        return _parse_vector_line(parts, len(parts) - 1)
    n_float = len(parts) - (index + 1)
    if n_float < 1:
        raise ValueError("no float fields")
    return _parse_vector_line(parts, n_float)


# Lowercase ASCII words. An internal apostrophe or hyphen is allowed (don't, well-known).
_ENGLISH_TOKEN = re.compile(r"^[a-z]+(?:['-][a-z]+)*$")


@dataclass(frozen=True)
class EnglishLoad:
    """Tokens that survived the shape filter at or above the loader's zipf floor."""

    embeddings: Embeddings
    zipf: np.ndarray
    n_lines: int
    n_token_rejected: int
    n_zipf_rejected: int
    n_duplicate: int
    n_bad_vector: int
    zipf_floor: float


def is_plain_english_token(token: str) -> bool:
    """True for a lowercase ASCII word of length at least 2.

    Digits, URLs, emails, phone numbers, and uppercase tokens fail this.
    ``don't`` and ``well-known`` pass. The token is not lowercased here:
    GloVe already has a separate lowercase row for ordinary words.
    """

    if len(token) < 2 or token != token.lower():
        return False
    return _ENGLISH_TOKEN.fullmatch(token) is not None


def normalize_token(token: str) -> str:
    """Map curly apostrophes and unicode hyphens onto ASCII."""

    return (
        token.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u2010", "-")
        .replace("\u2011", "-")
    )


def load_filtered_text_embeddings(
    path: Path | str,
    expected_dim: int,
    zipf_floor: float = 3.0,
    zipf_fn=None,
    source: str | None = None,
) -> EnglishLoad:
    """Load a GloVe-style file, keeping plain English tokens at or above ``zipf_floor``.

    The first whitespace-separated field is the token. Vectors are parsed only
    for tokens that pass the shape filter and the frequency floor, so rejected
    rows are not stored. The first copy of a repeated token wins.

    ``zipf_fn`` defaults to ``wordfreq.zipf_frequency(word, "en")``. Pass a
    function to test without that dependency. Zipf 3 is about one occurrence
    per million tokens.
    """

    if expected_dim < 1:
        raise ValueError("expected_dim must be positive")
    if zipf_fn is None:
        from wordfreq import zipf_frequency

        def zipf_fn(word: str) -> float:
            return float(zipf_frequency(word, "en"))

    path = Path(path)
    words: list[str] = []
    rows: list[np.ndarray] = []
    zipf_values: list[float] = []
    seen: set[str] = set()
    n_lines = 0
    n_token_rejected = 0
    n_zipf_rejected = 0
    n_duplicate = 0
    n_bad_vector = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            n_lines += 1
            if n_lines % 100_000 == 0:
                print(f"scanned {n_lines} lines, kept {len(words)}", file=sys.stderr, flush=True)
            raw, sep, rest = line.partition(" ")
            if sep == "":
                n_bad_vector += 1
                continue
            token = normalize_token(raw.strip())
            if not is_plain_english_token(token):
                n_token_rejected += 1
                continue
            if token in seen:
                n_duplicate += 1
                continue
            frequency = float(zipf_fn(token))
            if frequency < zipf_floor:
                n_zipf_rejected += 1
                continue
            vector = np.fromstring(rest, sep=" ", dtype=np.float32)
            if vector.shape[0] != expected_dim:
                n_bad_vector += 1
                continue
            seen.add(token)
            words.append(token)
            rows.append(vector)
            zipf_values.append(frequency)
    if not words:
        raise ValueError(f"no English tokens at zipf >= {zipf_floor} in {path}")
    embeddings = Embeddings(
        words=words,
        vectors=np.vstack(rows),
        source=source or f"{path}|en-zipf>={zipf_floor}",
    )
    return EnglishLoad(
        embeddings=embeddings,
        zipf=np.asarray(zipf_values, dtype=np.float64),
        n_lines=n_lines,
        n_token_rejected=n_token_rejected,
        n_zipf_rejected=n_zipf_rejected,
        n_duplicate=n_duplicate,
        n_bad_vector=n_bad_vector,
        zipf_floor=zipf_floor,
    )


def choose_zipf_min(
    zipf_values,
    floor: float = 3.0,
    low: int = 20_000,
    high: int = 40_000,
    steps: tuple[float, ...] = (3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5),
) -> tuple[float, dict[float, int]]:
    """Pick a zipf cutoff at or above ``floor`` whose count falls in ``[low, high]``.

    The smallest such cutoff wins, so a floor that is already inside the range
    is kept. If none are inside the range, the cutoff closest to the middle
    of the range is used.
    """

    if low > high:
        raise ValueError("low cannot exceed high")
    values = np.asarray(zipf_values, dtype=np.float64)
    counts = {float(step): int(np.sum(values >= step)) for step in steps if step + 1e-9 >= floor}
    if not counts:
        raise ValueError("no zipf steps at or above the floor")
    for step in sorted(counts):
        if low <= counts[step] <= high:
            return step, counts
    target = (low + high) / 2
    chosen = min(counts, key=lambda step: (abs(counts[step] - target), step))
    return chosen, counts


def take_zipf_at_least(embeddings: Embeddings, zipf, zipf_min: float) -> tuple[Embeddings, np.ndarray]:
    """Drop rows whose zipf value is below ``zipf_min``. Order is preserved."""

    scores = np.asarray(zipf, dtype=np.float64)
    if scores.shape != (len(embeddings),):
        raise ValueError("zipf must have one value per word")
    keep = scores >= zipf_min
    words = [word for word, flag in zip(embeddings.words, keep) if flag]
    if not words:
        raise ValueError(f"no words at zipf >= {zipf_min}")
    kept_vectors = np.asarray(embeddings.vectors)[keep]
    return (
        Embeddings(words=words, vectors=kept_vectors, source=embeddings.source),
        scores[keep],
    )


def _read_binary_word(handle) -> str:
    chars = bytearray()
    while True:
        char = handle.read(1)
        if char == b"":
            raise ValueError("truncated word2vec file while reading a word")
        if char == b" ":
            break
        if char != b"\n":
            chars.extend(char)
    return chars.decode("utf-8", errors="replace")
