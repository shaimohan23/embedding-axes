"""Prepare, price, and collect one Anthropic message batch of axis prompts.

No API key is stored here. ``AnthropicBatchClient`` reads ``ANTHROPIC_API_KEY``
at call time. Tests use ``FakeBatchClient``.

Pricing constants were taken from the Claude platform docs on 15 December 2026:
batches are half the standard token price, and prompt-cache multipliers stack
with that discount. Cache hits in a batch are best-effort.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Protocol

DEFAULT_MODEL = "claude-sonnet-5-5"
ANTHROPIC_VERSION = "2026-10-21"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages/batches"
AXES_PER_REQUEST_CHOICES = (1, 5, 10)
EXPECTED_NAME_OUTPUT_TOKENS = 60
EXPECTED_INTRUSION_OUTPUT_TOKENS = 40
CACHE_HIT_RATE_FOR_ESTIMATE = 0.70

# USD per million tokens. cache_hit_multiplier and cache_write_1h_multiplier
# apply to the base input price. The batch multiplier then applies to every
# term, including cache writes and cache hits.
MODEL_PRICES = {
    "claude-sonnet-5-5": {
        "base_input": 2.0,
        "base_output": 10.0,
        "batch_multiplier": 0.5,
        "cache_hit_multiplier": 0.05,
        "cache_write_1h_multiplier": 2.0,
        "min_cache_tokens": 512,
    }
}

NAMING_SYSTEM = """You name directions in a static word-embedding space. Each direction is a list of English words at its high end, most extreme first. You do not see the low end, scores, or any held-out words.

Reply with JSON only, no markdown fence. The object has one key, "axes". Each element is {"index": <the integer you were given>, "label": "<short noun phrase>", "description": "<one sentence>"}. Keep every index you were given, and do not add indices.

A label is a short name for the shared topic, not a list of the examples. Good labels look like "cooking", "criminal law", "ordinal numbers", or "naval and air forces". A description is one sentence saying what the words have in common. Do not mention that you are looking at an embedding, a vector, or a list.

Use "unclear" as the label, and "Unclear." as the description, when the words do not share a topic. A shared spelling, a shared prefix, or a pile of unrelated hyphenated compounds is unclear. Two coherent topics mixed in one list are unclear. A proper name next to an unrelated common noun does not make a topic.

Worked examples, none of which are axes you will be asked to name:

Words: saucepan, ladle, simmer, onion, broth, roast, thyme, skillet. Label: cooking. Description: Words for preparing food and the tools and ingredients used to cook it.
Words: felony, indictment, verdict, parole, prosecutor, acquittal. Label: criminal law. Description: Words for crimes, trials, and criminal punishment.
Words: fifty-third, twenty-eighth, ninety-first. Label: ordinal numbers. Description: Spelled-out ordinal numerals.
Words: photosynthesis, carburetor, sonnet, monsoon. Label: unclear. Description: Unclear.
Words: non-linear, pre-approved, co-author, re-elect. Label: unclear. Description: Unclear.
Words: bishop, rook, checkmate, castling, endgame. Label: chess. Description: Words for the game of chess and its pieces and moves.

If several axes are in the request, name each one from its own words only. Do not let one axis's words change another's label. Do not explain the JSON.

Prefer the ordinary English name of the topic over a rare word from the list. "Ships and navies" is a better label than the single ship name that happens to be first. If the list is mostly one topic and one or two words fall outside it, name the majority topic and do not mention the outliers in the label. If you cannot point to a majority, use unclear. Labels are lowercase noun phrases, without a period. Descriptions end with a period. Do not quote more than two of the input words in the description.
"""

INTRUSION_SYSTEM = """You take a word-intrusion test. Each item is five English words. Four were drawn from the high end of one embedding direction. One word was drawn from the low end of that same direction and does not belong. The five words are in a random order.

Reply with JSON only, no markdown fence. The object has one key, "axes". Each element is {"index": <the integer you were given>, "intruders": ["<the odd word>", ...]}. The intruders list has one word per item, in the order the items were shown. Copy the odd word exactly as it appears. Do not add commentary.

Choose the word that is topically unlike the other four. Ignore length, capitalization, and hyphenation unless the topic itself is a spelling pattern. If two words could be the intruder, pick the one that shares the least with the majority topic.

Worked examples:

Item: rook, bishop, saucepan, knight, pawn. The intruder is saucepan, because the other four are chess pieces.
Item: indictment, verdict, prosecutor, thyme, parole. The intruder is thyme, because the other four are criminal-law words.
Item: fifty-third, onion, twenty-eighth, ninety-first, twelfth. The intruder is onion, because the other four are ordinal numbers.
Item: simmer, ladle, broth, skillet, carburetor. The intruder is carburetor, because the other four are cooking words.

Chance, if you guess, is one in five. You will not be told whether an answer was right. If several axes are in the request, answer each from its own items only. Do not explain the JSON.

Judge topic, not form. A hyphenated word among unhyphenated words can still belong, and an unhyphenated word among hyphenated words can still belong. A word from the same sport, the same profession, or the same place belongs even if it is more specific than the others. A word from a different domain does not belong even if it is frequent English. If the majority is a set of place names, the intruder is the word that is not a place. If the majority is a set of numbers, the intruder is the word that is not a number. Return the word spelled exactly as it was shown, including hyphens and apostrophes. Do not return an index, a synonym, or an explanation.
"""


@dataclass(frozen=True)
class CostEstimate:
    """Token counts and USD amounts for one prepared batch."""

    model: str
    n_requests: int
    n_axes: int
    input_tokens: int
    expected_output_tokens: int
    max_output_tokens: int
    shared_tokens: int
    cacheable: bool
    usd_nocache_expected: float
    usd_nocache_at_max_output: float
    usd_cache70_expected: float
    axes_per_request: int


class BatchClient(Protocol):
    def create(self, requests: list[dict]) -> dict:
        """Submit ``[{"custom_id", "params"}]`` and return the batch object."""

    def retrieve(self, batch_id: str) -> dict:
        """Return the batch object, including ``processing_status``."""

    def results(self, batch_id: str) -> list[dict]:
        """Return one result object per request."""


class AnthropicBatchClient:
    """Message Batches API. The key is read from the environment when a call is made."""

    def __init__(
        self,
        api_key: str | None = None,
        api_key_env: str = "ANTHROPIC_API_KEY",
        version: str = ANTHROPIC_VERSION,
        timeout: int = 120,
    ) -> None:
        self.api_key = api_key
        self.api_key_env = api_key_env
        self.version = version
        self.timeout = timeout

    def create(self, requests: list[dict]) -> dict:
        return self._json("POST", ANTHROPIC_URL, {"requests": requests})

    def retrieve(self, batch_id: str) -> dict:
        return self._json("GET", f"{ANTHROPIC_URL}/{batch_id}")

    def results(self, batch_id: str) -> list[dict]:
        batch = self.retrieve(batch_id)
        url = batch.get("results_url") or f"{ANTHROPIC_URL}/{batch_id}/results"
        raw = self._bytes("GET", url)
        rows = []
        for line in raw.decode("utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def _key(self) -> str:
        key = self.api_key or os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(
                f"Set {self.api_key_env} to call Anthropic. No API key is hard-coded."
            )
        return key

    def _json(self, method: str, url: str, body: dict | None = None) -> dict:
        return json.loads(self._bytes(method, url, body).decode("utf-8"))

    def _bytes(self, method: str, url: str, body: dict | None = None) -> bytes:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "x-api-key": self._key(),
                "anthropic-version": self.version,
                "content-type": "application/json",
                "user-agent": "embaxes/0.1",
            },
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"Anthropic HTTP {exc.code}: {detail}") from None


class FakeBatchClient:
    """In-memory batch. ``texts`` maps custom_id to the model text that succeeded."""

    def __init__(self, texts: dict[str, str]) -> None:
        self.texts = texts
        self.created: list[list[dict]] = []
        self.batch_id = "msgbatch_fake"
        self.retrieves = 0

    def create(self, requests: list[dict]) -> dict:
        self.created.append(requests)
        self._requests = requests
        return {"id": self.batch_id, "processing_status": "in_progress", "results_url": None}

    def retrieve(self, batch_id: str) -> dict:
        self.retrieves += 1
        return {
            "id": batch_id,
            "processing_status": "ended",
            "results_url": "fake://results",
        }

    def results(self, batch_id: str) -> list[dict]:
        rows = []
        for request in self._requests:
            custom_id = request["custom_id"]
            rows.append(
                {
                    "custom_id": custom_id,
                    "result": {
                        "type": "succeeded",
                        "message": {
                            "content": [{"type": "text", "text": self.texts[custom_id]}]
                        },
                    },
                }
            )
        return rows


def estimate_tokens(text: str) -> int:
    """Rough token count. Anthropic's tokenizer is not bundled; this is len/4."""

    return max(1, (len(text) + 3) // 4)


def prices_for(model: str) -> dict:
    if model not in MODEL_PRICES:
        known = ", ".join(sorted(MODEL_PRICES))
        raise KeyError(f"No price table for {model}. Known models: {known}")
    return MODEL_PRICES[model]


def choose_axes_per_request(
    shared_tokens: int,
    per_axis_user_tokens: int,
    per_axis_output_tokens: int,
    n_axes: int,
    model: str = DEFAULT_MODEL,
) -> int:
    """Pack size in ``AXES_PER_REQUEST_CHOICES`` with the lowest no-cache batch cost.

    Output tokens scale with the number of axes either way, so a longer shared
    prefix favors larger packs when cache hits are not assumed. Ties pick the
    larger pack, which is fewer requests.
    """

    best_pack = AXES_PER_REQUEST_CHOICES[0]
    best_cost = None
    for pack in AXES_PER_REQUEST_CHOICES:
        cost = _nocache_cost(
            shared_tokens, per_axis_user_tokens, per_axis_output_tokens, n_axes, pack, model
        )
        if best_cost is None or cost < best_cost - 1e-12 or (
            abs(cost - best_cost) <= 1e-12 and pack > best_pack
        ):
            best_cost = cost
            best_pack = pack
    return best_pack


def _nocache_cost(shared, per_user, per_output, n_axes, pack, model) -> float:
    table = prices_for(model)
    n_requests = (n_axes + pack - 1) // pack
    input_tokens = n_requests * shared + n_axes * per_user
    output_tokens = n_axes * per_output
    batch = table["batch_multiplier"]
    return (
        input_tokens * table["base_input"] * batch
        + output_tokens * table["base_output"] * batch
    ) / 1_000_000


def build_requests(
    task: str,
    model_set: str,
    axes: list[dict],
    system: str,
    user_for_chunk: Callable[[list[dict]], str],
    answer_for_chunk: Callable[[list[dict]], dict] | None,
    axes_per_request: int,
    model: str,
    max_tokens_per_axis: int,
) -> list[dict]:
    """One JSONL-ready record per packed request. ``params`` is what the API sees."""

    if task not in {"name", "intrusion"}:
        raise ValueError("task must be name or intrusion")
    if axes_per_request < 1:
        raise ValueError("axes_per_request must be positive")
    tag = {"glove_k50": "g50", "glove_k200": "g200", "word2vec_k50": "w50", "fasttext_k50": "f50"}[
        model_set
    ]
    prefix = "n" if task == "name" else "i"
    records = []
    for start in range(0, len(axes), axes_per_request):
        chunk = axes[start : start + axes_per_request]
        first, last = int(chunk[0]["index"]), int(chunk[-1]["index"])
        custom_id = f"{prefix}-{tag}-{first:03d}" if first == last else f"{prefix}-{tag}-{first:03d}-{last:03d}"
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", custom_id):
            raise ValueError(f"bad custom_id {custom_id}")
        params = {
            "model": model,
            "max_tokens": max_tokens_per_axis * len(chunk),
            "temperature": 0,
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
            "system": system,
            "messages": [{"role": "user", "content": user_for_chunk(chunk)}],
        }
        record = {
            "custom_id": custom_id,
            "task": task,
            "model_set": model_set,
            "axes": [int(axis["index"]) for axis in chunk],
            "params": params,
        }
        if answer_for_chunk is not None:
            record["answer_key"] = answer_for_chunk(chunk)
        records.append(record)
    return records


def name_user(chunk: list[dict]) -> str:
    lines = [
        'Reply with JSON {"axes": [{"index": <int>, "label": "<short>", "description": "<one sentence>"}]}.'
    ]
    for axis in chunk:
        words = " ".join(axis["words"])
        lines.append(f"Axis {axis['index']}, high end, most extreme first: {words}")
    return "\n".join(lines)


def intrusion_user(chunk: list[dict]) -> str:
    lines = [
        'Reply with JSON {"axes": [{"index": <int>, "intruders": ["<odd word>", ...]}]}.'
    ]
    for axis in chunk:
        lines.append(f"Axis {axis['index']}")
        for number, item in enumerate(axis["items"], start=1):
            lines.append(f"Item {number}: {' '.join(item['words'])}")
    return "\n".join(lines)


def intrusion_answer(chunk: list[dict]) -> dict:
    return {
        str(axis["index"]): [item["intruder"] for item in axis["items"]]
        for axis in chunk
    }


def estimate_prepared(records: Iterable[dict], model: str | None = None) -> CostEstimate:
    """Cost of the requests as written. The no-cache figure is the planning number."""

    rows = list(records)
    if not rows:
        raise ValueError("no requests to estimate")
    model = model or rows[0]["params"]["model"]
    table = prices_for(model)
    input_tokens = 0
    expected_output = 0
    max_output = 0
    shared_seen: dict[str, list[dict]] = {}
    n_axes = 0
    packs = set()
    for row in rows:
        params = row["params"]
        system = params["system"]
        user = params["messages"][0]["content"]
        input_tokens += estimate_tokens(system) + estimate_tokens(user)
        n = len(row["axes"])
        n_axes += n
        packs.add(n)
        per = EXPECTED_NAME_OUTPUT_TOKENS if row["task"] == "name" else EXPECTED_INTRUSION_OUTPUT_TOKENS
        expected_output += per * n
        max_output += int(params["max_tokens"])
        shared_seen.setdefault(system, []).append(row)
    shared_tokens = sum(estimate_tokens(system) for system in shared_seen)
    batch = table["batch_multiplier"]
    usd_in = input_tokens * table["base_input"] * batch / 1_000_000
    usd_out = expected_output * table["base_output"] * batch / 1_000_000
    usd_out_max = max_output * table["base_output"] * batch / 1_000_000
    cacheable = all(estimate_tokens(system) >= table["min_cache_tokens"] for system in shared_seen)
    usd_cache = _cache70_usd(shared_seen, table) + usd_out
    pack = max(packs) if len(packs) == 1 else 0
    return CostEstimate(
        model=model,
        n_requests=len(rows),
        n_axes=n_axes,
        input_tokens=input_tokens,
        expected_output_tokens=expected_output,
        max_output_tokens=max_output,
        shared_tokens=shared_tokens,
        cacheable=cacheable,
        usd_nocache_expected=usd_in + usd_out,
        usd_nocache_at_max_output=usd_in + usd_out_max,
        usd_cache70_expected=usd_cache,
        axes_per_request=pack,
    )


def _cache70_usd(shared_seen: dict[str, list[dict]], table: dict) -> float:
    """Input cost if 70% of later copies of each system prompt are cache hits.

    The first request in each prompt group is a 1-hour cache write. User-message
    tokens are never cached. This is a planning range, not a measured hit rate.
    """

    batch = table["batch_multiplier"]
    write = table["base_input"] * table["cache_write_1h_multiplier"] * batch
    hit = table["base_input"] * table["cache_hit_multiplier"] * batch
    plain = table["base_input"] * batch
    total = 0.0
    rate = CACHE_HIT_RATE_FOR_ESTIMATE
    for system, rows in shared_seen.items():
        shared = estimate_tokens(system)
        total += shared * write / 1_000_000
        later = max(0, len(rows) - 1)
        total += shared * later * (rate * hit + (1 - rate) * plain) / 1_000_000
        for row in rows:
            user = estimate_tokens(row["params"]["messages"][0]["content"])
            total += user * plain / 1_000_000
    return total


def api_requests(records: Iterable[dict]) -> list[dict]:
    """The body field ``requests``. Answer keys stay out of this list."""

    sent = []
    for row in records:
        params = row["params"]
        if "answer_key" in params or "answer_key" in params.get("messages", [{}])[0].get("content", ""):
            raise ValueError(f"{row['custom_id']} would send an answer key")
        sent.append({"custom_id": row["custom_id"], "params": params})
    return sent


def result_text(result: dict) -> str:
    """Text of a succeeded batch result. Other result types raise."""

    outcome = result["result"]
    if outcome.get("type") != "succeeded":
        raise ValueError(outcome.get("type", "missing"))
    content = outcome["message"]["content"]
    if isinstance(content, str):
        return content
    parts = [block.get("text", "") for block in content if block.get("type", "text") == "text"]
    return "\n".join(parts)


def parse_json_object(text: str) -> dict:
    """Parse a JSON object, including one wrapped in a markdown fence."""

    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, flags=re.DOTALL)
    if fence:
        stripped = fence.group(1)
    start, end = stripped.find("{"), stripped.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("response did not contain a JSON object")
    parsed = json.loads(stripped[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("response JSON was not an object")
    return parsed


def parse_names(text: str, expected: list[int]) -> list[dict]:
    """Labels for ``expected``. Unparseable text becomes unclear for every index."""

    try:
        payload = parse_json_object(text)
        rows = payload["axes"] if "axes" in payload else [payload]
        by_index = {int(row["index"]): row for row in rows}
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return [_unclear(index) for index in expected]
    names = []
    for index in expected:
        row = by_index.get(index)
        if row is None:
            names.append(_unclear(index))
            continue
        label = str(row.get("label", "")).strip()
        description = str(row.get("description", "")).strip()
        if label.lower() == "unclear" or not label:
            names.append(_unclear(index))
            continue
        names.append(
            {
                "index": index,
                "label": label,
                "description": description or "Unclear.",
            }
        )
    return names


def parse_intruders(text: str, expected: dict[int, list[str]]) -> dict[int, list[str]]:
    """Model answers. A missing axis is an empty list, which scores as wrong."""

    try:
        payload = parse_json_object(text)
        rows = payload["axes"]
        by_index = {int(row["index"]): [str(word) for word in row["intruders"]] for row in rows}
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return {index: [] for index in expected}
    return {index: by_index.get(index, []) for index in expected}


def intrusion_accuracy(answers: dict[int, list[str]], keys: dict[int, list[str]]) -> dict:
    """Fraction of items whose answer matches the key. Chance for a 5-word item is 0.2."""

    correct = 0
    total = 0
    for index, key in keys.items():
        given = answers.get(index, [])
        for item, truth in enumerate(key):
            total += 1
            if item < len(given) and given[item] == truth:
                correct += 1
    return {
        "n_items": total,
        "n_correct": correct,
        "accuracy": None if total == 0 else correct / total,
        "chance": 0.2,
    }


def _unclear(index: int) -> dict:
    return {"index": index, "label": "unclear", "description": "Unclear."}


def response_path(cache_dir: Path, custom_id: str) -> Path:
    return Path(cache_dir) / "responses" / f"{custom_id}.json"


def succeeded_ids(cache_dir: Path) -> set[str]:
    folder = Path(cache_dir) / "responses"
    if not folder.is_dir():
        return set()
    done = set()
    for path in folder.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if payload.get("result", {}).get("type") == "succeeded":
            done.add(path.stem)
    return done


def submit_missing(client: BatchClient, records: list[dict], cache_dir: Path) -> dict:
    """Create a batch for requests that do not already have a succeeded response.

    A batch id already on disk is polled instead of creating a second batch.
    Errored and expired results are not treated as cached, so they can be resent.
    """

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    state_path = cache_dir / "batch.json"
    done = succeeded_ids(cache_dir)
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("batch_id") and state.get("processing_status") != "ended":
            current = client.retrieve(state["batch_id"])
            state["processing_status"] = current.get("processing_status")
            state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            if current.get("processing_status") != "ended":
                return {"action": "waiting", "batch_id": state["batch_id"], "n_submitted": 0}
            _store_results(client.results(state["batch_id"]), cache_dir)
            done = succeeded_ids(cache_dir)
    missing = [row for row in records if row["custom_id"] not in done]
    if not missing:
        return {"action": "complete", "batch_id": None, "n_submitted": 0}
    created = client.create(api_requests(missing))
    state = {
        "batch_id": created["id"],
        "processing_status": created.get("processing_status"),
        "custom_ids": [row["custom_id"] for row in missing],
    }
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return {"action": "submitted", "batch_id": created["id"], "n_submitted": len(missing)}


def collect(client: BatchClient, cache_dir: Path) -> dict:
    """Download results when the batch has ended and write one file per request."""

    cache_dir = Path(cache_dir)
    state_path = cache_dir / "batch.json"
    if not state_path.is_file():
        if succeeded_ids(cache_dir):
            return {"action": "cached", "processing_status": "ended"}
        raise RuntimeError("no batch has been submitted")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if not state.get("batch_id"):
        return {"action": "cached", "processing_status": "ended"}
    current = client.retrieve(state["batch_id"])
    status = current.get("processing_status")
    state["processing_status"] = status
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    if status != "ended":
        return {"action": "waiting", "processing_status": status, "batch_id": state["batch_id"]}
    _store_results(client.results(state["batch_id"]), cache_dir)
    return {"action": "collected", "processing_status": "ended", "batch_id": state["batch_id"]}


def _store_results(results: list[dict], cache_dir: Path) -> None:
    folder = Path(cache_dir) / "responses"
    folder.mkdir(parents=True, exist_ok=True)
    for result in results:
        custom_id = result["custom_id"]
        response_path(cache_dir, custom_id).write_text(
            json.dumps(result) + "\n", encoding="utf-8"
        )


def load_records(path: Path) -> list[dict]:
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def names_from_cache(records: list[dict], cache_dir: Path) -> dict[str, list[dict]]:
    """Parsed names keyed by model set. Raises if any naming request has no success."""

    missing = []
    grouped: dict[str, list[dict]] = {}
    for row in records:
        if row["task"] != "name":
            continue
        path = response_path(cache_dir, row["custom_id"])
        if not path.is_file():
            missing.append(row["custom_id"])
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        try:
            text = result_text(payload)
        except ValueError:
            missing.append(row["custom_id"])
            continue
        grouped.setdefault(row["model_set"], []).extend(parse_names(text, row["axes"]))
    if missing:
        raise RuntimeError("naming responses still missing: " + ", ".join(missing[:8]))
    for names in grouped.values():
        names.sort(key=lambda row: row["index"])
    return grouped


def intrusion_from_cache(records: list[dict], cache_dir: Path) -> dict[str, dict]:
    """Accuracy by model set. Missing responses count as unanswered items."""

    grouped: dict[str, dict] = {}
    for row in records:
        if row["task"] != "intrusion":
            continue
        keys = {int(index): words for index, words in row["answer_key"].items()}
        path = response_path(cache_dir, row["custom_id"])
        if not path.is_file():
            answers = {index: [] for index in keys}
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
            try:
                answers = parse_intruders(result_text(payload), keys)
            except ValueError:
                answers = {index: [] for index in keys}
        current = grouped.setdefault(row["model_set"], {"answers": {}, "keys": {}})
        current["answers"].update(answers)
        current["keys"].update(keys)
    return {
        model_set: intrusion_accuracy(payload["answers"], payload["keys"])
        for model_set, payload in grouped.items()
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
