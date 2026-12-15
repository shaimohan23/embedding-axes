"""The naming batch can be prepared, priced, and collected without an API key."""

import importlib.util
import json
from pathlib import Path

import numpy as np

from embaxes.llm_batch import (
    NAMING_SYSTEM,
    FakeBatchClient,
    api_requests,
    build_requests,
    choose_axes_per_request,
    collect,
    estimate_prepared,
    estimate_tokens,
    intrusion_accuracy,
    intrusion_answer,
    intrusion_user,
    name_user,
    names_from_cache,
    parse_names,
    submit_missing,
)


def test_system_prompts_are_long_enough_to_cache():
    assert estimate_tokens(NAMING_SYSTEM) >= 512
    from embaxes.llm_batch import INTRUSION_SYSTEM

    assert estimate_tokens(INTRUSION_SYSTEM) >= 512


def test_larger_packs_are_cheaper_when_the_instructions_are_shared():
    pack = choose_axes_per_request(700, 80, 60, n_axes=350)
    assert pack == 10


def test_answer_keys_are_not_sent_to_the_api():
    axes = [
        {
            "index": 3,
            "items": [
                {"words": ["rook", "pawn", "soup", "bishop", "knight"], "intruder": "soup"},
            ],
        }
    ]
    records = build_requests(
        "intrusion",
        "glove_k50",
        axes,
        "system " * 40,
        intrusion_user,
        intrusion_answer,
        axes_per_request=1,
        model="claude-sonnet-5-5",
        max_tokens_per_axis=80,
    )
    sent = api_requests(records)
    assert "answer_key" not in sent[0]
    assert "answer_key" not in json.dumps(sent[0]["params"])
    assert records[0]["answer_key"]["3"] == ["soup"]
    assert intrusion_accuracy({3: ["soup"]}, {3: ["soup"]})["accuracy"] == 1.0
    assert intrusion_accuracy({3: ["rook"]}, {3: ["soup"]})["accuracy"] == 0.0


def test_unparseable_names_become_unclear_and_fences_are_accepted():
    assert parse_names("not json", [0])[0]["label"] == "unclear"
    parsed = parse_names(
        '```json\n{"axes": [{"index": 1, "label": "Cooking", "description": "Food."}]}\n```',
        [1],
    )
    assert parsed[0]["label"] == "Cooking"


def test_a_fake_batch_is_not_submitted_twice(tmp_path):
    axes = [
        {"index": 0, "words": ["salt", "broth"]},
        {"index": 1, "words": ["felony", "verdict"]},
    ]
    records = build_requests(
        "name",
        "glove_k50",
        axes,
        "instructions",
        name_user,
        None,
        axes_per_request=2,
        model="claude-sonnet-5-5",
        max_tokens_per_axis=200,
    )
    text = json.dumps(
        {
            "axes": [
                {"index": 0, "label": "cooking", "description": "Food."},
                {"index": 1, "label": "criminal law", "description": "Courts."},
            ]
        }
    )
    client = FakeBatchClient({records[0]["custom_id"]: text})
    first = submit_missing(client, records, tmp_path)
    assert first["action"] == "submitted"
    assert len(client.created) == 1
    assert collect(client, tmp_path)["action"] == "collected"
    second = submit_missing(client, records, tmp_path)
    assert second["action"] == "complete"
    assert len(client.created) == 1
    names = names_from_cache(records, tmp_path)
    assert [row["label"] for row in names["glove_k50"]] == ["cooking", "criminal law"]
    estimate = estimate_prepared(records)
    assert estimate.n_requests == 1
    assert estimate.usd_nocache_expected > 0


def test_finish_writes_names_before_the_scorer_runs(tmp_path):
    module = _script()
    axes = [{"index": 0, "words": ["salt", "broth"]}]
    records = build_requests(
        "name",
        "glove_k50",
        axes,
        "instructions",
        name_user,
        None,
        1,
        "claude-sonnet-5-5",
        200,
    )
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
    words = {
        "model": "claude-sonnet-5-5",
        "sets": {
            "glove_k50": {
                "k": 1,
                "sha256": "abc",
                "axes": [{"index": 0, "words": ["salt", "broth"]}],
            }
        },
    }
    lists = tmp_path / "lists.json"
    lists.write_text(json.dumps(words), encoding="utf-8")
    module.PROMPTS = prompts
    module.WORD_LISTS = lists
    module.CACHE = tmp_path / "cache"
    module.ROOT = tmp_path
    text = json.dumps({"axes": [{"index": 0, "label": "cooking", "description": "Food."}]})
    client = FakeBatchClient({records[0]["custom_id"]: text})
    submit_missing(client, records, module.CACHE)
    seen = {}

    def scorer(intrusion):
        written = json.loads((tmp_path / "docs" / "llm_names_glove_k50.json").read_text())
        seen["label"] = written["axes"][0]["label"]
        seen["before_score"] = written["written_before_scoring"]
        return {"intrusion": intrusion, "sets": {"glove_k50": {"n_named_description_pass": 1, "n_axes": 1}}}

    assert module.finish(client=client, scorer=scorer) == 0
    assert seen == {"label": "cooking", "before_score": True}
    assert (tmp_path / "data" / "results" / "llm_scores.svg").is_file()


def test_prepared_prompt_file_matches_the_committed_glove_lists():
    root = Path(__file__).resolve().parents[1]
    prompts = root / "data" / "results" / "llm_prompts.jsonl"
    lists = json.loads((root / "data" / "results" / "llm_naming_words.json").read_text())
    assert prompts.is_file()
    records = [json.loads(line) for line in prompts.read_text().splitlines() if line.strip()]
    sent = api_requests(records)
    assert all("answer_key" not in row for row in sent)
    for key, doc in (
        ("glove_k50", root / "docs" / "k50_naming_words.json"),
        ("glove_k200", root / "docs" / "kstar_naming_words.json"),
    ):
        committed = [axis["words"] for axis in json.loads(doc.read_text())["axes"]]
        saved = [axis["words"] for axis in lists["sets"][key]["axes"]]
        assert saved == committed
    named = [row for row in records if row["task"] == "name"]
    assert {row["model_set"] for row in named} == {
        "glove_k50",
        "glove_k200",
        "word2vec_k50",
        "fasttext_k50",
    }
    assert sum(len(row["axes"]) for row in named) == 350


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "llm_name_batch.py"
    spec = importlib.util.spec_from_file_location("llm_name_batch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
