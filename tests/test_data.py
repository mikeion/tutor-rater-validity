import json
from collections import defaultdict
from pathlib import Path

import pytest

P = Path(__file__).parent.parent / "data" / "processed"
pytestmark = pytest.mark.skipif(not (P / "summary.json").exists(), reason="run data/prepare_data.py first")


def read(name):
    return [json.loads(line) for line in open(P / name)]


def test_no_conversation_in_two_splits():
    seen = defaultdict(set)
    for s in ["train", "val", "test"]:
        for r in read(f"pairs_{s}.jsonl"):
            seen[r["conversation_id"]].add(s)
    assert all(len(v) == 1 for v in seen.values())


def test_chosen_scores_higher():
    for s in ["train", "val", "test"]:
        for r in read(f"pairs_{s}.jsonl"):
            assert r["score_chosen"] > r["score_rejected"]
            assert r["chosen"] != r["rejected"]


def test_label_direction_matches_source():
    """Spot-check that 'chosen' really carries the better gold label in the raw file."""
    order = {"Yes": 2, "To some extent": 1, "No": 0}
    raw = {c["conversation_id"]: c for c in json.load(open(P.parent / "raw" / "mrbench_v3_devset.json"))}
    checked = 0
    for r in read("pairs_train.jsonl"):
        if r["dimension"] == "composite" or r["conversation_id"] not in raw:
            continue
        resp = raw[r["conversation_id"]]["tutor_responses"]
        lc = order[resp[r["tutor_chosen"]]["annotation"][r["dimension"]]]
        lr = order[resp[r["tutor_rejected"]]["annotation"][r["dimension"]]]
        assert lc > lr
        checked += 1
        if checked == 200:
            break
    assert checked > 0


def test_sft_excludes_mrbench_problems():
    histories = [r["prompt"][1]["content"] for s in ["train", "val", "test"] for r in read(f"pairs_{s}.jsonl")]
    for r in read("sft_train.jsonl")[:300]:
        opening = r["prompt"][1]["content"].split("\n")[0]
        question = opening.split("The question is: ", 1)[1][:80]
        assert not any(question in h for h in histories)
