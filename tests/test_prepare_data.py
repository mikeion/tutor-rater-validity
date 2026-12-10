"""Tests for data/prepare_data.py.

The first group runs on a made-up conversation and needs no data. The second group checks the real
processed files and is skipped until `make data` has been run.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "data"))
from prepare_data import build_pairs, split_of  # noqa: E402

P = ROOT / "data" / "processed"


def labels(mi, ml, pg, ac):
    names = {2: "Yes", 1: "To some extent", 0: "No"}
    return {"Mistake_Identification": names[mi], "Mistake_Location": names[ml],
            "Providing_Guidance": names[pg], "Actionability": names[ac]}


TOY = {"c1": {"history": "Tutor: ... Student: 2 + 3 = 6", "responses": {
    "Expert": {"text": "Check your addition again.", "labels": labels(2, 2, 2, 2)},  # composite 8
    "GPT4": {"text": "Great job!", "labels": labels(0, 0, 0, 1)},                  # composite 1
    "Phi3": {"text": "Look at 2 + 3.", "labels": labels(2, 2, 1, 2)},               # composite 7
    "Copy": {"text": " Check your addition again. ", "labels": labels(0, 0, 0, 0)},  # same text as Expert
}}}


def test_pairs_point_from_higher_to_lower_rating():
    for r in build_pairs(TOY):
        assert r["score_chosen"] > r["score_rejected"]


def test_identical_texts_are_never_paired():
    assert not any({r["tutor_chosen"], r["tutor_rejected"]} == {"Expert", "Copy"} for r in build_pairs(TOY))


def test_composite_needs_a_gap_of_two():
    composite = {(r["tutor_chosen"], r["tutor_rejected"]) for r in build_pairs(TOY) if r["dimension"] == "composite"}
    # Expert (8) vs Phi3 (7) and GPT4 (1) vs Copy (0) differ by 1, so they are dropped.
    # Expert vs Copy has identical text, so it is dropped too.
    assert composite == {("Expert", "GPT4"), ("Phi3", "GPT4"), ("Phi3", "Copy")}


def test_ties_on_a_quality_are_dropped():
    # Expert and Phi3 both have Mistake_Identification = Yes.
    mi = {(r["tutor_chosen"], r["tutor_rejected"]) for r in build_pairs(TOY) if r["dimension"] == "Mistake_Identification"}
    assert ("Expert", "Phi3") not in mi and ("Phi3", "Expert") not in mi


def test_split_is_deterministic():
    assert split_of("429563766") == split_of("429563766")
    assert {split_of(str(i)) for i in range(200)} == {"train", "val", "test"}


needs_data = pytest.mark.skipif(not (P / "summary.json").exists(), reason="run `make data` first")


def read(name):
    return [json.loads(line) for line in open(P / name)]


@needs_data
def test_no_conversation_in_two_splits():
    seen = defaultdict(set)
    for s in ["train", "val", "test"]:
        for r in read(f"pairs_{s}.jsonl"):
            seen[r["conversation_id"]].add(s)
    assert all(len(v) == 1 for v in seen.values())


@needs_data
def test_chosen_scores_higher_on_real_data():
    for s in ["train", "val", "test"]:
        for r in read(f"pairs_{s}.jsonl"):
            assert r["score_chosen"] > r["score_rejected"]
            assert r["chosen"] != r["rejected"]


@needs_data
def test_label_direction_matches_raw_file():
    """Spot-check that 'chosen' really carries the better human label in the downloaded file."""
    order = {"Yes": 2, "To some extent": 1, "No": 0}
    raw = {c["conversation_id"]: c for c in json.load(open(ROOT / "data" / "raw" / "mrbench_v3_devset.json"))}
    checked = 0
    for r in read("pairs_train.jsonl"):
        if r["dimension"] == "composite" or r["conversation_id"] not in raw:
            continue
        resp = raw[r["conversation_id"]]["tutor_responses"]
        assert order[resp[r["tutor_chosen"]]["annotation"][r["dimension"]]] > \
               order[resp[r["tutor_rejected"]]["annotation"][r["dimension"]]]
        checked += 1
        if checked == 200:
            break
    assert checked == 200


@needs_data
def test_saved_results_line_up_with_the_test_pairs():
    """results/eval/validity_pairs.jsonl must describe exactly the pairs this code builds, in the same order."""
    test = read("pairs_test.jsonl")
    scored = [json.loads(line) for line in open(ROOT / "results" / "eval" / "validity_pairs.jsonl")]
    key = lambda r: (r["conversation_id"], r["dimension"], r["tutor_chosen"], r["tutor_rejected"])
    assert [key(r) for r in test] == [key(r) for r in scored]
