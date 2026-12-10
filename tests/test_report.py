"""Tests for eval/report.py.

The first group uses made-up pairs with answers worked out by hand. The second group needs `make data` and checks
that the local report reproduces, exactly, the numbers the GPU stages saved.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "train")]
from report import (build, human_vs_llm_group, load, longer_message_correct, picks_longer,  # noqa: E402
                    quality_report)


def row(cid, chosen, rejected, tc="GPT4", tr="Phi3", rm=1.0, judge=1.0, guess=1.0, sc=2, sr=0, dim="composite"):
    return {"conversation_id": cid, "dimension": dim, "chosen": chosen, "rejected": rejected, "tutor_chosen": tc,
            "tutor_rejected": tr, "score_chosen": sc, "score_rejected": sr, "reward_model": rm, "judge": judge,
            "which_tutor": guess}


def test_longer_message_correct():
    assert longer_message_correct(row("a", "a b c", "a")) == 1.0
    assert longer_message_correct(row("a", "a", "a b")) == 0.0
    assert longer_message_correct(row("a", "a b", "c d")) == 0.5


def test_picks_longer_skips_equal_lengths_and_flips_when_chosen_is_shorter():
    rows = [row("a", "one two three", "one", judge=1.0),   # chosen longer, judge picked it: picked longer
            row("b", "one", "one two three", judge=1.0),   # chosen shorter, judge picked it: picked shorter
            row("c", "one", "one two three", judge=0.0),   # chosen shorter, judge picked the other: picked longer
            row("d", "x y", "p q", judge=1.0)]             # equal length: left out
    assert picks_longer(rows, "judge")["mean"] == 2 / 3
    assert picks_longer(rows, None)["mean"] == 1 / 3     # people chose the longer message in a only


def test_human_vs_llm_group():
    assert human_vs_llm_group(row("a", "short", "much longer reply", tc="Expert", tr="GPT4")) == \
        "people preferred human, human message shorter"
    assert human_vs_llm_group(row("a", "much longer reply", "short", tc="GPT4", tr="Novice")) == \
        "people preferred LLM, human message shorter"
    assert human_vs_llm_group(row("a", "same len", "two words", tc="GPT4", tr="Expert")) == \
        "people preferred LLM, human message as long or longer"
    assert human_vs_llm_group(row("a", "x", "y", tc="GPT4", tr="Phi3")) is None
    assert human_vs_llm_group(row("a", "x", "y", tc="Expert", tr="Novice")) is None


def test_guess_wrong_and_by_gap_subsets():
    rows = [row("a", "x", "y z", rm=1.0, guess=0.0, sc=2, sr=1),
            row("a", "x", "y z", rm=0.0, guess=0.0, sc=2, sr=0),
            row("b", "x", "y z", rm=1.0, guess=1.0, sc=1, sr=0),
            row("c", "x", "y z", rm=0.0, guess=0.5, sc=2, sr=0)]  # a tie for the guess: in neither subset
    q = quality_report(rows)
    assert q["guess_wrong"]["reward_model"]["mean"] == 0.5 and q["guess_wrong"]["reward_model"]["n_pairs"] == 2
    assert q["guess_right"]["reward_model"]["mean"] == 1.0 and q["guess_right"]["reward_model"]["n_pairs"] == 1
    assert q["by_gap"]["1"]["reward_model"]["mean"] == 1.0 and q["by_gap"]["1"]["reward_model"]["n_pairs"] == 2
    assert q["by_gap"]["2"]["reward_model"]["mean"] == 0.0 and q["by_gap"]["2"]["reward_model"]["n_pairs"] == 2


needs_data = pytest.mark.skipif(not (ROOT / "data" / "processed" / "summary.json").exists(),
                                reason="run `make data` first")


@pytest.fixture(scope="module")
def report():
    return build(load())


@needs_data
def test_report_reproduces_the_saved_gpu_results(report):
    """Recomputing from the per-pair file gives exactly the numbers the GPU stages saved, intervals included."""
    validity = json.loads((ROOT / "results" / "eval" / "validity.json").read_text())
    extra = json.loads((ROOT / "results" / "eval" / "validity_extra.json").read_text())
    for d, saved in validity.items():
        q = report[d]
        assert q["agreement"]["reward_model"] == saved["reward_model"]
        assert q["agreement"]["judge"] == saved["judge"]
        for gap, v in saved["reward_model_by_gap"].items():
            assert q["by_gap"][gap]["reward_model"]["mean"] == v["acc"]
            assert q["by_gap"][gap]["reward_model"]["n_pairs"] == v["n"]
        assert q["agreement"]["which_tutor"] == extra["tutor_prior_baseline"][d]
        assert q["agreement"]["longer_message"] == extra["length_baseline"][d]
        diff = {k: v for k, v in q["differences"]["reward_model_minus_judge"].items()
                if k not in ("p_two_sided", "p_bh")}
        assert diff == extra["by_dimension"][d]["rm_minus_judge"]
        assert q["by_tutor"]["reward_model"] == extra["by_dimension"][d]["rm_by_tutor"]
        assert q["by_tutor"]["judge"] == extra["by_dimension"][d]["judge_by_tutor"]


@needs_data
def test_saved_report_is_current(report):
    """results/eval/report.json is what this code produces now."""
    saved = json.loads((ROOT / "results" / "eval" / "report.json").read_text())
    assert saved == json.loads(json.dumps(report))


@needs_data
def test_load_refuses_a_misaligned_results_file(tmp_path):
    lines = (ROOT / "results" / "eval" / "validity_pairs.jsonl").read_text().splitlines()
    shuffled = tmp_path / "validity_pairs.jsonl"
    shuffled.write_text("\n".join(lines[1:] + lines[:1]) + "\n")
    with pytest.raises(SystemExit):
        load(shuffled)
