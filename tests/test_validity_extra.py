import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
from validity_extra import (accuracy_by_tutor, length_baseline, paired_difference, spearman,  # noqa: E402
                            tutor_prior_baseline, within_conversation_spearman)


def pair(cid, chosen, rejected, dim="composite", tc="GPT4", tr="Phi3"):
    return {"conversation_id": cid, "dimension": dim, "chosen": chosen, "rejected": rejected,
            "tutor_chosen": tc, "tutor_rejected": tr}


def test_length_baseline_counts_longer_ties_half():
    pairs = [pair("a", "one two three", "one"), pair("a", "one", "one two"), pair("b", "x y", "p q")]
    r = length_baseline(pairs)["composite"]
    assert r["mean"] == (1 + 0 + 0.5) / 3
    assert r["n_clusters"] == 2


def test_tutor_prior_baseline_uses_training_win_rates():
    train = [pair("t1", "", "", tc="GPT4", tr="Phi3"), pair("t2", "", "", tc="GPT4", tr="Phi3")]
    test = [pair("a", "", "", tc="GPT4", tr="Phi3"), pair("b", "", "", tc="Phi3", tr="GPT4"),
            pair("c", "", "", tc="Sonnet", tr="Gemini")]  # unseen tutors: both 0.5, a tie
    assert tutor_prior_baseline(train, test)["composite"]["mean"] == (1 + 0 + 0.5) / 3


def test_paired_difference_mean_and_interval():
    a, b = [1, 1, 1, 0], [0, 1, 0, 0]
    r = paired_difference(a, b, ["x", "x", "y", "y"], n_boot=500)
    assert r["mean"] == 0.5
    assert 0 <= r["ci95"][0] <= r["ci95"][1] <= 1


def test_paired_difference_zero_when_identical():
    r = paired_difference([1, 0, 1], [1, 0, 1], ["x", "y", "z"], n_boot=200)
    assert r["mean"] == 0 and r["ci95"] == [0, 0]


def test_accuracy_by_tutor_groups():
    pairs = [pair("a", "", "", tc="Expert", tr="GPT4"), pair("a", "", "", tc="GPT4", tr="Phi3")]
    r = accuracy_by_tutor(pairs, [1.0, 0.0])
    assert r["involves:GPT4"]["mean"] == 0.5
    assert r["human_vs_llm:human_chosen"]["mean"] == 1.0
    assert r["llm_vs_llm"]["mean"] == 0.0


def test_spearman_with_ties():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    assert abs(spearman([1, 1, 2, 2], [1, 1, 2, 2]) - 1) < 1e-12


def test_within_conversation_spearman_skips_constant():
    r = within_conversation_spearman([1, 2, 3, 1, 1, 1], [1, 2, 3, 5, 6, 7], ["a"] * 3 + ["b"] * 3)
    assert r == {"mean": 1.0, "n_conversations": 1}
