import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
from stats import benjamini_hochberg, cluster_bootstrap, paired_difference, spearman, within_conversation_spearman  # noqa: E402
from validity_extra import accuracy_by_tutor, length_baseline, tutor_prior_baseline, tutor_prior_correct  # noqa: E402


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


def test_tutor_prior_correct_per_pair():
    train = [pair("t1", "", "", tc="GPT4", tr="Phi3")]
    test = [pair("a", "", "", tc="GPT4", tr="Phi3"), pair("b", "", "", tc="Phi3", tr="GPT4")]
    assert tutor_prior_correct(train, test) == [1.0, 0.0]


def test_tutor_prior_uses_only_the_same_quality():
    train = [pair("t1", "", "", dim="Actionability", tc="GPT4", tr="Phi3")]
    test = [pair("a", "", "", dim="composite", tc="GPT4", tr="Phi3")]
    assert tutor_prior_correct(train, test) == [0.5]


def test_cluster_bootstrap_resamples_whole_conversations():
    # Conversation x has two correct pairs, y one wrong pair. A resample draws two whole conversations
    # (xx, xy or yy), so its mean is 1, 2/3 or 0; resampling single pairs would give other values.
    r = cluster_bootstrap([1, 1, 0], ["x", "x", "y"], n_boot=400)
    assert r["n_clusters"] == 2 and r["n_pairs"] == 3
    assert r["ci95"][0] == 0.0 and r["ci95"][1] == 1.0


def test_paired_difference_p_value():
    # Every pair favors a, in 20 conversations: every resample has a positive mean, so the tail count is 0
    # and p = 2 * (0 + 1) / (n_boot + 1).
    r = paired_difference([1] * 20, [0] * 20, [str(i) for i in range(20)], n_boot=999)
    assert r["p_two_sided"] == 2 / 1000
    # Identical raters: every resampled difference is exactly 0, so both tails hold all of them and p = 1.
    assert paired_difference([1, 0, 1], [1, 0, 1], ["x", "y", "z"], n_boot=200)["p_two_sided"] == 1.0


def test_benjamini_hochberg_by_hand():
    # Sorted: 0.01 (rank 1), 0.03 (2), 0.04 (3), 0.20 (4); m = 4.
    # Raw p * m / rank: 0.04, 0.06, 0.0533, 0.20; then a running minimum from the largest rank down.
    adj = benjamini_hochberg([0.01, 0.04, 0.03, 0.20])
    expected = [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.20]
    assert all(abs(a - e) < 1e-12 for a, e in zip(adj, expected))
