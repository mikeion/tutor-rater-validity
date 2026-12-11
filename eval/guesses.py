"""The two guesses that never read the message, and a rater's agreement broken down by tutor.

    length_baseline       "the longer message wins"
    tutor_prior_correct   "the message from the tutor with the higher training win rate wins" (the which-tutor guess)
    accuracy_by_tutor     a rater's agreement on the pairs involving each tutor, and on human-vs-LLM pairs

The guesses are scored on the same test pairs as the raters. A rater that reads the message should beat them.
This file needs no GPU: eval/report.py uses it on a laptop and eval/validity_extra.py on the GPU.
"""
from collections import defaultdict

from eval.stats import cluster_bootstrap

HUMAN_TUTORS = {"Expert", "Novice"}


def length_baseline(pairs):
    """Per quality, how often the message people preferred is the one with more words (ties count as half)."""
    by_dim = defaultdict(lambda: ([], []))
    for p in pairs:
        lc, lr = len(p["chosen"].split()), len(p["rejected"].split())
        vals, clusters = by_dim[p["dimension"]]
        vals.append(1.0 if lc > lr else 0.5 if lc == lr else 0.0)
        clusters.append(p["conversation_id"])
    return {d: cluster_bootstrap(v, c) for d, (v, c) in sorted(by_dim.items())}


def tutor_prior_correct(train_pairs, test_pairs):
    """The which-tutor guess on each test pair: 1 if it picks the message people preferred, 0 if not, 0.5 on a tie.

    For each quality, a tutor's win rate is the share of training pairs involving that tutor in which people
    preferred that tutor's message. The guess picks the message whose tutor has the higher win rate. A rater could
    match this guess by recognizing which tutor wrote a message, without judging the message itself. A tutor that
    never appears in training gets a win rate of 0.5.
    """
    wins = defaultdict(lambda: [0, 0])  # (quality, tutor) -> [pairs won, pairs involved in]
    for p in train_pairs:
        wins[(p["dimension"], p["tutor_chosen"])][0] += 1
        wins[(p["dimension"], p["tutor_chosen"])][1] += 1
        wins[(p["dimension"], p["tutor_rejected"])][1] += 1

    def rate(d, t):
        won, involved = wins[(d, t)]
        return won / involved if involved else 0.5

    out = []
    for p in test_pairs:
        rc, rr = rate(p["dimension"], p["tutor_chosen"]), rate(p["dimension"], p["tutor_rejected"])
        out.append(1.0 if rc > rr else 0.5 if rc == rr else 0.0)
    return out


def tutor_prior_baseline(train_pairs, test_pairs):
    """Per quality, the which-tutor guess's agreement with people, with an interval from resampling conversations."""
    by_dim = defaultdict(lambda: ([], []))
    for p, v in zip(test_pairs, tutor_prior_correct(train_pairs, test_pairs)):
        vals, clusters = by_dim[p["dimension"]]
        vals.append(v)
        clusters.append(p["conversation_id"])
    return {d: cluster_bootstrap(v, c) for d, (v, c) in sorted(by_dim.items())}


def accuracy_by_tutor(pairs, correct):
    """A rater's agreement on the pairs involving each tutor, and on pairs of a human tutor and an LLM.

    correct holds, for each pair, whether the rater picked the message people preferred. Human-vs-LLM pairs are
    split by whether people preferred the human's message or the LLM's.
    """
    groups = defaultdict(lambda: ([], []))
    for p, c in zip(pairs, correct):
        for t in {p["tutor_chosen"], p["tutor_rejected"]}:
            groups[f"involves:{t}"][0].append(c)
            groups[f"involves:{t}"][1].append(p["conversation_id"])
        human = [t in HUMAN_TUTORS for t in (p["tutor_chosen"], p["tutor_rejected"])]
        kind = "human_vs_llm" if sum(human) == 1 else "human_vs_human" if all(human) else "llm_vs_llm"
        if kind == "human_vs_llm":
            kind += ":human_chosen" if p["tutor_chosen"] in HUMAN_TUTORS else ":llm_chosen"
        groups[kind][0].append(c)
        groups[kind][1].append(p["conversation_id"])
    return {g: cluster_bootstrap(v, cl) for g, (v, cl) in sorted(groups.items())}
