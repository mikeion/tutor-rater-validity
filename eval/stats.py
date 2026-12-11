"""The statistics behind every reported number, in plain Python so they run and are tested on a laptop.

Pairs from the same conversation share messages and the same student mistake, so they are not independent.
Every interval here comes from a cluster bootstrap: resample whole conversations with replacement, recompute the
statistic, and read the 2.5th and 97.5th percentiles of the resampled values.
"""
import random
from collections import defaultdict


def _resampled_means(values, clusters, n_boot, seed):
    """The mean of values in each of n_boot resamples, sorted, and the number of clusters.

    Each resample draws as many clusters as there are, with replacement, and pools all their values. A seeded
    random generator makes every run give the same intervals.
    """
    by = defaultdict(list)
    for v, c in zip(values, clusters):
        by[c].append(v)
    keys = list(by)
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        sample = [v for k in (rng.choice(keys) for _ in keys) for v in by[k]]
        stats.append(sum(sample) / len(sample))
    return sorted(stats), len(keys)


def cluster_bootstrap(values, clusters, n_boot=2000, seed=0):
    """The mean of values, with a 95% percentile interval from resampling clusters (conversations)."""
    stats, n_clusters = _resampled_means(values, clusters, n_boot, seed)
    return {"mean": sum(values) / len(values), "ci95": [stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot)]],
            "n_pairs": len(values), "n_clusters": n_clusters}


def paired_difference(correct_a, correct_b, clusters, n_boot=2000, seed=0):
    """Mean of (a - b) per pair, a 95% interval and a two-sided p-value for a difference of 0.

    Both come from the same resamples of whole clusters (conversations). The p-value is twice the share of
    resampled means on the far side of 0, with the usual +1 correction so it is never exactly 0:
    p = min(1, 2 * (min(#{d* <= 0}, #{d* >= 0}) + 1) / (n_boot + 1)).
    """
    diffs = [a - b for a, b in zip(correct_a, correct_b)]
    out = cluster_bootstrap(diffs, clusters, n_boot=n_boot, seed=seed)
    stats, _ = _resampled_means(diffs, clusters, n_boot, seed)
    tail = min(sum(d <= 0 for d in stats), sum(d >= 0 for d in stats))
    out["p_two_sided"] = min(1.0, 2 * (tail + 1) / (n_boot + 1))
    return out


def benjamini_hochberg(pvals):
    """Benjamini-Hochberg adjusted p-values, returned in the input order.

    With the p-values sorted, the k-th smallest is adjusted to min over j >= k of p_(j) * m / j. Calling adjusted
    values below 0.05 findings keeps the expected share of false findings among them at 5% or less.
    """
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted, running = [0.0] * m, 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, pvals[i] * m / rank)
        adjusted[i] = running
    return adjusted


def _ranks(x):
    """Ranks from 1 to n, with tied values sharing the average of their ranks."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    ranks = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y):
    """Spearman rank correlation: the Pearson correlation of the ranks. NaN if either variable is constant."""
    rx, ry = _ranks(x), _ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx, vy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    return cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else float("nan")


def within_conversation_spearman(x, y, clusters):
    """The average of the Spearman correlations computed within each conversation.

    This compares messages only with others answering the same student, so differences between conversations
    do not count. Conversations with fewer than 3 messages, or where either variable is constant, are skipped.
    """
    by = defaultdict(lambda: ([], []))
    for a, b, c in zip(x, y, clusters):
        by[c][0].append(a)
        by[c][1].append(b)
    rhos = [r for xs, ys in by.values() if len(xs) > 2 for r in [spearman(xs, ys)] if r == r]
    return {"mean": sum(rhos) / len(rhos) if rhos else float("nan"), "n_conversations": len(rhos)}
