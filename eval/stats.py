"""Statistics used by every check, in plain Python so they run and are tested without a GPU.

Pairs from the same conversation share responses, so they are not independent. Every interval here comes
from a cluster bootstrap that resamples whole conversations.
"""
import random
from collections import defaultdict


def cluster_bootstrap(values, clusters, n_boot=2000, seed=0):
    """Mean and 95% percentile interval, resampling clusters with replacement."""
    by = defaultdict(list)
    for v, c in zip(values, clusters):
        by[c].append(v)
    keys = list(by)
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        sample = [v for k in (rng.choice(keys) for _ in keys) for v in by[k]]
        stats.append(sum(sample) / len(sample))
    stats.sort()
    return {"mean": sum(values) / len(values), "ci95": [stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot)]],
            "n_pairs": len(values), "n_clusters": len(keys)}


def paired_difference(correct_a, correct_b, clusters, n_boot=2000, seed=0):
    """Mean of (a - b) per pair with a 95% interval from resampling clusters (conversations)."""
    return cluster_bootstrap([a - b for a, b in zip(correct_a, correct_b)], clusters, n_boot=n_boot, seed=seed)


def _ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    ranks = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1  # average rank for ties
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = _ranks(x), _ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx, vy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    return cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else float("nan")


def within_conversation_spearman(x, y, clusters):
    """Mean Spearman within conversations (skips conversations where either variable is constant)."""
    by = defaultdict(lambda: ([], []))
    for a, b, c in zip(x, y, clusters):
        by[c][0].append(a)
        by[c][1].append(b)
    rhos = [r for xs, ys in by.values() if len(xs) > 2 for r in [spearman(xs, ys)] if r == r]
    return {"mean": sum(rhos) / len(rhos) if rhos else float("nan"), "n_conversations": len(rhos)}
