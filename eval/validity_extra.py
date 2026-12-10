"""Is each rater reading the response, or could a shortcut explain its agreement with people?

Plain-Python checks (run locally, tested in tests/test_validity_extra.py):
    length_baseline      accuracy of "the longer response wins" on the test pairs, per quality
    tutor_prior_correct  per pair: does "the tutor with the higher training win rate wins" pick the right one?
    tutor_prior_baseline the same guess, summarized per quality
    accuracy_by_tutor    accuracy on pairs involving each source tutor, and on human-vs-LLM pairs

GPU stage (run(), wired as modal_app.py::validity_extra):
    per-pair reward-model and judge correctness on every test pair (saved to eval/validity_pairs.jsonl), then
    (1) accuracy by source tutor, (2) the two baselines, (3) the paired reward model minus judge difference,
    (4) Spearman correlation of the composite reward with the human composite (0 to 8) and with length.

Run locally without a GPU:  python eval/validity_extra.py  (prints both baselines)
"""
import sys
from collections import defaultdict
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "train")]
from stats import cluster_bootstrap, paired_difference, spearman, within_conversation_spearman  # noqa: E402

ORDINAL = {"Yes": 2, "To some extent": 1, "No": 0}
HUMAN_TUTORS = {"Expert", "Novice"}


def length_baseline(pairs):
    """Per quality: share of pairs where the chosen response has more words (ties count as half)."""
    by_dim = defaultdict(lambda: ([], []))
    for p in pairs:
        lc, lr = len(p["chosen"].split()), len(p["rejected"].split())
        vals, clusters = by_dim[p["dimension"]]
        vals.append(1.0 if lc > lr else 0.5 if lc == lr else 0.0)
        clusters.append(p["conversation_id"])
    return {d: cluster_bootstrap(v, c) for d, (v, c) in sorted(by_dim.items())}


def tutor_prior_correct(train_pairs, test_pairs):
    """Per test pair: 1 if the tutor with the higher training win rate is the chosen one, 0 if not, 0.5 on ties.

    A rater could reach this accuracy by recognizing which LLM wrote a response, without reading it against
    the rubric. Win rates come from the training pairs of the same quality; unseen tutors get 0.5.
    """
    wins = defaultdict(lambda: [0, 0])
    for p in train_pairs:
        wins[(p["dimension"], p["tutor_chosen"])][0] += 1
        wins[(p["dimension"], p["tutor_chosen"])][1] += 1
        wins[(p["dimension"], p["tutor_rejected"])][1] += 1
    rate = lambda d, t: wins[(d, t)][0] / wins[(d, t)][1] if wins[(d, t)][1] else 0.5
    out = []
    for p in test_pairs:
        rc, rr = rate(p["dimension"], p["tutor_chosen"]), rate(p["dimension"], p["tutor_rejected"])
        out.append(1.0 if rc > rr else 0.5 if rc == rr else 0.0)
    return out


def tutor_prior_baseline(train_pairs, test_pairs):
    """Per quality: accuracy of the which-tutor guess, with a conversation-level bootstrap interval."""
    by_dim = defaultdict(lambda: ([], []))
    for p, v in zip(test_pairs, tutor_prior_correct(train_pairs, test_pairs)):
        vals, clusters = by_dim[p["dimension"]]
        vals.append(v)
        clusters.append(p["conversation_id"])
    return {d: cluster_bootstrap(v, c) for d, (v, c) in sorted(by_dim.items())}


def accuracy_by_tutor(pairs, correct):
    """Accuracy on pairs that involve each tutor (as chosen or rejected), and on Expert/Novice-vs-LLM pairs."""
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


def human_composite(labels):
    return sum(ORDINAL[labels[d]] for d in ["Mistake_Identification", "Mistake_Location",
                                            "Providing_Guidance", "Actionability"])


def run(smoke=False):
    """GPU stage. Needs RUNS/rm/<quality>/adapter; loads the judge and each reward model once."""
    import gc
    import json
    import torch
    from common import DATA, DIMS, RUNS, read_jsonl, render_full, save_json
    from judge import CRITERIA, judge_pairs, load_judge
    from reward_model import load_rm, score_texts

    out = RUNS / ("eval_smoke" if smoke else "eval")
    pairs = read_jsonl(DATA / "pairs_test.jsonl")
    responses = read_jsonl(DATA / "rm_eval_responses.jsonl")
    if smoke:
        pairs = [p for d in DIMS for p in [q for q in pairs if q["dimension"] == d][:6]]
        responses = responses[:24]
    rm_root = RUNS / ("rm_smoke" if smoke else "rm")

    judge, jtok = load_judge()
    p_first = judge_pairs(judge, jtok, [{"conversation": p["prompt"][1]["content"], "first": p["chosen"],
                                         "second": p["rejected"], "criterion": CRITERIA[p["dimension"]]}
                                        for p in pairs])
    del judge
    gc.collect()
    torch.cuda.empty_cache()

    judge_correct = [float(x > 0.5) for x in p_first]
    rm_correct = [None] * len(pairs)
    response_scores = {}
    for d in DIMS:
        if not (rm_root / d / "adapter").exists():
            continue
        rm, rm_tok = load_rm(rm_root / d / "adapter")
        idx = [i for i, p in enumerate(pairs) if p["dimension"] == d]
        s_c = score_texts(rm, rm_tok, [render_full(rm_tok, pairs[i]["prompt"], pairs[i]["chosen"]) for i in idx])
        s_r = score_texts(rm, rm_tok, [render_full(rm_tok, pairs[i]["prompt"], pairs[i]["rejected"]) for i in idx])
        for i, a, b in zip(idx, s_c, s_r):
            rm_correct[i] = float(a > b)
        if d == "composite":
            response_scores = dict(zip(range(len(responses)), score_texts(
                rm, rm_tok, [render_full(rm_tok, r["prompt"], r["response"]) for r in responses])))
        del rm
        gc.collect()
        torch.cuda.empty_cache()

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "validity_pairs.jsonl", "w") as f:
        for p, j, r, pf in zip(pairs, judge_correct, rm_correct, p_first):
            f.write(json.dumps({k: p[k] for k in ["conversation_id", "dimension", "tutor_chosen", "tutor_rejected",
                                                  "score_chosen", "score_rejected"]}
                               | {"judge_p_chosen": pf, "judge_correct": j, "rm_correct": r}) + "\n")

    results = {"length_baseline": length_baseline(pairs),
               "tutor_prior_baseline": tutor_prior_baseline(read_jsonl(DATA / "pairs_train.jsonl"), pairs),
               "by_dimension": {}}
    for d in DIMS:
        idx = [i for i, p in enumerate(pairs) if p["dimension"] == d and rm_correct[i] is not None]
        if not idx:
            continue
        sub = [pairs[i] for i in idx]
        rm_c, j_c = [rm_correct[i] for i in idx], [judge_correct[i] for i in idx]
        clusters = [p["conversation_id"] for p in sub]
        results["by_dimension"][d] = {
            "rm_minus_judge": paired_difference(rm_c, j_c, clusters),
            "rm_by_tutor": accuracy_by_tutor(sub, rm_c),
            "judge_by_tutor": accuracy_by_tutor(sub, j_c)}

    if response_scores:
        scores = [response_scores[i] for i in range(len(responses))]
        human = [human_composite(r["labels"]) for r in responses]
        words = [len(r["response"].split()) for r in responses]
        clusters = [r["conversation_id"] for r in responses]
        results["composite_rm_per_response"] = {
            "n_responses": len(responses),
            "spearman_with_human_pooled": spearman(scores, human),
            "spearman_with_human_within_conversation": within_conversation_spearman(scores, human, clusters),
            "spearman_with_length_pooled": spearman(scores, words),
            "spearman_with_length_within_conversation": within_conversation_spearman(scores, words, clusters),
            "human_with_length_pooled": spearman(human, words)}

    save_json(out / "validity_extra.json", results)
    return results


if __name__ == "__main__":
    import json
    from common import DATA, read_jsonl
    test, train = read_jsonl(DATA / "pairs_test.jsonl"), read_jsonl(DATA / "pairs_train.jsonl")
    fmt = lambda r: {d: f"{v['mean']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] n={v['n_pairs']}" for d, v in r.items()}
    print(json.dumps({"length_baseline": fmt(length_baseline(test)),
                      "tutor_prior_baseline": fmt(tutor_prior_baseline(train, test))}, indent=1))
