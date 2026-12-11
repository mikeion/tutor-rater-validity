"""Score every test pair with the judge and every reward model, and save the per-pair results.

The main output, runs/eval/validity_pairs.jsonl (saved as results/eval/validity_pairs.jsonl), has one line per
test pair: whether each rater picked the message people preferred, and the judge's probability. eval/report.py
computes every statistic in the README from it, on a laptop. This stage also saved validity_extra.json (the
guesses, agreement by tutor, and Spearman correlations of the composite reward), and tests/test_report.py checks
that report.py reproduces those numbers exactly.

This file needs a GPU and the packages installed in the Modal image: modal run modal_app.py::validity_extra
"""
import gc
import json

import torch

from eval.guesses import accuracy_by_tutor, length_baseline, tutor_prior_baseline
from eval.judge import judge_pairs, load_judge
from eval.judge_prompt import CRITERIA
from eval.stats import paired_difference, spearman, within_conversation_spearman
from train.common import DATA, DIMS, ORDINAL, QUALITIES, RUNS, read_jsonl, render_full, save_json
from train.reward_model import load_rm, score_texts


def human_composite(labels):
    """People's composite score for one message: the sum of its four ratings, 0 to 8."""
    return sum(ORDINAL[labels[d]] for d in QUALITIES)


def run(smoke=False):
    """Score every test pair, save the per-pair results, and save the summaries in validity_extra.json.

    Needs the trained adapters in RUNS/rm/<quality>/adapter. smoke=True uses 6 pairs per quality and 24 messages.
    """
    out = RUNS / ("eval_smoke" if smoke else "eval")
    pairs = read_jsonl(DATA / "pairs_test.jsonl")
    responses = read_jsonl(DATA / "rm_eval_responses.jsonl")
    if smoke:
        pairs = [p for d in DIMS for p in [q for q in pairs if q["dimension"] == d][:6]]
        responses = responses[:24]
    rm_root = RUNS / ("rm_smoke" if smoke else "rm")

    # The judge on every pair, with the message people preferred shown first (judge_pairs also asks the swap).
    judge, jtok = load_judge()
    p_first = judge_pairs(judge, jtok, [{"conversation": p["prompt"][1]["content"], "first": p["chosen"],
                                         "second": p["rejected"], "criterion": CRITERIA[p["dimension"]]}
                                        for p in pairs])
    # Free the judge's GPU memory before loading the reward models.
    del judge
    gc.collect()
    torch.cuda.empty_cache()

    # Each quality's reward model on that quality's pairs. The composite model also scores every test message
    # on its own, for the correlations with people's composite scores and with length.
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

    # One line per pair: its ids, both messages' human scores and each rater's answer. No message text, since
    # the MRBench text is not ours to redistribute.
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
