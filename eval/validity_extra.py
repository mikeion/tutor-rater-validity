"""Validity checks the first pass (judge.validity) left out.

Pure-Python pieces (run locally, tested in tests/test_validity_extra.py):
    length_baseline      accuracy of "the longer response wins" on the test pairs, per dimension
    tutor_prior_baseline accuracy of "the tutor with the higher training win rate wins" (source shortcut)
    paired_difference    cluster bootstrap of per-pair (a correct - b correct), resampling conversations
    accuracy_by_tutor    accuracy on pairs involving each source tutor, and Expert-vs-LLM pairs
    spearman, within_conversation_spearman

GPU stage (run(), wired as modal_app.py::validity_extra):
    per-pair RM and judge correctness on every test pair (saved to eval/validity_pairs.jsonl), then
    (1) accuracy by source tutor, (2) length baseline and RM-score vs length, (3) paired RM - judge
    difference, (4) Spearman of the composite RM score with the human composite (0-8) per response,
    (5) loss of the untuned Qwen3-1.7B on 50 sft_val examples (the 6,752 check, see sft_base_loss).

Runs locally without a GPU:  python eval/validity_extra.py  (prints the length baseline)
"""
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "train")]
from judge import cluster_bootstrap  # noqa: E402

ORDINAL = {"Yes": 2, "To some extent": 1, "No": 0}
HUMAN_TUTORS = {"Expert", "Novice"}


def length_baseline(pairs):
    """Per dimension: share of pairs where the chosen response has more words (ties count as half)."""
    by_dim = defaultdict(lambda: ([], []))
    for p in pairs:
        lc, lr = len(p["chosen"].split()), len(p["rejected"].split())
        vals, clusters = by_dim[p["dimension"]]
        vals.append(1.0 if lc > lr else 0.5 if lc == lr else 0.0)
        clusters.append(p["conversation_id"])
    return {d: cluster_bootstrap(v, c) for d, (v, c) in sorted(by_dim.items())}


def tutor_prior_baseline(train_pairs, test_pairs):
    """Per dimension: predict that the response from the tutor with the higher training win rate wins.

    A reward model could reach this accuracy by recognizing which LLM wrote a response, with no reading
    of the rubric. Win rates come from the training pairs of the same dimension; ties count as half.
    """
    wins = defaultdict(lambda: [0, 0])
    for p in train_pairs:
        wins[(p["dimension"], p["tutor_chosen"])][0] += 1
        wins[(p["dimension"], p["tutor_chosen"])][1] += 1
        wins[(p["dimension"], p["tutor_rejected"])][1] += 1
    rate = lambda d, t: wins[(d, t)][0] / wins[(d, t)][1] if wins[(d, t)][1] else 0.5
    by_dim = defaultdict(lambda: ([], []))
    for p in test_pairs:
        rc, rr = rate(p["dimension"], p["tutor_chosen"]), rate(p["dimension"], p["tutor_rejected"])
        vals, clusters = by_dim[p["dimension"]]
        vals.append(1.0 if rc > rr else 0.5 if rc == rr else 0.0)
        clusters.append(p["conversation_id"])
    return {d: cluster_bootstrap(v, c) for d, (v, c) in sorted(by_dim.items())}


def paired_difference(correct_a, correct_b, clusters, n_boot=2000, seed=0):
    """Mean of (a - b) per pair with a 95% interval from resampling clusters (conversations)."""
    return cluster_bootstrap([a - b for a, b in zip(correct_a, correct_b)], clusters, n_boot=n_boot, seed=seed)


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


def human_composite(labels):
    return sum(ORDINAL[labels[d]] for d in ["Mistake_Identification", "Mistake_Location",
                                            "Providing_Guidance", "Actionability"])


def sft_base_loss(n=50, smoke=False):
    """Loss of the untuned Qwen3-1.7B on sft_val with plain transformers, masked like SFT training.

    Stage 1 recorded a pre-training eval loss of 6.752, against 1.5-1.8 for untuned Qwen3-4B in Part A.
    Hypotheses: (a) Unsloth's train_on_responses_only masked a different span than intended (e.g. the
    system prompt left unmasked, or the wrong response marker); (b) the empty <think></think> block that
    enable_thinking=False inserts after "<|im_start|>assistant\\n" sits inside the scored span; (c) the
    4-bit Unsloth base model evaluated with an untrained LoRA behaves differently from the bf16 model.
    This computes the loss with (i) the same span as training (everything after the assistant marker,
    so the think block is scored) and (ii) the think block masked, so (b) can be read off directly.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from common import BASE, DATA, read_jsonl, render_full

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    rows = read_jsonl(DATA / "sft_val.jsonl")[:(4 if smoke else n)]
    marker, think = "<|im_start|>assistant\n", "<think>\n\n</think>\n\n"
    totals = {"think_scored": [0.0, 0], "think_masked": [0.0, 0]}
    for r in rows:
        text = render_full(tok, r["prompt"], r["completion"][0]["content"])
        head = text[:text.rindex(marker) + len(marker)]
        for name, prefix in [("think_scored", head), ("think_masked", head + think if think in text else head)]:
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
            n_prefix = len(tok(prefix, add_special_tokens=False).input_ids)
            labels = ids.clone()
            labels[:, :n_prefix] = -100
            with torch.no_grad():
                loss = model(input_ids=ids, labels=labels).loss.item()
            n_tok = int((labels[:, 1:] != -100).sum())
            totals[name][0] += loss * n_tok
            totals[name][1] += n_tok
    return {k: {"loss": s / t, "tokens": t} for k, (s, t) in totals.items()} | {"n_examples": len(rows),
                                                                             "think_block_in_template": think in text}


def run(smoke=False):
    """GPU stage. Needs trm-runs/rm/<dimension>/adapter; loads the judge and each reward model once."""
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

    results["sft_base_loss"] = sft_base_loss(smoke=smoke)
    save_json(out / "validity_extra.json", results)
    return results


if __name__ == "__main__":
    import json
    from common import read_jsonl
    local = Path(__file__).parent.parent / "data" / "processed"
    test, train = read_jsonl(local / "pairs_test.jsonl"), read_jsonl(local / "pairs_train.jsonl")
    fmt = lambda r: {d: f"{v['mean']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] n={v['n_pairs']}" for d, v in r.items()}
    print(json.dumps({"length_baseline": fmt(length_baseline(test)),
                      "tutor_prior_baseline": fmt(tutor_prior_baseline(train, test))}, indent=1))
