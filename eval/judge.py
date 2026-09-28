"""LLM-as-judge (Qwen3-8B, zero-shot) and validity checks against MRBench human labels.

The judge compares two tutor responses and we read P("A") vs P("B") from the next-token logits, in both
orders, so position bias cancels: p(first better) = (p_AB(A) + p_BA(B)) / 2.

validity() scores every held-out test pair (by dimension) with the judge and with the matching reward
model, and reports pairwise agreement with the human label, with 95% intervals from a bootstrap that
resamples conversations (pairs within a conversation share responses, so they are not independent).
"""
import random
from collections import defaultdict

from common import DATA, DIMS, RUNS, read_jsonl, render_full, save_json

JUDGE = "Qwen/Qwen3-8B"  # loaded with plain transformers: no Unsloth import anywhere in evaluation
CRITERIA = {
    "Mistake_Identification": "Does the tutor recognize that the student made a mistake?",
    "Mistake_Location": "Does the tutor point to where in the student's work the mistake is?",
    "Providing_Guidance": "Does the tutor give useful guidance (a hint, explanation or question) toward fixing the mistake?",
    "Actionability": "Is it clear what the student should do next after reading the tutor's message?",
    "composite": ("Overall, which is the better tutoring move? A good response recognizes the mistake, points to "
                  "where it is, gives useful guidance, and makes the next step clear."),
}


def load_judge():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(JUDGE)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE, device_map="cuda", torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    return model, tok


def _judge_prompt(tok, conversation, first, second, criterion):
    msg = (f"Here is a math tutoring conversation. The student has made a mistake.\n\n{conversation}\n\n"
           f"Two possible next messages from the tutor:\n\nResponse A: {first}\n\nResponse B: {second}\n\n"
           f"Question: {criterion}\nAnswer with a single letter, A or B, for the response that does this better.")
    return tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def judge_pairs(model, tok, items, batch_size=8):
    """items: dicts with conversation, first, second, criterion. Returns p(first better), order-averaged."""
    import torch
    id_a, id_b = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    prompts = []
    for it in items:
        prompts.append(_judge_prompt(tok, it["conversation"], it["first"], it["second"], it["criterion"]))
        prompts.append(_judge_prompt(tok, it["conversation"], it["second"], it["first"], it["criterion"]))
    p_a = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        p_a += torch.softmax(logits[:, [id_a, id_b]], dim=-1)[:, 0].tolist()
    return [(p_a[2 * k] + (1 - p_a[2 * k + 1])) / 2 for k in range(len(items))]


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


def validity(smoke=False):
    import gc
    import torch
    from reward_model import load_rm, score_texts

    pairs = read_jsonl(DATA / "pairs_test.jsonl")
    if smoke:
        pairs = [p for d in DIMS for p in [q for q in pairs if q["dimension"] == d][:6]]
    rm_root = RUNS / ("rm_smoke" if smoke else "rm")
    results = {}

    model, tok = load_judge()
    p_first = judge_pairs(model, tok, [{"conversation": p["prompt"][1]["content"], "first": p["chosen"],
                                        "second": p["rejected"], "criterion": CRITERIA[p["dimension"]]}
                                       for p in pairs])
    del model
    gc.collect()
    torch.cuda.empty_cache()

    for d in DIMS:
        idx = [i for i, p in enumerate(pairs) if p["dimension"] == d]
        if not idx:
            continue
        clusters = [pairs[i]["conversation_id"] for i in idx]
        entry = {"judge": cluster_bootstrap([float(p_first[i] > 0.5) for i in idx], clusters)}
        if (rm_root / d / "adapter").exists():
            rm, rm_tok = load_rm(rm_root / d / "adapter")
            s_c = score_texts(rm, rm_tok, [render_full(rm_tok, pairs[i]["prompt"], pairs[i]["chosen"]) for i in idx])
            s_r = score_texts(rm, rm_tok, [render_full(rm_tok, pairs[i]["prompt"], pairs[i]["rejected"]) for i in idx])
            correct = [float(a > b) for a, b in zip(s_c, s_r)]
            entry["reward_model"] = cluster_bootstrap(correct, clusters)
            # Agreement by size of the human label gap: larger gaps should be easier.
            gaps = defaultdict(list)
            for i, c in zip(idx, correct):
                gaps[pairs[i]["score_chosen"] - pairs[i]["score_rejected"]].append(c)
            entry["reward_model_by_gap"] = {str(g): {"acc": sum(v) / len(v), "n": len(v)} for g, v in sorted(gaps.items())}
            del rm
            gc.collect()
            torch.cuda.empty_cache()
        results[d] = entry
    save_json(RUNS / ("eval_smoke" if smoke else "eval") / "validity.json", results)
    return results
