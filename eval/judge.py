"""Run the LLM judge (Qwen3-8B, no training) and the reward models on the held-out test pairs.

For each pair the judge sees the conversation and both messages, and the code reads the model's probability of
answering "A" rather than "B" from its scores for the next token. Every pair is asked in both orders and the two
answers are averaged (eval/judge_prompt.py), so a preference for one position cancels.

validity() writes runs/eval/validity.json: each rater's agreement with people on each quality, with 95% intervals
from resampling conversations. eval/report.py recomputes the same numbers on a laptop from the per-pair results.

This file needs a GPU and the packages installed in the Modal image: modal run modal_app.py::judge_validity
"""
import gc
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from eval.judge_prompt import CRITERIA, judge_message, order_average
from eval.stats import cluster_bootstrap
from train.common import DATA, DIMS, RUNS, read_jsonl, render_full, save_json
from train.reward_model import load_rm, score_texts

JUDGE = "Qwen/Qwen3-8B"


def load_judge():
    """Load the judge with 4-bit weights, so the 8-billion-parameter model fits on one GPU."""
    tok = AutoTokenizer.from_pretrained(JUDGE)
    tok.padding_side = "left"  # left padding keeps the last position of every prompt at the end of the batch
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE, device_map="cuda", torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    return model, tok


def judge_prompt(tok, conversation, first, second, criterion):
    """The judge's prompt in Qwen3's chat format, with thinking turned off so the next token is the answer."""
    return tok.apply_chat_template([{"role": "user", "content": judge_message(conversation, first, second, criterion)}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def judge_pairs(model, tok, items, batch_size=8):
    """The judge's probability that the first message of each pair is better, averaged over both orders.

    items: one dict per pair with the conversation, the two messages ("first" and "second") and the question
    ("criterion").
    """
    id_a, id_b = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    # Two prompts per pair: the first message shown as A, then shown as B.
    prompts = []
    for it in items:
        prompts.append(judge_prompt(tok, it["conversation"], it["first"], it["second"], it["criterion"]))
        prompts.append(judge_prompt(tok, it["conversation"], it["second"], it["first"], it["criterion"]))
    p_a = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()  # the model's scores for the next token
        # A softmax over only the two allowed answers gives P("A") as opposed to P("B").
        p_a += torch.softmax(logits[:, [id_a, id_b]], dim=-1)[:, 0].tolist()
    return order_average(p_a)


def validity(smoke=False):
    """Score every test pair with the judge and the matching reward model, and save agreement per quality.

    smoke=True uses 6 pairs per quality, to check the setup cheaply before a full run.
    """
    pairs = read_jsonl(DATA / "pairs_test.jsonl")
    if smoke:
        pairs = [p for d in DIMS for p in [q for q in pairs if q["dimension"] == d][:6]]
    rm_root = RUNS / ("rm_smoke" if smoke else "rm")
    results = {}

    # The judge sees the message people preferred as "first"; judge_pairs also asks the swapped order.
    model, tok = load_judge()
    p_first = judge_pairs(model, tok, [{"conversation": p["prompt"][1]["content"], "first": p["chosen"],
                                        "second": p["rejected"], "criterion": CRITERIA[p["dimension"]]}
                                       for p in pairs])
    # Free the judge's GPU memory before loading the reward models.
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
            # The reward model agrees with people when it gives the preferred message the higher reward.
            correct = [float(a > b) for a, b in zip(s_c, s_r)]
            entry["reward_model"] = cluster_bootstrap(correct, clusters)
            # Agreement by the size of the human rating gap: larger gaps should be easier.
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
