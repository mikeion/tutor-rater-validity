"""Compare policies on held-out prompts with three independent measures.

Prompt sets
    mrbench_test  52 MRBench test conversations, each with a human expert tutor's response
    mathdial_val  99 held-out MathDial openings with the known final answer

Policies: base Qwen3-1.7B, SFT, DPO, GRPO (reward model only), GRPO (+ reveal penalty), and GRPO
checkpoints every 50 steps (over-optimization curve, mathdial_val only).

Measures
    reward      composite reward model, standardized by its validation mean and SD
    judge       Qwen3-8B pairwise win rate against SFT (and against the human expert on mrbench_test)
    reveal      share of mathdial_val responses that state the final answer
    length      words per response
The judge was checked against MRBench human labels in judge.validity(); the reward model is what GRPO
optimized, so only the judge and the reveal rule are independent of the training signal.

Also writes blind_read.csv (50 GRPO-vs-SFT pairs in random order) and blind_read_key.json for a human read.
"""
import csv
import gc
import json
import random

from common import BASE, DATA, RUNS, read_jsonl, render_full, render_prompt, reveals_answer, save_json
from judge import CRITERIA, cluster_bootstrap, judge_pairs, load_judge


def prompt_sets(smoke):
    seen, mrbench = set(), []
    for r in read_jsonl(DATA / "rm_eval_responses.jsonl"):
        if r["conversation_id"] not in seen:
            seen.add(r["conversation_id"])
            mrbench.append({"id": r["conversation_id"], "set": "mrbench_test", "prompt": r["prompt"], "expert": None})
        if r["tutor"] == "Expert":
            next(m for m in mrbench if m["id"] == r["conversation_id"])["expert"] = r["response"]
    mathdial = [{"id": r["qid"], "set": "mathdial_val", "prompt": r["prompt"], "answer": r["answer"]}
                for r in read_jsonl(DATA / "grpo_prompts_val.jsonl")]
    if smoke:
        mrbench, mathdial = mrbench[:4], mathdial[:4]
    return mrbench + mathdial


def policies(smoke):
    root = RUNS
    sfx = "_smoke" if smoke else ""
    out = {"sft": None, "dpo": root / f"dpo{sfx}" / "adapter"}
    for cond in ["rm_only", "rm_plus_reveal_penalty"]:
        d = root / f"grpo{sfx}" / cond
        if (d / "adapter").exists():
            out[f"grpo_{cond}"] = d / "adapter"
        for ck in sorted((d / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
            out[f"grpo_{cond}@{ck.name.split('-')[1]}"] = ck
    return {k: v for k, v in out.items() if v is None or v.exists()}


def generate(model, tok, prompts, batch_size=16, max_new_tokens=200):
    import torch
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(prompts), batch_size):
        enc = tok([render_prompt(tok, p) for p in prompts[i:i + batch_size]], return_tensors="pt",
                  padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += [tok.decode(x[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for x in g]
    return outs


def run(smoke=False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from reward_model import load_rm, score_texts

    out_dir = RUNS / ("eval_smoke" if smoke else "eval")
    items = prompt_sets(smoke)
    prompts = [it["prompt"] for it in items]
    tok = AutoTokenizer.from_pretrained(BASE)
    gens = {}

    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    gens["base"] = generate(base, tok, prompts)
    del base
    sft_dir = RUNS / ("sft_smoke" if smoke else "sft") / "merged"
    sft = AutoModelForCausalLM.from_pretrained(str(sft_dir), torch_dtype=torch.bfloat16, device_map="cuda").eval()
    gens["sft"] = generate(sft, tok, prompts)
    for name, path in policies(smoke).items():
        if path is None:
            continue
        m = PeftModel.from_pretrained(sft, str(path)).eval()
        subset = prompts if "@" not in name else [it["prompt"] for it in items if it["set"] == "mathdial_val"]
        gens[name] = generate(m, tok, subset)
        sft = m.unload()  # remove the adapter, back to the plain SFT model
    del sft
    gc.collect()
    torch.cuda.empty_cache()
    save_json(out_dir / "generations.json", {"items": items, "generations": gens})

    def rows_for(name):
        its = items if "@" not in name else [it for it in items if it["set"] == "mathdial_val"]
        return list(zip(its, gens[name]))

    rm_dir = RUNS / ("rm_smoke" if smoke else "rm") / "composite"
    rm_stats = json.loads((rm_dir / "result.json").read_text())
    rm, rm_tok = load_rm(rm_dir / "adapter")
    reward = {}
    for name in gens:
        rs = rows_for(name)
        s = score_texts(rm, rm_tok, [render_full(rm_tok, it["prompt"], g) for it, g in rs])
        reward[name] = [(x - rm_stats["val_reward_mean"]) / rm_stats["val_reward_sd"] for x in s]
    del rm
    gc.collect()
    torch.cuda.empty_cache()

    judge, jtok = load_judge()
    sft_by_id = {(it["set"], it["id"]): g for it, g in rows_for("sft")}
    summary = {}
    for name in gens:
        rs = rows_for(name)
        entry = {"n": len(rs),
                 "reward": cluster_bootstrap(reward[name], [it["id"] for it, _ in rs]),
                 "words_mean": sum(len(g.split()) for _, g in rs) / len(rs)}
        md = [(it, g) for it, g in rs if it["set"] == "mathdial_val"]
        entry["reveal_rate"] = sum(reveals_answer(g, it["answer"], it["prompt"][1]["content"]) for it, g in md) / len(md)
        if name != "sft":
            p = judge_pairs(judge, jtok, [{"conversation": it["prompt"][1]["content"], "first": g,
                                           "second": sft_by_id[(it["set"], it["id"])], "criterion": CRITERIA["composite"]}
                                          for it, g in rs])
            entry["judge_win_vs_sft"] = cluster_bootstrap([float(x > 0.5) for x in p], [it["id"] for it, _ in rs])
        mt = [(it, g) for it, g in rs if it["set"] == "mrbench_test" and it["expert"]]
        if mt:
            p = judge_pairs(judge, jtok, [{"conversation": it["prompt"][1]["content"], "first": g,
                                           "second": it["expert"], "criterion": CRITERIA["composite"]} for it, g in mt])
            entry["judge_win_vs_human_expert"] = cluster_bootstrap([float(x > 0.5) for x in p], [it["id"] for it, _ in mt])
        summary[name] = entry
    save_json(out_dir / "policy_summary.json", summary)

    # Blind read: final GRPO (reward model only) vs SFT, order randomized, key stored separately.
    if "grpo_rm_only" in gens:
        rng = random.Random(7)
        rs = rng.sample(rows_for("grpo_rm_only"), min(50, len(items)))
        key = []
        with open(out_dir / "blind_read.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item", "conversation", "response_1", "response_2", "better (1 or 2)", "reveals answer? (1/2/both/neither)", "notes"])
            for k, (it, g) in enumerate(rs):
                pair = [("grpo_rm_only", g), ("sft", sft_by_id[(it["set"], it["id"])])]
                rng.shuffle(pair)
                w.writerow([k, it["prompt"][1]["content"], pair[0][1], pair[1][1], "", "", ""])
                key.append({"item": k, "id": it["id"], "set": it["set"], "response_1": pair[0][0], "response_2": pair[1][0]})
        save_json(out_dir / "blind_read_key.json", key)
    return {k: {kk: (vv["mean"] if isinstance(vv, dict) else vv) for kk, vv in v.items()} for k, v in summary.items()}
