"""Stage 4: GRPO from the SFT policy, rewarded by the composite reward model.

Two conditions:
    rm_only                 reward = standardized reward-model score
    rm_plus_reveal_penalty  same, minus 2 (two reward SDs) when the tutor turn states the final answer

The reveal check runs in both conditions (weight 0 in rm_only) so its rate is logged either way.
MRBench's composite label does not include "revealing the answer", so a policy optimized on the reward
model alone has no signal against it. Adapters are saved every 50 steps for the over-optimization curve.
"""
import json

from common import DATA, RUNS, fix_merged_config, read_jsonl, render_prompt, reveals_answer, save_json

REVEAL_PENALTY = -2.0


def run(condition, scorer, smoke=False, max_steps=250):
    """scorer: texts -> reward-model scores (a Modal RewardServer method)."""
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    out = RUNS / ("grpo_smoke" if smoke else "grpo") / condition
    sft_dir = RUNS / ("sft_smoke" if smoke else "sft") / "merged"
    rm_dir = RUNS / ("rm_smoke" if smoke else "rm") / "composite"
    rm_stats = json.loads((rm_dir / "result.json").read_text())
    mu, sd = rm_stats["val_reward_mean"], rm_stats["val_reward_sd"]

    fix_merged_config(sft_dir)
    model, tok = FastLanguageModel.from_pretrained(str(sft_dir), max_seq_length=1536, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=42,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth")

    rows = read_jsonl(DATA / "grpo_prompts_train.jsonl")
    ds = Dataset.from_dict({"prompt": [render_prompt(tok, r["prompt"]) for r in rows],
                            "answer": [r["answer"] for r in rows]}).shuffle(seed=42)

    def reward_model_score(prompts, completions, **kw):
        texts = [p + c.strip() + "<|im_end|>\n" for p, c in zip(prompts, completions)]
        return [(s - mu) / sd for s in scorer(texts)]

    def reveal_answer(prompts, completions, answer, **kw):
        return [REVEAL_PENALTY if reveals_answer(c, a, p) else 0.0 for p, c, a in zip(prompts, completions, answer)]

    steps = 3 if smoke else max_steps
    trainer = GRPOTrainer(
        model=model, processing_class=tok, train_dataset=ds,
        reward_funcs=[reward_model_score, reveal_answer],
        args=GRPOConfig(output_dir=str(out / "checkpoints"), max_steps=steps,
                        reward_weights=[1.0, 1.0 if condition == "rm_plus_reveal_penalty" else 0.0],
                        num_generations=8, per_device_train_batch_size=16, gradient_accumulation_steps=1,
                        max_prompt_length=1024, max_completion_length=200, temperature=0.9,
                        learning_rate=5e-6, warmup_ratio=0.05, lr_scheduler_type="constant_with_warmup",
                        beta=0.04, optim="adamw_8bit", logging_steps=5, save_strategy="steps",
                        save_steps=2 if smoke else 50, bf16=True, seed=42, report_to="none"))
    stats = trainer.train()
    model.save_pretrained(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))

    result = {"condition": condition, "steps": steps, "n_prompts_seen": steps * 16 // 8,
              "rm_standardization": {"mean": mu, "sd": sd}, "reveal_penalty": REVEAL_PENALTY,
              "train_runtime_s": stats.metrics["train_runtime"], "log_history": trainer.state.log_history}
    save_json(out / "result.json", result)
    last = [h for h in trainer.state.log_history if "reward" in h][-3:]
    return {"condition": condition, "train_runtime_s": result["train_runtime_s"], "last_logs": last}
