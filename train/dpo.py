"""Stage 3: DPO from the SFT policy on human-preferred MRBench pairs (composite dimension).

The pairs are off-policy (responses written by other LLMs and human tutors). The reference model is the
merged SFT policy: a fresh LoRA is added on top of it, and TRL uses the adapter-disabled model as the
reference. DPO's implicit reward accuracy on validation pairs is comparable to the explicit reward
model's pairwise accuracy on the same pairs.
"""
from common import DATA, RUNS, fix_merged_config, read_jsonl, render_prompt, save_json


def run(smoke=False, epochs=2, beta=0.1):
    from unsloth import FastLanguageModel, PatchDPOTrainer
    PatchDPOTrainer()
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    out = RUNS / ("dpo_smoke" if smoke else "dpo")
    sft_dir = RUNS / ("sft_smoke" if smoke else "sft") / "merged"
    fix_merged_config(sft_dir)
    model, tok = FastLanguageModel.from_pretrained(str(sft_dir), max_seq_length=2048, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=42,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth")

    rows = {s: [r for r in read_jsonl(DATA / f"pairs_{s}.jsonl") if r["dimension"] == "composite"]
            for s in ["train", "val"]}
    if smoke:
        rows = {s: v[:32] for s, v in rows.items()}
    to_ds = lambda rs: Dataset.from_dict({
        "prompt": [render_prompt(tok, r["prompt"]) for r in rs],
        "chosen": [r["chosen"].strip() + "<|im_end|>" for r in rs],
        "rejected": [r["rejected"].strip() + "<|im_end|>" for r in rs]})

    trainer = DPOTrainer(
        model=model, ref_model=None, processing_class=tok,
        train_dataset=to_ds(rows["train"]), eval_dataset=to_ds(rows["val"]),
        args=DPOConfig(output_dir=str(out / "checkpoints"), beta=beta, num_train_epochs=epochs,
                       max_steps=4 if smoke else -1, per_device_train_batch_size=4, gradient_accumulation_steps=4,
                       per_device_eval_batch_size=8, learning_rate=5e-6, warmup_ratio=0.1,
                       lr_scheduler_type="cosine", optim="adamw_8bit", logging_steps=10, eval_strategy="steps",
                       eval_steps=100, save_strategy="no", max_length=2048, max_prompt_length=1792,
                       bf16=True, seed=42, report_to="none"))
    before = trainer.evaluate()
    stats = trainer.train()
    after = trainer.evaluate()
    model.save_pretrained(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))

    keep = ["eval_loss", "eval_rewards/accuracies", "eval_rewards/margins", "eval_logps/chosen", "eval_logps/rejected"]
    result = {"n_train_pairs": len(rows["train"]), "n_val_pairs": len(rows["val"]), "beta": beta,
              "before": {k: before.get(k) for k in keep}, "after": {k: after.get(k) for k in keep},
              "train_loss": stats.training_loss, "train_runtime_s": stats.metrics["train_runtime"],
              "log_history": trainer.state.log_history}
    save_json(out / "result.json", result)
    return {k: v for k, v in result.items() if k != "log_history"}
