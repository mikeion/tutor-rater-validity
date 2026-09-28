"""Stage 2: reward models. Qwen3-1.7B with a scalar head + LoRA, Bradley-Terry loss on human-preferred pairs.

One model per MRBench dimension plus a composite model (sum of the four ordinal labels, pairs with a
gap of at least 2). The Bradley-Terry objective, -log sigmoid(r_chosen - r_rejected), is the paired-
comparison model, so a reward is a latent score on a logit scale, identified up to a shift.
"""
from common import BASE, DATA, RUNS, read_jsonl, render_full, save_json


def load_rm(adapter_dir, device="cuda"):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1, torch_dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(model, str(adapter_dir)).to(device).eval()
    return model, tok


def score_texts(model, tok, texts, batch_size=16, max_length=2048):
    import torch
    scores = []
    tok.padding_side = "right"
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_length).to(model.device)
        with torch.no_grad():
            scores += model(**enc).logits[:, 0].float().tolist()
    return scores


def run(dimension, smoke=False, epochs=None):
    epochs = epochs or (2 if dimension == "composite" else 1)
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from trl import RewardConfig, RewardTrainer

    out = RUNS / ("rm_smoke" if smoke else "rm") / dimension
    tok = AutoTokenizer.from_pretrained(BASE)
    rows = {s: [r for r in read_jsonl(DATA / f"pairs_{s}.jsonl") if r["dimension"] == dimension]
            for s in ["train", "val"]}
    if smoke:
        rows = {s: v[:32] for s, v in rows.items()}
    to_ds = lambda rs: Dataset.from_dict({
        "chosen": [render_full(tok, r["prompt"], r["chosen"]) for r in rs],
        "rejected": [render_full(tok, r["prompt"], r["rejected"]) for r in rs]})

    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1, torch_dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id
    trainer = RewardTrainer(
        model=model, processing_class=tok, train_dataset=to_ds(rows["train"]), eval_dataset=to_ds(rows["val"]),
        peft_config=LoraConfig(task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.05,
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
        args=RewardConfig(output_dir=str(out / "checkpoints"), num_train_epochs=epochs, max_steps=4 if smoke else -1,
                          per_device_train_batch_size=8, gradient_accumulation_steps=2, per_device_eval_batch_size=16,
                          learning_rate=5e-5, warmup_ratio=0.05, lr_scheduler_type="cosine", logging_steps=10,
                          eval_strategy="steps", eval_steps=100, save_strategy="no", max_length=2048,
                          center_rewards_coefficient=0.01, bf16=True, gradient_checkpointing=True,
                          seed=42, report_to="none"))
    stats = trainer.train()
    metrics = trainer.evaluate()
    trainer.model.save_pretrained(str(out / "adapter"))

    # Reward scale on validation responses, used to standardize GRPO rewards.
    texts = sorted({t for r in rows["val"] for t in (render_full(tok, r["prompt"], r["chosen"]),
                                                      render_full(tok, r["prompt"], r["rejected"]))})
    s = score_texts(trainer.model.eval(), tok, texts)
    mean = sum(s) / len(s)
    sd = (sum((x - mean) ** 2 for x in s) / (len(s) - 1)) ** 0.5
    result = {"dimension": dimension, "n_train_pairs": len(rows["train"]), "n_val_pairs": len(rows["val"]),
              "val_accuracy": metrics.get("eval_accuracy"), "val_loss": metrics.get("eval_loss"),
              "train_loss": stats.training_loss, "train_runtime_s": stats.metrics["train_runtime"],
              "val_reward_mean": mean, "val_reward_sd": sd, "log_history": trainer.state.log_history}
    save_json(out / "result.json", result)
    return {k: v for k, v in result.items() if k != "log_history"}
