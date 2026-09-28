"""Stage 1: SFT policy. Qwen3-1.7B QLoRA on MathDial teacher turns; loss on the tutor turn only.

Saves the LoRA adapter and a merged 16-bit model (runs/sft/merged) that DPO and GRPO start from, so
their KL reference (adapter disabled) is the SFT policy rather than the untuned base.
"""
from common import BASE, DATA, RUNS, fix_merged_config, read_jsonl, render_full, save_json


def run(smoke=False, epochs=1):
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    out = RUNS / ("sft_smoke" if smoke else "sft")
    train = read_jsonl(DATA / "sft_train.jsonl")
    val = read_jsonl(DATA / "sft_val.jsonl")[:400]
    if smoke:
        train, val = train[:64], val[:16]

    model, tok = FastLanguageModel.from_pretrained(BASE, max_seq_length=2048, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=32, lora_alpha=32, lora_dropout=0, bias="none", random_state=42,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth")
    to_ds = lambda rows: Dataset.from_dict(
        {"text": [render_full(tok, r["prompt"], r["completion"][0]["content"]) for r in rows]})

    trainer = SFTTrainer(
        model=model, processing_class=tok, train_dataset=to_ds(train), eval_dataset=to_ds(val),
        args=SFTConfig(output_dir=str(out / "checkpoints"), num_train_epochs=epochs, max_steps=5 if smoke else -1,
                       per_device_train_batch_size=8, gradient_accumulation_steps=2, per_device_eval_batch_size=8,
                       learning_rate=2e-4, warmup_ratio=0.05, lr_scheduler_type="cosine", weight_decay=0.01,
                       optim="adamw_8bit", logging_steps=10, eval_strategy="steps", eval_steps=200,
                       save_strategy="no", dataset_text_field="text", max_length=2048, bf16=True, seed=42,
                       report_to="none"))
    trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\n",
                                      response_part="<|im_start|>assistant\n")
    base_loss = trainer.evaluate()["eval_loss"]
    stats = trainer.train()
    final_loss = trainer.evaluate()["eval_loss"]

    model.save_pretrained(str(out / "adapter"))
    tok.save_pretrained(str(out / "adapter"))
    model.save_pretrained_merged(str(out / "merged"), tok, save_method="merged_16bit")
    fix_merged_config(out / "merged")
    result = {"n_train": len(train), "n_val": len(val), "eval_loss_base": base_loss, "eval_loss_sft": final_loss,
              "train_loss": stats.training_loss, "train_runtime_s": stats.metrics["train_runtime"],
              "log_history": trainer.state.log_history}
    save_json(out / "result.json", result)
    return {k: v for k, v in result.items() if k != "log_history"}
