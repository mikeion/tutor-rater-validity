"""Modal entry points for every training stage.

Run from the repo root with the personal workspace:
    MODAL_PROFILE=mikeion modal run modal_app.py::env_test

Checkpoints and run logs go to the Modal Volume "trm-runs", mounted at /runs.
"""
import json
from pathlib import Path

import modal

app = modal.App("tutor-reward-modeling")
runs = modal.Volume.from_name("trm-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("unsloth==2025.11.1", "trl==0.23.0", "transformers==4.57.2", "peft==0.21.0",
                 "torch==2.14.0", "datasets==5.0.1")  # versions resolved by the 2026-09-27 env test
)

MRBENCH = Path(__file__).parent / "data" / "raw" / "MRBench_V2.json"


def expert_examples(n):
    """Tiny SFT set for the environment test: conversation so far -> Expert tutor turn."""
    rows = []
    for conv in json.loads(MRBENCH.read_text()):
        expert = conv["anno_llm_responses"].get("Expert")
        if expert:
            rows.append({"messages": [
                {"role": "system", "content": "You are a math tutor. Respond to the student's latest message."},
                {"role": "user", "content": conv["conversation_history"]},
                {"role": "assistant", "content": expert["response"]},
            ]})
        if len(rows) == n:
            break
    return rows


@app.function(image=image, gpu="L4", volumes={"/runs": runs}, timeout=30 * 60)
def env_test(rows: list[dict]):
    import time
    from importlib.metadata import version

    from unsloth import FastLanguageModel  # must be imported before trl/transformers
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    versions = {p: version(p) for p in ["unsloth", "trl", "transformers", "peft", "torch", "datasets"]}
    print(json.dumps(versions, indent=2))
    print("GPU:", torch.cuda.get_device_name(0))

    t0 = time.time()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen3-1.7B", max_seq_length=1024, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=16, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=42)

    ds = Dataset.from_list(rows).map(
        lambda ex: {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)},
        remove_columns=["messages"])

    out = Path("/runs/env_test")
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer, train_dataset=ds,
        args=SFTConfig(output_dir=str(out / "checkpoints"), max_steps=10, per_device_train_batch_size=2,
                       learning_rate=2e-4, logging_steps=1, dataset_text_field="text", max_length=1024,
                       optim="adamw_8bit", seed=42, report_to="none"))
    stats = trainer.train()

    model.save_pretrained(str(out / "adapter"))
    result = {"versions": versions, "gpu": torch.cuda.get_device_name(0),
              "wall_seconds": round(time.time() - t0, 1), "train_loss": stats.training_loss,
              "log_history": trainer.state.log_history}
    (out / "result.json").write_text(json.dumps(result, indent=2))
    runs.commit()
    return result


@app.local_entrypoint()
def env_test_main():
    result = env_test.remote(expert_examples(50))
    losses = [h["loss"] for h in result["log_history"] if "loss" in h]
    print(f"GPU {result['gpu']}, {result['wall_seconds']}s, "
          f"loss {losses[0]:.3f} -> {losses[-1]:.3f} over {len(losses)} steps")
    print("versions:", result["versions"])
