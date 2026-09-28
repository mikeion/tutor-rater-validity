"""Shared paths, data loading and prompt rendering.

Every stage renders text with the same two functions, so the policy, reward model and judge all see
identical strings for the same (conversation, response).
"""
import json
import re
from pathlib import Path

DATA = Path("/data")  # data/processed, mounted into the Modal image
RUNS = Path("/runs")  # Modal Volume "trm-runs"
BASE = "Qwen/Qwen3-1.7B"
DIMS = ["Mistake_Identification", "Mistake_Location", "Providing_Guidance", "Actionability", "composite"]


def read_jsonl(path):
    return [json.loads(line) for line in open(path)]


def render_prompt(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def render_full(tok, messages, response):
    return render_prompt(tok, messages) + response.strip() + "<|im_end|>\n"


def reveals_answer(completion, answer, prompt_text):
    """True if the final answer appears as a number in the tutor turn but not in the problem statement."""
    pat = rf"(?<![\d.]){re.escape(answer)}(?![\d]|\.\d)"
    question = prompt_text.split("The question is: ", 1)[-1].split("\n Student:", 1)[0]
    return bool(re.search(pat, completion.replace(",", ""))) and not re.search(pat, question.replace(",", ""))


def fix_merged_config(model_dir):
    """Drop transformers_version from a locally saved config.json.

    transformers 4.57.2 crashes loading a tokenizer from a local directory whose config records
    transformers <= 4.57.2 (tokenization_utils_base.py reads `_config.model_type` on a dict).
    """
    cfg_path = Path(model_dir) / "config.json"
    cfg = json.loads(cfg_path.read_text())
    if cfg.pop("transformers_version", None) is not None:
        cfg_path.write_text(json.dumps(cfg, indent=2))


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))
