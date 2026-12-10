"""Shared constants, paths, data loading and prompt rendering.

The reward model and the judge render text with the same functions, so both see identical strings for the
same (conversation, response).

DATA_DIR and RUNS_DIR default to data/processed and runs/ in this repository; modal_app.py sets them to the
paths mounted in the cloud container.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data" / "processed"))
RUNS = Path(os.environ.get("RUNS_DIR", ROOT / "runs"))
BASE = "Qwen/Qwen3-1.7B"
QUALITIES = ["Mistake_Identification", "Mistake_Location", "Providing_Guidance", "Actionability"]
DIMS = QUALITIES + ["composite"]  # composite = sum of the four ratings, 0 to 8
ORDINAL = {"Yes": 2, "To some extent": 1, "No": 0}


def read_jsonl(path):
    return [json.loads(line) for line in open(path)]


def render_prompt(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def render_full(tok, messages, response):
    return render_prompt(tok, messages) + response.strip() + "<|im_end|>\n"


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))
