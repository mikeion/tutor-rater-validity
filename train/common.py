"""Constants, file locations and small helpers shared by the data, training and evaluation code.

The reward model and the judge build their input text with the two render functions below, so both models see
the same string for the same conversation and message.

DATA and RUNS default to data/processed and runs/ in this repository. On Modal, modal_app.py points them at the
folders mounted in the cloud container through the DATA_DIR and RUNS_DIR environment variables.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data" / "processed"))
RUNS = Path(os.environ.get("RUNS_DIR", ROOT / "runs"))

# The base model the reward models are fine-tuned from.
BASE = "Qwen/Qwen3-1.7B"

# The four rated qualities, plus the composite score (the sum of the four ratings, 0 to 8).
QUALITIES = ["Mistake_Identification", "Mistake_Location", "Providing_Guidance", "Actionability"]
DIMS = QUALITIES + ["composite"]

# Each rating as a number, so two ratings can be compared and four can be summed.
ORDINAL = {"Yes": 2, "To some extent": 1, "No": 0}


def read_jsonl(path):
    """Read a file with one JSON object per line into a list of dicts."""
    with open(path) as f:
        return [json.loads(line) for line in f]


def save_json(path, obj):
    """Write obj to path as indented JSON, creating the folder first if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))


def render_prompt(tok, messages):
    """The chat-formatted text a model reads before the tutor's message.

    messages is the system instruction and the conversation so far. Qwen3's thinking mode is turned off, so the
    text ends where the tutor's reply would begin.
    """
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def render_full(tok, messages, response):
    """The conversation followed by one tutor message, as a single string. This is what the reward model scores."""
    return render_prompt(tok, messages) + response.strip() + "<|im_end|>\n"
