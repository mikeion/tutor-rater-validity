"""GPU stages, run on Modal (cloud GPUs billed per second). Run from the repo root after `make data`:

    modal run modal_app.py::rm [--smoke]              train the five reward models (one L4 GPU each)
    modal run modal_app.py::judge_validity [--smoke]  judge and reward models on the test pairs -> validity.json
    modal run modal_app.py::validity_extra [--smoke]  per-pair results, baselines, by-tutor accuracy, correlations

--smoke runs each stage on a few pairs to check the wiring before a full run.
Adapters and result JSON go to the Modal Volume "trv-runs"; copy them into results/ with
    modal volume get trv-runs <path> results/<path>
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).parent
app = modal.App("tutor-rater-validity")
runs = modal.Volume.from_name("trv-runs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    # The environment the reported results were produced in (it also served training code not included here).
    .pip_install("unsloth==2025.11.1", "trl==0.23.0", "transformers==4.57.2", "peft==0.21.0",
                 "torch==2.14.0", "datasets==5.0.1")
    .env({"DATA_DIR": "/data", "RUNS_DIR": "/runs", "PYTHONPATH": "/root"})
    .add_local_dir(ROOT / "data" / "processed", "/data")
    .add_local_dir(ROOT / "train", "/root/train")
    .add_local_dir(ROOT / "eval", "/root/eval")
)
VOL = {"/runs": runs}

# These modules import torch and transformers, which are installed only in the image. Modal runs the imports in
# this block inside the container and skips them on the laptop that launches the job.
with image.imports():
    from eval.judge import validity as run_judge_validity
    from eval.validity_extra import run as run_validity_extra
    from train.reward_model import run as train_reward_model


@app.function(image=image, gpu="L4", volumes=VOL, timeout=3 * 3600)
def rm_remote(dimension: str, smoke: bool):
    """Train one reward model on an L4 GPU and save it to the volume."""
    result = train_reward_model(dimension, smoke=smoke)
    runs.commit()
    return result


@app.function(image=image, gpu="L40S", volumes=VOL, timeout=3 * 3600)
def judge_validity_remote(smoke: bool):
    """Judge and reward models on the test pairs, on an L40S GPU; writes validity.json."""
    result = run_judge_validity(smoke=smoke)
    runs.commit()
    return result


@app.function(image=image, gpu="L40S", volumes=VOL, timeout=3 * 3600)
def validity_extra_remote(smoke: bool):
    """Per-pair results, guesses, agreement by tutor and correlations, on an L40S GPU."""
    result = run_validity_extra(smoke=smoke)
    runs.commit()
    return result


def _show(result):
    """Print a stage's returned summary."""
    print(json.dumps(result, indent=1, default=str))


@app.local_entrypoint()
def rm(smoke: bool = False):
    """Train the five reward models in parallel (only the composite with --smoke)."""
    dims = ["composite"] if smoke else ["composite", "Mistake_Identification", "Mistake_Location",
                                        "Providing_Guidance", "Actionability"]
    _show(list(rm_remote.starmap([(d, smoke) for d in dims])))


@app.local_entrypoint()
def judge_validity(smoke: bool = False):
    """Run the judge_validity stage and print its summary."""
    _show(judge_validity_remote.remote(smoke))


@app.local_entrypoint()
def validity_extra(smoke: bool = False):
    """Run the validity_extra stage and print its summary."""
    _show(validity_extra_remote.remote(smoke))
