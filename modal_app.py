"""GPU stages, run on Modal (cloud GPUs billed per second). Run from the repo root after `make data`:

    modal run modal_app.py::rm [--smoke]              train the five reward models (one L4 GPU each)
    modal run modal_app.py::judge_validity [--smoke]  judge and reward models on the test pairs -> validity.json
    modal run modal_app.py::validity_extra [--smoke]  per-pair results, baselines, by-tutor accuracy, correlations

--smoke runs each stage on a few pairs to check the wiring before a full run.
Adapters and result JSON go to the Modal Volume "trv-runs"; copy them into results/ with
    modal volume get trv-runs <path> results/<path>
"""
import json
import sys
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
    .env({"DATA_DIR": "/data", "RUNS_DIR": "/runs"})
    .add_local_dir(ROOT / "data" / "processed", "/data")
    .add_local_dir(ROOT / "train", "/root/train")
    .add_local_dir(ROOT / "eval", "/root/eval")
)
VOL = {"/runs": runs}


def _path():
    sys.path[:0] = ["/root/train", "/root/eval"]


@app.function(image=image, gpu="L4", volumes=VOL, timeout=3 * 3600)
def rm_remote(dimension: str, smoke: bool):
    _path()
    import reward_model
    result = reward_model.run(dimension, smoke=smoke)
    runs.commit()
    return result


@app.function(image=image, gpu="L40S", volumes=VOL, timeout=3 * 3600)
def judge_validity_remote(smoke: bool):
    _path()
    import judge
    result = judge.validity(smoke=smoke)
    runs.commit()
    return result


@app.function(image=image, gpu="L40S", volumes=VOL, timeout=3 * 3600)
def validity_extra_remote(smoke: bool):
    _path()
    import validity_extra
    result = validity_extra.run(smoke=smoke)
    runs.commit()
    return result


def _show(result):
    print(json.dumps(result, indent=1, default=str))


@app.local_entrypoint()
def rm(smoke: bool = False):
    dims = ["composite"] if smoke else ["composite", "Mistake_Identification", "Mistake_Location",
                                        "Providing_Guidance", "Actionability"]
    _show(list(rm_remote.starmap([(d, smoke) for d in dims])))


@app.local_entrypoint()
def judge_validity(smoke: bool = False):
    _show(judge_validity_remote.remote(smoke))


@app.local_entrypoint()
def validity_extra(smoke: bool = False):
    _show(validity_extra_remote.remote(smoke))
