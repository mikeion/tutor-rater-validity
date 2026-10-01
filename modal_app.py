"""Modal entry points for every stage (plan: docs/plans/2026-09-27-sft-rm-dpo-grpo/plan.md).

Run from the repo root with the personal workspace, e.g.
    MODAL_PROFILE=mikeion modal run modal_app.py::sft [--smoke]
    MODAL_PROFILE=mikeion modal run modal_app.py::rm [--smoke]
    MODAL_PROFILE=mikeion modal run modal_app.py::dpo [--smoke]
    MODAL_PROFILE=mikeion modal run modal_app.py::grpo [--smoke]
    MODAL_PROFILE=mikeion modal run modal_app.py::judge_validity [--smoke]
    MODAL_PROFILE=mikeion modal run modal_app.py::policy_eval [--smoke]
    MODAL_PROFILE=mikeion modal run modal_app.py::validity_extra [--smoke]

Checkpoints, merged models and result JSON go to the Modal Volume "trm-runs" (mounted at /runs).
"""
import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).parent
app = modal.App("tutor-reward-modeling")
runs = modal.Volume.from_name("trm-runs", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("unsloth==2025.11.1", "trl==0.23.0", "transformers==4.57.2", "peft==0.21.0",
                 "torch==2.14.0", "datasets==5.0.1")  # versions resolved by the 2026-09-27 env test
    .add_local_dir(ROOT / "data" / "processed", "/data")
    .add_local_dir(ROOT / "train", "/root/train")
    .add_local_dir(ROOT / "eval", "/root/eval")
)
VOL = {"/runs": runs}


def _path():
    sys.path[:0] = ["/root/train", "/root/eval"]


@app.function(image=image, gpu="L4", volumes=VOL, timeout=4 * 3600)
def sft_remote(smoke: bool):
    _path()
    import sft
    result = sft.run(smoke=smoke)
    runs.commit()
    return result


@app.function(image=image, gpu="L4", volumes=VOL, timeout=3 * 3600)
def rm_remote(dimension: str, smoke: bool):
    _path()
    import reward_model
    result = reward_model.run(dimension, smoke=smoke)
    runs.commit()
    return result


@app.function(image=image, gpu="L40S", volumes=VOL, timeout=4 * 3600)
def dpo_remote(smoke: bool):
    _path()
    import dpo
    result = dpo.run(smoke=smoke)
    runs.commit()
    return result


@app.cls(image=image, gpu="L4", volumes=VOL, timeout=6 * 3600, scaledown_window=300)
class RewardServer:
    """Reward model served in its own container. The policy container imports Unsloth, which patches
    Qwen3 attention globally and breaks a plain-transformers Qwen3 reward model loaded alongside it."""
    rm_dir: str = modal.parameter()

    @modal.enter()
    def load(self):
        _path()
        from reward_model import load_rm
        self.model, self.tok = load_rm(Path(self.rm_dir) / "adapter")

    @modal.method()
    def score(self, texts: list[str]) -> list[float]:
        from reward_model import score_texts
        return score_texts(self.model, self.tok, texts)


def _rm_dir(smoke):
    return f"/runs/{'rm_smoke' if smoke else 'rm'}/composite"


@app.function(image=image, gpu="L40S", volumes=VOL, timeout=6 * 3600)
def grpo_remote(condition: str, smoke: bool):
    _path()
    import grpo
    server = RewardServer(rm_dir=_rm_dir(smoke))
    result = grpo.run(condition, smoke=smoke, scorer=server.score.remote)
    runs.commit()
    return result


@app.function(image=image, gpu="L40S", volumes=VOL, timeout=3 * 3600)
def judge_validity_remote(smoke: bool):
    _path()
    import judge
    result = judge.validity(smoke=smoke)
    runs.commit()
    return result


@app.function(image=image, gpu="L40S", volumes=VOL, timeout=5 * 3600)
def policy_eval_remote(smoke: bool):
    _path()
    import policy_eval
    result = policy_eval.run(smoke=smoke)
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
def sft(smoke: bool = False):
    _show(sft_remote.remote(smoke))


@app.local_entrypoint()
def rm(smoke: bool = False):
    dims = ["composite"] if smoke else ["composite", "Mistake_Identification", "Mistake_Location",
                                        "Providing_Guidance", "Actionability"]
    _show(list(rm_remote.starmap([(d, smoke) for d in dims])))


@app.local_entrypoint()
def dpo(smoke: bool = False):
    _show(dpo_remote.remote(smoke))


@app.local_entrypoint()
def grpo(smoke: bool = False):
    conds = ["rm_only"] if smoke else ["rm_only", "rm_plus_reveal_penalty"]
    _show(list(grpo_remote.starmap([(c, smoke) for c in conds])))


@app.local_entrypoint()
def judge_validity(smoke: bool = False):
    _show(judge_validity_remote.remote(smoke))


@app.local_entrypoint()
def policy_eval(smoke: bool = False):
    _show(policy_eval_remote.remote(smoke))


@app.local_entrypoint()
def validity_extra(smoke: bool = False):
    _show(validity_extra_remote.remote(smoke))
