"""Download the two MRBench files this project uses into data/raw/.

Source: https://github.com/kaushal0494/UnifyingAITutorEvaluation (Maurya et al., NAACL 2025; BEA 2025 shared task).
The data are not copied into this repository because the source repository has no license file.
The SHA-256 hashes are those of the files the reported results were computed from.

Run from the repository root: python -m data.download
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).parent / "raw"
BASE_URL = "https://raw.githubusercontent.com/kaushal0494/UnifyingAITutorEvaluation/main"
# Local name: (path in the source repository, SHA-256 of the file the reported results used)
FILES = {
    "mrbench_v3_devset.json": ("BEA_Shared_Task_2025_Datasets/mrbench_v3_devset.json",
                               "a395feab801de50d44b73e1e9b88f84824a1f1d92e15ae86842d90c2b6dbf33c"),
    "MRBench_V2.json": ("MRBench/MRBench_V2.json",
                        "a8792225075533d15c23e1c903d0c649f19708ee93f5c3d8267eaa6ab623aac1"),
}


def main():
    """Download any file not already in data/raw/, then stop if a file's hash differs from the expected one."""
    RAW.mkdir(exist_ok=True)
    differs = []
    for name, (remote, expected) in FILES.items():
        path = RAW / name
        if not path.exists():
            urllib.request.urlretrieve(f"{BASE_URL}/{remote}", path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{name}: {'matches' if digest == expected else 'DIFFERS from'} the file the reported results used")
        if digest != expected:
            differs.append(name)
    if differs:
        sys.exit(f"Stopping: {', '.join(differs)} changed upstream, so the pairs would not match the reported results.")


if __name__ == "__main__":
    main()
