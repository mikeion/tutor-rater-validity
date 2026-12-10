PYTHON ?= python3

.PHONY: check data baselines

# Compile every module and run the tests (the data tests are skipped until `make data`).
check:
	$(PYTHON) -m py_compile modal_app.py train/*.py eval/*.py data/*.py
	$(PYTHON) -m pytest tests -q

# Download MRBench and build the paired comparisons.
data:
	$(PYTHON) data/download.py
	$(PYTHON) data/prepare_data.py

# The no-GPU checks: length and which-tutor baselines, then reward model vs the which-tutor guess.
baselines:
	$(PYTHON) eval/validity_extra.py | tee results/eval/baselines.txt
	$(PYTHON) eval/source_baseline_check.py | tee results/eval/source_baseline.txt
