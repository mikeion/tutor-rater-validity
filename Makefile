PYTHON ?= python3

.PHONY: check data results figure

# Compile every module and run the tests (the data tests are skipped until `make data`).
# Every command runs from the repository root, where data/, train/ and eval/ are importable packages.
check:
	$(PYTHON) -m py_compile modal_app.py train/*.py eval/*.py data/*.py
	$(PYTHON) -m pytest -q

# Download MRBench and build the paired comparisons.
data:
	$(PYTHON) -m data.download
	$(PYTHON) -m data.prepare_data

# Every reported statistic, without a GPU, from the saved per-pair results: writes report.json and report.txt.
results:
	$(PYTHON) -m eval.report > results/eval/report.txt

# The two README figures (needs matplotlib).
figure:
	$(PYTHON) -m eval.figure
