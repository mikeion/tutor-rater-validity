PYTHON ?= python3

.PHONY: check data results figure

# Compile every module and run the tests (the data tests are skipped until `make data`).
check:
	$(PYTHON) -m py_compile modal_app.py train/*.py eval/*.py data/*.py
	$(PYTHON) -m pytest tests -q

# Download MRBench and build the paired comparisons.
data:
	$(PYTHON) data/download.py
	$(PYTHON) data/prepare_data.py

# Every reported statistic, without a GPU, from the saved per-pair results: writes report.json and report.txt.
results:
	$(PYTHON) eval/report.py > results/eval/report.txt

# The two README figures (needs matplotlib).
figure:
	$(PYTHON) eval/figure.py
