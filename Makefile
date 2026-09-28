PYTHON ?= python3

check:
	$(PYTHON) -m py_compile modal_app.py train/*.py eval/*.py data/*.py
	$(PYTHON) -m pytest tests -q

data:
	$(PYTHON) data/prepare_data.py
