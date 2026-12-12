PY ?= python

.PHONY: install data data-secom data-wm811k wm811k-convert phase1 phase2 phase3 phase4 phase5 app test lint clean

install:
	$(PY) -m pip install -e ".[dev,app]"

data: data-secom

data-secom:
	$(PY) -m semiyield.data.download configs/secom.yaml

# WM-811K cannot be downloaded automatically (Kaggle login required). See README.
data-wm811k:
	@test -f data/raw/wm811k/LSWMD.pkl || (echo "Place LSWMD.pkl in data/raw/wm811k/ first (see README)"; exit 1)

# One-time conversion. Run this in an environment with pandas 1.x (see README).
wm811k-convert:
	PYTHONPATH=src $(PY) -m semiyield.wafer.convert --src data/raw/wm811k/LSWMD.pkl --dst data/raw/wm811k/labeled_wafers.pkl

phase1:
	$(PY) -m semiyield.spc.run --config configs/secom.yaml --out reports/phase1

phase2:
	$(PY) -m semiyield.multivariate.run --out reports/phase2

phase3:
	$(PY) -m semiyield.models.run --out reports/phase3

phase4:
	$(PY) -m semiyield.rca.run --out reports/phase4

phase5:
	$(PY) -m semiyield.wafer.run --path data/raw/wm811k/labeled_wafers.pkl --out reports/phase5

app:
	streamlit run app/streamlit_app.py

test:
	$(PY) -m pytest

lint:
	ruff check src tests app
	mypy

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist src/*.egg-info
