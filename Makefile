PYTHON    ?= python3
ARGS      ?=

REAL_DATASET_URL  ?= "https://stream-web-stanford.s3.eu-north-1.amazonaws.com/example1.dat"
SYNTHETIC_DATASET_URL  ?= "https://stream-web-stanford.s3.eu-north-1.amazonaws.com/example2.dat"

DATASET_URL ?=
K           ?=

install:
	$(PYTHON) -m pip install -r requirements.txt

run-default: install
	$(PYTHON) evaluation.py --dataset-url=$(REAL_DATASET_URL)

run: install
	$(PYTHON) evaluation.py --dataset-url=$(DATASET_URL) --k=$(K)

run-synthetic: install
	$(PYTHON) evaluation.py --dataset-url=$(SYNTHETIC_DATASET_URL)

exp: install
	for k in 2 3 4 5 6 7; do \
		$(PYTHON) evaluation.py --dataset-url=$(REAL_DATASET_URL) --k=$$k; \
	done
	for k in 2 3 4 5 6 7; do \
		$(PYTHON) evaluation.py --dataset-url=$(SYNTHETIC_DATASET_URL) --k=$$k; \
	done
