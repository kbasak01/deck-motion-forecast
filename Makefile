PY ?= .venv/bin/python
WORKERS ?= 8
CONFIGS = configs/experiment

.PHONY: corpus checkpoints train evaluate conformal transfer latency tables

corpus:       ## simulate the 2304 realizations (1.1 GB)
	$(PY) scripts/generate_corpus.py --workers $(WORKERS)

checkpoints:  ## download the trained weights
	mkdir -p artifacts/checkpoints
	gh release download v1.0 --repo kbasak01/deck-motion-forecast --pattern '*.tar.gz' --dir artifacts --clobber
	for f in artifacts/checkpoints-*.tar.gz; do tar -xzf $$f -C artifacts/checkpoints; done

train:        ## fit everything from scratch
	$(PY) scripts/train.py --config $(CONFIGS)/deep.yaml --results-dir results/accuracy
	$(PY) scripts/train.py --config $(CONFIGS)/probabilistic.yaml --results-dir results/intervals
	$(PY) scripts/train.py --config $(CONFIGS)/baselines_imu.yaml --results-dir results/imu

evaluate:     ## score the checkpoints; closed-form models are re-solved
	$(PY) scripts/evaluate.py --config $(CONFIGS)/deep.yaml --results-dir results/accuracy
	$(PY) scripts/evaluate.py --config $(CONFIGS)/probabilistic.yaml --results-dir results/intervals
	$(PY) scripts/train.py --config $(CONFIGS)/residual_interval.yaml --results-dir results/residual_interval

conformal:    ## calibrate the interval heads and re-score them
	$(PY) scripts/conformal.py

transfer:     ## MSS cross-check; needs results/accuracy/baselines_by_cell.csv from `make evaluate`
	bash scripts/fetch_mss.sh
	$(PY) scripts/mss_export.py
	$(PY) scripts/mss_compare.py
	$(PY) scripts/mss_evaluate.py

latency:      ## ONNX export, parity check and latency sweep (NVIDIA GPU)
	$(PY) scripts/benchmark.py

tables:       ## results/tables and results/figures from the CSVs
	$(PY) scripts/make_tables.py
	$(PY) scripts/make_figures.py
