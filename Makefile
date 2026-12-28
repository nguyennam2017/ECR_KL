# Reproduction entry points for ECR-KL. Run `make help` for a summary.
SHELL   := /bin/bash
PYTHON  ?= python
WORKERS ?= 4
DATA_URL ?= https://github.com/nguyennam2017/ECR_KL/releases/download/v1.0/ECR-KL_serial_studies_results.zip

.DEFAULT_GOAL := help
.PHONY: help install install-dev example compare tables serial-tables checks smoke test ci \
        replay-policy replay-refresh rerun-repair rerun-repair-large rerun-policy rerun-serial data clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "} {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install the pinned dependencies and the reference package (editable)
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps

install-dev: install ## Also install the test and formatting tools
	$(PYTHON) -m pip install -r requirements-dev.txt

## ---- Rebuild results from the saved runs (no simulation) ----

tables: ## Rebuild Tables 2, 6-9, 19-21 and Figures 2-3 from saved runs (< 1 min)
	bash scripts/reproduce_from_records.sh

serial-tables: ## Rebuild Tables 10-18, 22-25 from the serial-study archive (run `make data` first)
	cd serial_studies && \
	for s in held_out legacy gap; do $(PYTHON) code/summarize_adaptive_revision.py --study $$s; done && \
	$(PYTHON) code/analyze_stress_robustness.py && \
	$(PYTHON) code/summarize_experiments.py --config configs/full_order_end_to_end.json --results results/full_order_end_to_end && \
	$(PYTHON) code/make_adaptive_figures.py && \
	$(PYTHON) code/make_stress_figures.py

data: ## Download and unpack the serial-study run records (69 MB)
	curl -L --fail -o ECR-KL_serial_studies_results.zip $(DATA_URL)
	cd serial_studies && unzip -q -o ../ECR-KL_serial_studies_results.zip
	cd serial_studies/results && sha256sum -c --quiet SHA256SUMS.txt && echo "Serial-study records verified."

## ---- Reference implementation ----

example: ## Run the quick-start example of the reference package
	$(PYTHON) examples/quickstart.py

compare: ## Compare ECR-KL with the baselines and check them against the C++ engines
	$(PYTHON) examples/compare_with_engines.py

## ---- Checks ----

test: ## Run the test suite (paper numbers, frozen sources, table rebuilds)
	$(PYTHON) -m pytest

checks: ## Run the exhaustive small-matroid and core-policy checks (about 1 min)
	bash scripts/check_core_and_structure.sh

smoke: ## Compile the serial-study engines and run short trajectories
	cd serial_studies && bash scripts/smoke_test.sh

ci: test checks smoke ## Everything the continuous-integration workflow runs

## ---- Replays and reruns (long) ----

replay-policy: ## Replay all 1152 policy-comparison runs (about 15 min with 8 workers)
	$(PYTHON) validation/code/reproduce_recorded.py --workers $(WORKERS)

replay-refresh: ## Replay all 512 refresh-study runs (about 10 min with 4 workers)
	$(PYTHON) refresh_study/code/replay_followup.py --workers $(WORKERS)

rerun-repair: ## Rerun the planted-error study for d <= 16 (about 20 min, one core)
	$(PYTHON) repair_study/code/run_repair.py

rerun-repair-large: ## Rerun the planted-error study for d = 32 (about 25 min, one core)
	$(PYTHON) repair_study/code/run_repair_large.py

rerun-policy: ## Rerun one serial-study policy, e.g. `make rerun-policy POLICY=maub` (MAUB: about 2 min with 2 workers)
	@test -n "$(POLICY)" || (echo "Usage: make rerun-policy POLICY=<name>, e.g. POLICY=maub" && exit 1)
	PYTHON=$(PYTHON) bash scripts/rerun_policy.sh $(POLICY) $(WORKERS)

rerun-serial: ## Rerun all serial studies from scratch (hours)
	cd serial_studies && WORKERS=$(WORKERS) bash scripts/reproduce_all.sh

clean: ## Remove compiled engines, caches, and replay outputs
	find . -name '__pycache__' -prune -exec rm -rf {} +
	rm -f policy_comparison/results/product_engine policy_comparison/results/flag_greedy
	rm -f refresh_study/results/refresh_engine repair_study/results*/repair_engine
	rm -rf validation/results/full_replay refresh_study/replay
	rm -f serial_studies/code/simulator serial_studies/code/simulator_v148 serial_studies/code/simulator_v149
	rm -f ECR-KL_serial_studies_results.zip
	rm -rf build
