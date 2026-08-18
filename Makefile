.PHONY: install test lint fmt local-mlflow-up local-mlflow-down deploy-workflow snowflake-setup smoke

PY ?= python

install:
	pip install -r requirements.txt

test:
	pytest -q

lint:
	python -m compileall -q src tests

fmt:
	python -m compileall -q src

local-mlflow-up:
	docker compose up -d
	@echo "mlflow ui at http://localhost:5000"

local-mlflow-down:
	docker compose down

snowflake-setup:
	snowsql -f sql/snowflake_setup.sql

deploy-workflow:
	databricks bundle deploy --target prod

run-features:
	python -m src.features.register_databricks_fs --catalog telco_ml --schema churn --table churn_features_gold --source TELCO.FEATURES.CUSTOMER_FEATURES

run-train:
	python -m src.train.train_churn --config configs/prod.yaml --run-name manual_$(shell date +%Y%m%d_%H%M)

promote-prod:
	python -m src.train.register_model --model-name telco_churn_xgb --stage Production --experiment /Users/svc_ml/telco_churn

smoke:
	python -m src.serve.client_smoke --endpoint churn-scoring-dev

smoke-local:
	$(PY) scripts/local_smoke.py
