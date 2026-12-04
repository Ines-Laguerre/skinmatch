#!/usr/bin/env bash
# Lance Airflow en local (scheduler + interface sur http://localhost:8080), installé par :
#   uv tool install "apache-airflow==3.4.0" --with-executables-from apache-airflow-core --python 3.12 \
#     -c https://raw.githubusercontent.com/apache/airflow/constraints-3.4.0/constraints-3.12.txt
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export AIRFLOW_HOME="$REPO_ROOT/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$REPO_ROOT/airflow/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export GLOWUP_REPO_ROOT="$REPO_ROOT"
exec airflow standalone
