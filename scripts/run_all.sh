#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest -q
python scripts/build_notebook.py
python - <<'PY'
import nbformat
from nbclient import NotebookClient
p = "notebooks/ga_kospi200.ipynb"
nb = nbformat.read(p, as_version=4)
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": "notebooks"}}).execute()
nbformat.write(nb, p)
PY
