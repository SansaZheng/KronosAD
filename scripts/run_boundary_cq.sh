#!/usr/bin/env bash
set -euo pipefail
stage=${1:?env, smoke or dataset}
: "${CQ_OUTPUT_DIR:?CQ-managed output directory is required}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export MPLCONFIGDIR="$CQ_OUTPUT_DIR/mpl-cache"
mkdir -p "$CQ_OUTPUT_DIR"
python -m pip install --no-cache-dir -q -r requirements-knowledge-boundary.txt
trap 'for kb_log in tests.txt progress.log; do if [[ -f "$CQ_OUTPUT_DIR/$kb_log" ]]; then tail -n 100 "$CQ_OUTPUT_DIR/$kb_log" >&2; fi; done' ERR
if [[ "$stage" == env ]]; then
  python -m pytest tests/test_knowledge_boundary.py tests/test_boundary_evidence.py tests/test_anomaly.py tests/test_supervised_data.py tests/test_transaction_data.py tests/test_ieee_cis_local.py tests/test_unsupervised_benchmark.py -q > "$CQ_OUTPUT_DIR/tests.txt" 2>&1
  python - <<'PY' > "$CQ_OUTPUT_DIR/env.json"
import json,platform,torch,subprocess,importlib.metadata
from knowledge_boundary.core import source_commit,source_fingerprints
print(json.dumps(dict(status='passed',python=platform.python_version(),source_commit=source_commit(),source_fingerprints=source_fingerprints(),torch=torch.__version__,numpy=importlib.metadata.version('numpy')),indent=2))
PY
  exit 0
fi
device=${KB_DEVICE:-cuda}
if [[ "$device" == cuda ]]; then
  python - <<'PY' > "$CQ_OUTPUT_DIR/gpu.json"
import torch,json
assert torch.cuda.is_available(),'CQ assigned GPU is unavailable'
print(json.dumps(dict(device=torch.cuda.get_device_name(),memory_bytes=torch.cuda.get_device_properties(0).total_memory),indent=2))
PY
fi
if [[ "$stage" == smoke ]]; then
  python -u -m knowledge_boundary.experiment --dataset sd_stock --seeds 42 --base-steps 5 --cnn-steps 5 --kan-steps 5 --phase qualification --device "$device" --output "$CQ_OUTPUT_DIR/experiment" > "$CQ_OUTPUT_DIR/progress.log" 2>&1
  python -u -m knowledge_boundary.qualify --weights "$CQ_OUTPUT_DIR/experiment/weights/Kronos-mini" --output "$CQ_OUTPUT_DIR/actual_shape.json" --device "$device" >> "$CQ_OUTPUT_DIR/progress.log" 2>&1
else
  python -u -m knowledge_boundary.experiment --dataset "$stage" --device "$device" --output "$CQ_OUTPUT_DIR/experiment" > "$CQ_OUTPUT_DIR/progress.log" 2>&1
  python -u -m knowledge_boundary.verify "$CQ_OUTPUT_DIR/experiment" --output "$CQ_OUTPUT_DIR/experiment/verification.json" >> "$CQ_OUTPUT_DIR/progress.log" 2>&1
fi
python - <<'PY' > "$CQ_OUTPUT_DIR/artifact_size.json"
import os,json,pathlib
root=pathlib.Path(os.environ['CQ_OUTPUT_DIR'])
size=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
print(json.dumps(dict(uncompressed_bytes=size,private_scores=True)))
PY
