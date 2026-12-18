#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /etc/profile.d/ssh-init.sh >/dev/null 2>&1
mapfile -t ids < <(/usr/bin/python - "$project_dir/validation/temporal_gpu_current.json" <<'PY'
import json,sys
for job in json.load(open(sys.argv[1]))['jobs']:print(job['job_id'])
PY
)
rjob get "${ids[@]}" --namespace=ailab-ai4chem
/usr/bin/python - "$project_dir/validation/temporal_gpu_current.json" <<'PY'
import json,sys
from pathlib import Path
for job in json.load(open(sys.argv[1]))['jobs']:
    root=Path(job['output']);print(job['job_id'])
    f=root/'status.json';print(f.read_text() if f.exists() else 'Worker not started')
    f=root/'pretraining/metrics.jsonl'
    if f.exists():
        lines=f.read_text().splitlines()
        if lines:print('LATEST METRICS',lines[-1])
    print('Log:',root/'run.log')
PY
