#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /etc/profile.d/ssh-init.sh >/dev/null 2>&1
mapfile -t job_ids < <(/usr/bin/python - "$project_dir/validation/gpu_run_current.json" <<'PY'
import json,sys
for job in json.load(open(sys.argv[1]))['jobs']:
    print(job['job_id'])
PY
)
rjob get "${job_ids[@]}" --namespace=ailab-ai4chem
/usr/bin/python - "$project_dir/validation/gpu_run_current.json" <<'PY'
import json,sys
from pathlib import Path
data=json.load(open(sys.argv[1]))
for job in data['jobs']:
    root=Path(job['output'])
    print(job['job_id'])
    status=root/'status.json'
    print(status.read_text() if status.exists() else 'Worker status not yet available')
    print('Log:',root/'run.log')
log=Path(data['cache_log'])
if log.exists():
    print('Cache progress:')
    print('\n'.join(log.read_text().splitlines()[-2:]))
PY
