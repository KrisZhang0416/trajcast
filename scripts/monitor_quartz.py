#!/usr/bin/env python3
"""Read live shared-file evidence without starting or changing any job."""
import json
from pathlib import Path

project=Path(__file__).resolve().parents[1]
plan=json.loads((project/'validation/quartz_study_plan.json').read_text())
for seed in plan['seeds']:
    root=Path(plan['root'])/f'seed{seed}'
    result={'seed':seed,'output':str(root)}
    for name in ['job-id.txt','status.json','pilot_passed.json']:
        path=root/name
        if path.exists():result[name]=json.loads(path.read_text()) if name.endswith('.json') else path.read_text().strip()
    result['cases']={}
    for case in plan['four_cases']:
        case_info={}
        for phase,folder in [('pilot',root/'pilot'/case),('training',root/case)]:
            metrics=folder/'metrics.jsonl'
            if metrics.exists():
                rows=metrics.read_text().splitlines()
                if rows:
                    try:case_info[phase]=json.loads(rows[-1])
                    except json.JSONDecodeError:case_info[phase]={'partial_write':True}
        assessment=root/f'assessment_{case}'
        for name in ['test_errors.json','progress.json','assessment_complete.json']:
            if (assessment/name).exists():
                value=json.loads((assessment/name).read_text())
                if name=='assessment_complete.json':value={key:value[key] for key in ['completed','short_passed','total','structure_l1_vs_reference']}
                case_info[name]=value
        result['cases'][case]=case_info
    print(json.dumps(result,indent=2))
