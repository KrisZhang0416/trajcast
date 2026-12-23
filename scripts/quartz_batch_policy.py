"""Auditable common batch selection across all four allocated devices."""
import statistics


def select_common(reports, target=90., headroom=.15):
    if len(reports)!=4 or any(not r.get('complete') for r in reports):
        return {'status':'waiting_for_four_reports','reports':len(reports)}
    choices=[]
    keys=set.intersection(*[{(c['batch_size'],c['workers']) for c in r['candidates'] if c.get('status')=='passed'} for r in reports])
    for batch,workers in sorted(keys):
        cards=[]
        for report in reports:
            row=next(c for c in report['candidates'] if (c['batch_size'],c['workers'])==(batch,workers))
            if row['peak_reserved_bytes']>(1-headroom)*report['device']['total_memory']:
                break
            cards.append(row)
        if len(cards)!=4:continue
        choices.append({'batch_size':batch,'num_workers':workers,
                        'slowest_samples_per_second':min(c['samples_per_second'] for c in cards),
                        'mean_samples_per_second':statistics.mean(c['samples_per_second'] for c in cards),
                        'minimum_mean_utilization_pct':min(c['utilization_mean_pct'] for c in cards),
                        'all_devices_reach_target':all(c['utilization_mean_pct']>=target for c in cards)})
    if not choices:return {'status':'no_common_safe_configuration'}
    qualified=[c for c in choices if c['all_devices_reach_target']]
    pool=qualified or choices
    fastest=max(c['slowest_samples_per_second'] for c in pool)
    # Prefer a smaller batch when its throughput is within 5% of the best.
    selected=min((c for c in pool if c['slowest_samples_per_second']>=.95*fastest),key=lambda c:(c['batch_size'],c['num_workers']))
    return {'status':'selected','selection':selected,'target_utilization_pct':target,
            'target_reached_on_all_devices':bool(qualified),'memory_headroom_fraction':headroom,
            'needs_quality_smoke':True,'eligible':choices,
            'rule':'Target >=90% on every device when possible, maximize slowest-device throughput, then choose smallest batch within5% of best.'}
