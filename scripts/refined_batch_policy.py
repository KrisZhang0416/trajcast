"""Choose the fastest repeatedly measured configuration common to four GPUs."""
import statistics


def choose(reports,headroom=.10):
    if len(reports)!=4:return {'status':'waiting','reports':len(reports)}
    common=set.intersection(*[{c['batch_size'] for c in r['candidates'] if c['status']=='passed'} for r in reports])
    choices=[]
    for batch in sorted(common):
        rows=[next(c for c in r['candidates'] if c['batch_size']==batch) for r in reports]
        if any(c['peak_gpu_bytes']>(1-headroom)*r['total_memory'] for r,c in zip(reports,rows)):continue
        if any(c['utilization_mean_pct']<90 for c in rows):continue
        choices.append({'batch_size':batch,'num_workers':2,
                        'slowest_samples_per_second':min(c['samples_per_second'] for c in rows),
                        'mean_samples_per_second':statistics.mean(c['samples_per_second'] for c in rows),
                        'minimum_utilization_mean_pct':min(c['utilization_mean_pct'] for c in rows),
                        'max_memory_fraction':max(c['peak_gpu_bytes']/r['total_memory'] for r,c in zip(reports,rows))})
    if not choices:return {'status':'no_common_safe_candidate','candidates':choices}
    best=max(c['slowest_samples_per_second'] for c in choices)
    # One-percent tie tolerance is declared before measurement.
    selected=min((c for c in choices if c['slowest_samples_per_second']>=.99*best),key=lambda c:c['batch_size'])
    return {'status':'selected','selection':selected,'candidates':choices,'memory_headroom_fraction':headroom,
            'rule':'At least90% utilization and10% GPU memory headroom on all four cards; maximize slowest-card median throughput, prefer smaller batch within1%.'}
