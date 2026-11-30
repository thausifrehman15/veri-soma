#!/usr/bin/env python3
"""Summarize JSONL host timings. Valid JSON/geometry is not detection accuracy."""
import argparse,json,math,statistics
from pathlib import Path

def summarize(events):
    records=[];malformed=0
    with Path(events).open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():continue
            try:record=json.loads(line)
            except json.JSONDecodeError:malformed+=1;continue
            if record.get('event')=='recognition':records.append(record)
    status={};groups={}
    for record in records:
        name=record.get('status','unknown');status[name]=status.get(name,0)+1
        for group in ('stage_timings_ms','backend_breakdown_ms'):
            for key,value in (record.get(group) or {}).items():
                if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):groups.setdefault(group+'.'+key,[]).append(value)
    result={}
    for key,values in groups.items():
        values.sort();result[key]={'n':len(values),'median_ms':round(statistics.median(values),3),
            'p95_nearest_rank_ms':round(values[max(0,math.ceil(.95*len(values))-1)],3),'min_ms':round(values[0],3),'max_ms':round(values[-1],3)}
    return {'recognition_records':len(records),'status_counts':status,'malformed_lines':malformed,'timings':result,
        'note':'Overlapping stages must not be added. Backend prompt includes vision and prefill. A valid reply does not prove accuracy.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('events',type=Path);args=parser.parse_args()
    print(json.dumps(summarize(args.events),indent=2))
