"""Bounded parsing of the owned single-slot server's host timing evidence."""
import math,re

def backend_breakdown(path,timings):
    timings=timings or {}
    def valid(value):return value if isinstance(value,(int,float)) and math.isfinite(value) and value>=0 else None
    result={'prompt_inclusive_ms':valid(timings.get('prompt_ms')),
        'token_generation_ms':valid(timings.get('predicted_ms')),
        'vision_encode_interval_ms':None,'image_embedding_prefill_ms':None,
        'text_prefill_and_overhead_residual_ms':None,
        'measurement':'Host log intervals; vision/image stages are included in prompt time, not additive to it.'}
    try:
        with path.open('rb') as stream:
            stream.seek(0,2);end=stream.tell();stream.seek(max(0,end-16384));text=stream.read().decode(errors='replace')
    except OSError:return result
    start=decode=None;image_ms=None
    for line in text.splitlines():
        match=re.match(r'(\d+)\.(\d{2})\.(\d{3})\.(\d{3}) ',line)
        if not match:continue
        a,b,c,d=map(int,match.groups());stamp=((a*60+b)*1000+c)+d/1000
        if 'encoding mtmd batch from idx' in line:start=stamp;decode=image_ms=None
        elif start is not None and 'decoding image batch 1/1' in line:decode=stamp
        elif start is not None:
            completed=re.search(r'image decoded \(batch 1/1\) in (\d+) ms',line)
            if completed:image_ms=float(completed[1])
    if start is not None and decode is not None and decode>=start and image_ms is not None:
        vision=decode-start;result['vision_encode_interval_ms']=round(vision,3)
        result['image_embedding_prefill_ms']=image_ms
        prompt=result['prompt_inclusive_ms']
        if prompt is not None and prompt>=vision+image_ms:
            result['text_prefill_and_overhead_residual_ms']=round(prompt-vision-image_ms,3)
    return result
