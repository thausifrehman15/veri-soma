"""Report same-engine JSON/array timing and prediction agreement; not accuracy GT."""
import argparse,collections,json,math,shutil,statistics,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'live_vlm'))
from go2_vlm_recognition import annotate,image_iou
from qwen3_fourclass import PROFILES


def agreement(old,new):
    remaining=list(new);matched=[]
    for item in old:
        candidates=[n for n in remaining if n['label']==item['label'] and n['bbox_normalized'] is not None]
        if item['bbox_normalized'] is None or not candidates:continue
        target=max(candidates,key=lambda n:image_iou(item['bbox_normalized'],n['bbox_normalized']))
        matched.append({'label':item['label'],'iou':image_iou(item['bbox_normalized'],target['bbox_normalized'])})
        remaining.remove(target)
    return {'old_labels':dict(collections.Counter(d['label'] for d in old)),
            'new_labels':dict(collections.Counter(d['label'] for d in new)),
            'same_label_counts':collections.Counter(d['label'] for d in old)==collections.Counter(d['label'] for d in new),
            'matched_box_iou':matched,'meaning':'Agreement between two predictions, not accuracy against human truth'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--profiles',nargs=2,choices=PROFILES,default=['light_four','array_four'])
    args=ap.parse_args();run=args.run.resolve();out=args.output.resolve()
    old_profile,new_profile=args.profiles
    if old_profile==new_profile:ap.error('Choose two different profiles')
    if not out.is_relative_to(ROOT/'results/compact_array'):ap.error('Output must stay in results/compact_array')
    data=json.loads((run/'results.json').read_text(encoding='utf-8'))
    assert data['phase']=='complete' and len(data['records'])==36
    assert data['gpu_placement']['all_language_layers_cuda'] and data['gpu_placement']['vision_cuda']
    assert data['server_stopped'] and data['input_hashes_unchanged'] and data['live_config_unchanged']
    counts=collections.Counter((r['image'],r['profile']) for r in data['records'])
    assert len(counts)==12 and all(n==3 for n in counts.values())
    assert all(math.isfinite(r['inference_s']) and r['inference_s']>0 for r in data['records'])
    out.mkdir(parents=True,exist_ok=True)
    previews=ROOT/'runtime/compact_array_compare'/run.name/'previews';previews.mkdir(parents=True,exist_ok=True)
    try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    except OSError:font=ImageFont.load_default()
    rows=[]
    for item in data['inputs']:
        grouped={p:[r for r in data['records'] if r['image']==item['id'] and r['profile']==p] for p in args.profiles}
        row={'image':item['id'],'agreement':agreement(grouped[old_profile][0]['detections'],grouped[new_profile][0]['detections'])}
        for profile,records in grouped.items():
            row[profile]={'median_s':statistics.median(r['inference_s'] for r in records),
                          'tokens':[r['timings']['predicted_n'] for r in records],
                          'valid':sum(r['status']=='ok' for r in records),
                          'counts':[len(r['detections']) for r in records],
                          'median_decode_ms':statistics.median(r['timings']['predicted_ms'] for r in records),
                          'median_prompt_ms':statistics.median(r['timings']['prompt_ms'] for r in records),
                          'median_tokens_s':statistics.median(r['timings']['predicted_per_second'] for r in records),
                          'raw_replies_identical':len(set(r['raw'] for r in records))==1}
        row['new_empty_regression']=row[old_profile]['counts'][0]>0 and row[new_profile]['counts'][0]==0
        rows.append(row)
        canvas=Image.new('RGB',(1280,430),'#111827');draw=ImageDraw.Draw(canvas)
        for column,profile in enumerate(args.profiles):
            record=grouped[profile][0];jpeg=(ROOT/item['path']).read_bytes()
            import io
            image=Image.open(io.BytesIO(annotate(jpeg,record['detections']))).convert('RGB');image.thumbnail((622,350))
            canvas.paste(image,(column*640+8,58))
            draw.text((column*640+8,10),f'{profile} | {record["inference_s"]:.3f}s | tokens={record["timings"]["predicted_n"]}',font=font,fill='white')
        canvas.save(previews/(item['id']+'_paired.jpg'),quality=94)
    lines=['# Output-format CUDA comparison — 2026-11-30','',
        f'Same {data["model"]}, FP16 vision encoder and CUDA engine; six unchanged images, three repetitions per profile (36 requests). '
        'Image-first ordering, 0–1000 coordinates, four classes, four instances and 160 output-token limit are retained. '
        'Profile order alternates between images and rounds. Each profile receives an excluded warmup.','',
        f'Profiles: `{old_profile}` → `{new_profile}`.','',
        f'| Image | {old_profile} median | {new_profile} median | Output tokens old / new | Detection counts old / new | New empty regression |',
        '|---|---:|---:|---|---|---|']
    for row in rows:
        old,new=row[old_profile],row[new_profile]
        lines.append(f'| {row["image"]} | {old["median_s"]:.3f}s | {new["median_s"]:.3f}s | {old["tokens"]} / {new["tokens"]} | {old["counts"]} / {new["counts"]} | {row["new_empty_regression"]} |')
    lines += ['','Format-valid responses: '+str(sum(r['status']=='ok' for r in data['records']))+'/36. '
        'Format validity is not recognition accuracy. Empty regressions and missing instances cannot be counted as successful acceleration.',
        '','Per-class counts and one-to-one prediction-box agreement are in [comparison.json](comparison.json). '
        'IoU here compares two model predictions, not human ground truth. Paired images are stored privately under `'+str(previews)+'`.','',
        'Default promotion requires inspecting nonempty scenes and false-positive/box changes. No synthetic boxes, output repair or hidden second inference is used.','',
        '[Raw observations](observations.json).']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'comparison.json').write_text(json.dumps({'rows':rows,'previews':str(previews)},indent=2),encoding='utf-8')
    shutil.copyfile(run/'results.json',out/'observations.json')
    print(json.dumps({'rows':rows,'new_empty_regressions':[r['image'] for r in rows if r['new_empty_regression']],
                      'report':str(out/'REPORT.md'),'previews':str(previews)},indent=2))


if __name__=='__main__':main()
