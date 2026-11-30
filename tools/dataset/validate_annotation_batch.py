"""Validate selected labels, timestamps, image hashes and review exclusions."""
import argparse,collections,hashlib,json,math
from pathlib import Path

LABELS={'door_open','door_closed','table','chair','person'}


def validate(root,report_path=None):
    root=Path(root);out=root/'batch_2000'
    manifest=json.loads((out/'selection_manifest.json').read_text(encoding='utf-8'))
    samples=json.loads((root/'annotations/seed_samples.json').read_text(encoding='utf-8'))
    by_id={s['id']:s for s in samples};rows={r['id']:r for r in manifest['items']}
    wanted=set(rows)|set(manifest['existing_ids'])
    errors=[];checked_hashes=0;counts=collections.Counter()
    if len(by_id)!=len(samples):errors.append('Duplicate annotation IDs')
    if len(wanted)!=2000:errors.append('Selection does not contain exactly 2000 sample IDs')
    missing=sorted(wanted-set(by_id))
    if missing:errors.append(f'{len(missing)} selected images have no annotation')
    for identity in sorted(wanted & set(by_id)):
        sample=by_id[identity]
        path=(root/sample['image']).resolve()
        if not path.is_relative_to((root/'images').resolve()):
            errors.append(identity+': image outside dataset');continue
        try:
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            expected=rows.get(identity,{}).get('sha256',sample.get('image_sha256'))
            if digest!=expected:errors.append(identity+': image hash mismatch')
            checked_hashes+=1
        except OSError as error:errors.append(identity+': unreadable image '+str(error))
        for key in ('header_stamp_ns','bag_receive_ns','video_pts_ns'):
            try:
                if int(sample[key])<0:raise ValueError('negative time')
                if identity in rows and str(sample[key])!=str(rows[identity][key]):raise ValueError('timestamp changed')
            except (KeyError,TypeError,ValueError):errors.append(identity+': invalid '+key)
        if identity not in manifest['existing_ids'] and not sample.get('human_reviewed'):
            if not sample.get('pending_review') or not sample.get('exclude_from_training'):
                errors.append(identity+': unreviewed model suggestion lacks training exclusion')
        for box in sample['boxes']:
            if len(box)!=5 or box[0] not in LABELS:
                errors.append(identity+': invalid box/label');continue
            label,x1,y1,x2,y2=box
            if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in box[1:]):
                errors.append(identity+': invalid coordinate');continue
            if not (0<=x1<x2<=sample['width'] and 0<=y1<y2<=sample['height']):errors.append(identity+': box outside image')
            counts[label]+=1
        try:
            labelme=json.loads((root/f'annotations/labelme/{identity}.json').read_text(encoding='utf-8'))
            actual=[[s['label'],*s['points'][0],*s['points'][1]] for s in labelme['shapes']]
            if actual!=sample['boxes']:errors.append(identity+': LabelMe disagrees with source labels')
        except (OSError,ValueError,KeyError,TypeError):errors.append(identity+': invalid LabelMe export')
    pending_paths={s['image'] for s in samples if s.get('pending_review')}
    coco=json.loads((root/'annotations/seed_grounding_coco.json').read_text(encoding='utf-8'))
    if any(i['file_name'] in pending_paths for i in coco['images']):errors.append('Pending labels leaked into COCO training export')
    for name in ('seed_sft_local.jsonl','seed_sft_portable.jsonl'):
        for line in (root/'annotations'/name).read_text(encoding='utf-8').splitlines():
            record=json.loads(line)
            if any(image in pending_paths or Path(image).name in {Path(p).name for p in pending_paths} for image in record['images']):
                errors.append('Pending labels leaked into '+name)
    report={'passed':not errors,'target_selected_samples':len(wanted),'selected_annotated_samples':len(wanted&set(by_id)),
            'all_annotated_samples':len(samples),'checked_image_hashes':checked_hashes,'class_counts':dict(counts),
            'human_reviewed_samples':sum(bool(by_id[i].get('human_reviewed')) for i in wanted&set(by_id)),
            'pending_review_samples':sum(bool(by_id[i].get('pending_review')) for i in wanted&set(by_id)),
            'annotation_kind':'preannotation requiring human review, not independent ground truth',
            'missing_ids':missing,'errors':errors}
    report_path=Path(report_path) if report_path else out/'validation_report.json'
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('C:/Users/Maggie77/Desktop/VLM_Finetune_Data/run04_20min'))
    ap.add_argument('--output',type=Path)
    args=ap.parse_args();result=validate(args.root,args.output)
    print(json.dumps({k:v for k,v in result.items() if k not in ('errors','missing_ids')},ensure_ascii=False))
    if not result['passed']:raise SystemExit(1)
