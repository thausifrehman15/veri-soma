"""Compare ABBA Q8/Q4 saved-image runs; prediction agreement is not accuracy."""
import argparse,collections,io,json,statistics,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'live_vlm'),str(Path(__file__).parent)]
from go2_vlm_recognition import annotate
from summarize_compact_array import agreement


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();run=args.run.resolve();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'results/quantization_comparison'):
        ap.error('Output must stay in results/quantization_comparison')
    passes={name:json.loads((run/name/'results.json').read_text(encoding='utf-8'))
            for name in ('Q8_start','Q4_a','Q4_b','Q8_end')}
    first=passes['Q8_start'];records=[]
    for name,data in passes.items():
        assert data['phase']=='complete' and len(data['records'])==12,(name,data['phase'])
        assert data['server_stopped'] and data['input_hashes_unchanged'] and data['live_config_unchanged']
        assert data['gpu_placement']['all_language_layers_cuda'] and data['gpu_placement']['vision_cuda']
        assert data['inputs']==first['inputs'] and data['settings']==first['settings']
        assert data['protocol_sha256']==first['protocol_sha256']
        for asset,digest in first['assets'].items():
            if 'Q8_0.gguf' not in asset:assert data['assets'][asset]==digest
        for r in data['records']:records.append(dict(r,quantization=data['quantization'],pass_name=name))
    out.mkdir(parents=True,exist_ok=True)
    previews=ROOT/'runtime/quantization_compare'/run.name/'previews';previews.mkdir(parents=True,exist_ok=True)
    try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    except OSError:font=ImageFont.load_default()
    rows=[]
    for item in first['inputs']:
        groups={q:[r for r in records if r['image']==item['id'] and r['quantization']==q]
                for q in ('Q8_0','Q4_K_M')}
        row={'image':item['id']}
        for quant,group in groups.items():
            assert len(group)==4
            row[quant]={'median_s':statistics.median(r['inference_s'] for r in group),
                        'median_decode_ms':statistics.median(r['timings']['predicted_ms'] for r in group),
                        'median_prompt_ms':statistics.median(r['timings']['prompt_ms'] for r in group),
                        'median_tokens_s':statistics.median(r['timings']['predicted_per_second'] for r in group),
                        'tokens':[r['timings']['predicted_n'] for r in group],
                        'counts':[len(r['detections']) for r in group],
                        'labels':[dict(collections.Counter(d['label'] for d in r['detections'])) for r in group],
                        'valid':sum(r['status']=='ok' for r in group),
                        'raw_variants':len(set(r['raw'] for r in group))}
        row['first_reply_agreement']=agreement(groups['Q8_0'][0]['detections'],groups['Q4_K_M'][0]['detections'])
        rows.append(row)
        image_path=ROOT/item['path']
        if not image_path.is_file():continue
        canvas=Image.new('RGB',(1280,430),'#111827');draw=ImageDraw.Draw(canvas)
        for col,quant in enumerate(('Q8_0','Q4_K_M')):
            r=groups[quant][0]
            image=Image.open(io.BytesIO(annotate(image_path.read_bytes(),r['detections']))).convert('RGB')
            image.thumbnail((622,350));canvas.paste(image,(col*640+8,58))
            draw.text((col*640+8,10),f'{quant} | {r["inference_s"]:.3f}s | tokens={r["timings"]["predicted_n"]}',font=font,fill='white')
        canvas.save(previews/(item['id']+'_paired.jpg'),quality=94)
    lines=['# Qwen3-VL-2B Q8 / Q4 GPU comparison — 2026-11-30','',
           'Only language-weight quantization changes. Both use the same FP16 mmproj (SHA256 checked), '
           'CUDA engine 48ac7369, array_four prompt/grammar, 512 image-token budget, 160 output-token limit, '
           'four allowed classes and four instances. Six identical JPEGs, four timed replies per image per quantization (48 total). '
           'Pass order Q8 → Q4 → Q4 → Q8 reduces simple time-order bias; each pass has an excluded warmup. '
           'GPU clock/thermal state can still vary. No camera or movement is started.','',
           '| Image | Q8 request median | Q4 request median | Q8 / Q4 output tokens | Q8 / Q4 detection counts | Q8 / Q4 decode tok/s |',
           '|---|---:|---:|---|---|---:|']
    for row in rows:
        a,b=row['Q8_0'],row['Q4_K_M']
        lines.append(f'| {row["image"]} | {a["median_s"]:.3f}s | {b["median_s"]:.3f}s | {a["tokens"]} / {b["tokens"]} | {a["counts"]} / {b["counts"]} | {a["median_tokens_s"]:.1f} / {b["median_tokens_s"]:.1f} |')
    lines+=['',f'Format-valid replies: {sum(r["status"]=="ok" for r in records)}/48. '
            'Language-layer and vision CUDA placement are required for all four passes. '
            'Prompt and decode timings are recorded separately in comparison.json.','',
            'Empty, omitted or changed detections are not equal-work acceleration. Class counts and boxes '
            'must be inspected with paired images; prediction agreement IoU is not ground-truth accuracy. '
            'JPEG decoding, tokenization, sampling/grammar and HTTP/Python control may use CPU.','',
            'Raw pass evidence: observations.json. Private paired images: `'+str(previews)+'`.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (out/'comparison.json').write_text(json.dumps({'rows':rows,'previews':str(previews)},indent=2),encoding='utf-8')
    (out/'observations.json').write_text(json.dumps(passes,indent=2),encoding='utf-8')
    print(json.dumps({'rows':rows,'report':str(out/'REPORT.md'),'previews':str(previews)},indent=2))


if __name__=='__main__':main()
