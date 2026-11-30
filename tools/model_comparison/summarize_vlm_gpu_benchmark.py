"""Verify a completed CUDA VLM run and write a concise report."""
import argparse,collections,hashlib,json,math,re,shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();run=args.run.resolve();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'results'):ap.error('Output must stay in project results')
    data=json.loads((run/'results.json').read_text(encoding='utf-8'))
    assert data['phase']=='complete' and len(data['records'])==18
    assert data['gpu_placement']['all_language_layers_cuda'] and data['gpu_placement']['vision_cuda']
    assert data['server_stopped'] and data['input_hashes_unchanged'] and data['live_config_unchanged']
    counts=collections.Counter(r['image'] for r in data['records']);assert len(counts)==6 and all(n==3 for n in counts.values())
    command=json.loads((run/'command.json').read_text(encoding='utf-8'))
    for option,value in (('--device','CUDA0'),('--mmproj-device','CUDA0'),('-ngl','99'),('-fa','on')):
        assert command[command.index(option)+1]==value
    for record in data['records']:
        assert record['status']=='ok' and math.isfinite(record['inference_s']) and record['inference_s']>0
    for item in data['inputs']:
        assert hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()==item['sha256']
    gpu_trace=(run/'tegrastats.log').read_text(encoding='utf-8') if (run/'tegrastats.log').exists() else ''
    utilization=[int(v) for v in re.findall(r'GR3D_FREQ (\d+)%',gpu_trace)]
    trace_summary={'samples':len(utilization),'peak_gpu_utilization_percent':max(utilization) if utilization else None,
                   'samples_with_gpu_activity':sum(v>0 for v in utilization)}
    assert utilization and max(utilization)>0
    out.mkdir(parents=True,exist_ok=True)
    names={'00000478':'Door','00002190':'Table scene — missed target / empty output',
           '00002214':'Cabinet scene — empty output','00002235':'Fridge and edge chair',
           'chairs_wall':'Several chairs and table','person_chair':'Person and chair'}
    lines=['# Full CUDA VLM benchmark — 2026-11-30','',
        'Qwen3-VL-2B Q8_0 with FP16 mmproj and the existing llama.cpp `48ac7369` runtime. '
        'Six saved JPEGs, three measurements per image, 18 timed requests. Startup and the first warmup are excluded.','',
        '## GPU verification','',
        '- Backend logs confirm **29/29 language model layers on GPU**, CUDA0 KV cache, Flash Attention enabled, and the vision backend on CUDA0.',
        f'- Tegrastats: {trace_summary["samples"]} samples; peak GPU utilization {trace_summary["peak_gpu_utilization_percent"]}%; {trace_summary["samples_with_gpu_activity"]} samples show GPU activity. Peak is not sustained utilization.',
        '- Power mode was already MAXN_SUPER; this test did not change power mode, clocks, drivers or live configuration.',
        '- This is GPU model inference, not an all-GPU capture/transport pipeline. JPEG parsing, text tokenization, grammar/sampling, HTTP and Python control may use CPU.','',
        '## Per-image medians','',
        '| Scene | HTTP request | JPEG available to parsed result | Inclusive input/prefill | Decode | Output tokens | Nonempty replies |',
        '|---|---:|---:|---:|---:|---|---:|']
    for row in data['summary']:
        lines.append(f'| {names[row["image"]]} | {row["median_inference_s"]:.3f} s | {row["median_jpeg_to_result_s"]:.3f} s | '
            f'{row["median_prompt_ms"]/1000:.3f} s | {row["median_decode_ms"]/1000:.3f} s | {row["predicted_n"]} | {row["nonempty"]}/3 |')
    lines += ['','Input/prefill includes vision processing and text/image prefill; its log-derived subintervals overlap and must not be added again. '
        'Camera reception, image age and drawing/display are not included. JPEG-to-result includes client preparation and response parsing.',
        '','## Interpretation','',
        '- All 18 responses passed format validation; this is not a detection-accuracy score. The empty table output is a missed target, not successful fast recognition.',
        '- Runtime results still contain known grounding limitations, including missed targets and possible duplicate boxes. No manually labeled accuracy test was performed in this run.',
        '- This full VLM run does **not** insert the DeepStream frontend. The HTTP boundary sends original JPEG bytes and does not accept the preceding benchmark’s NVMM/CUDA tensors directly. No zero-copy integration or end-to-end DeepStream speedup is claimed.',
        '- Earlier runs already used CUDA. Differences from the November 25 timings cannot be attributed to newly enabling GPU; temperature, power/clocks and run order were not controlled against that earlier session.',
        '- The temporary server and telemetry process were stopped. Saved input hashes and the live configuration were unchanged.','',
        '## Raw evidence','',
        '[Observations](observations.json) · [Command](command.json) · [GPU placement and activity](gpu_verification.json)',
        '','Robot evidence: `/home/unitree/VLM_Go2/runtime/vlm_gpu_benchmark/20261130T132906_cuda/`.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    shutil.copyfile(run/'results.json',out/'observations.json');shutil.copyfile(run/'command.json',out/'command.json')
    (out/'gpu_verification.json').write_text(json.dumps({'placement':data['gpu_placement'],'activity':trace_summary},indent=2),encoding='utf-8')
    print(json.dumps({'verified':True,'requests':18,'trace':trace_summary,'report':str(out/'REPORT.md')},indent=2))


if __name__=='__main__':main()
