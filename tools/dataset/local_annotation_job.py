"""Start, inspect or gracefully stop the local, resumable annotation worker."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
import psutil

ROOT=Path(__file__).resolve().parents[2]
DATA=Path('C:/Users/Maggie77/Desktop/VLM_Finetune_Data/run04_20min')
OUT=DATA/'batch_2000'
WORKER=ROOT/'tools/dataset/local_vlm_batch.py'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=('start','status','stop'))
    ap.add_argument('--device',choices=('GPU','CPU'),default='GPU')
    args=ap.parse_args();OUT.mkdir(exist_ok=True)
    active=[]
    for process in psutil.process_iter(['pid','name','cmdline']):
        try:
            command=process.info['cmdline'] or []
            if process.info['name'].lower()=='python.exe' and any(Path(a).resolve()==WORKER.resolve() for a in command[1:] if not a.startswith('--')) and '--benchmark' not in command:
                active.append(process.pid)
        except (psutil.NoSuchProcess,psutil.AccessDenied,OSError):pass
    if args.action=='stop':
        (OUT/'stop_requested').write_text(str(time.time_ns()))
        print('STOP_REQUESTED: worker will save and stop after its current image.');return
    if args.action=='start' and not active:
        state=json.loads((ROOT/'runtime/local_annotation/model_download.json').read_text())
        if state.get('phase')!='complete':raise RuntimeError('Model download is not complete')
        if (OUT/'stop_requested').exists():(OUT/'stop_requested').unlink()
        with (OUT/'worker.log').open('a',encoding='utf-8') as log:
            process=subprocess.Popen([sys.executable,'-u',str(WORKER),'--device',args.device],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        active=[process.pid]
        (OUT/'job.json').write_text(json.dumps({'pid':process.pid,'device':args.device,'started_unix_ns':str(time.time_ns()),'worker':str(WORKER)},indent=2))
    print(json.dumps({'active_worker_pids':active,'output':str(OUT)},ensure_ascii=False))
    if (OUT/'progress.json').exists():print((OUT/'progress.json').read_text())


if __name__=='__main__':main()
