#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${VLM_PYTHON:-/usr/bin/python3}" -B - "$ROOT" <<'PY'
import os,signal,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
targets={root/'live_vlm'/name for name in ('go2_live_vlm.py','go2_qwen3_fast.py','go2_fast_preview.py')}
stopped=[]
for process in Path('/proc').iterdir():
    if not process.name.isdigit(): continue
    try:
        arguments=[item.decode(errors='replace') for item in (process/'cmdline').read_bytes().split(b'\0') if item]
        if not arguments or not Path(arguments[0]).name.startswith('python'): continue
        cwd=(process/'cwd').resolve()
        scripts={(cwd/item).resolve() for item in arguments[1:] if item.endswith('.py')}
        if targets & scripts:
            os.kill(int(process.name),signal.SIGINT);stopped.append(int(process.name))
    except (FileNotFoundError,ProcessLookupError,PermissionError): pass
print('Stop requested for VLM recognition PIDs: '+str(stopped))
PY
