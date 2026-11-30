"""Start or reuse this dataset's local editor, then open its page."""
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

root=Path(__file__).resolve().parents[1]
url='http://127.0.0.1:18767/'
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def ready():
    try:
        with opener.open(url+'api/index',timeout=1) as response:info=json.load(response)
        if Path(info.get('root','')).resolve()!=root:raise RuntimeError('Port 18767 belongs to another dataset')
        return True
    except OSError:return False
if not ready():
    with (root/'editor/editor.log').open('a') as log:
        subprocess.Popen([sys.executable,'-u',str(root/'editor/annotation_editor.py'),'--root',str(root)],
                         cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                         creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    for _ in range(50):
        if ready():break
        time.sleep(.1)
    else:raise RuntimeError('Editor did not start; see editor/editor.log')
webbrowser.open(url)
