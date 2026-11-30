"""SSE decoding and validated whole-item previews; no partial coordinates."""
import json
import time
import urllib.request

from qwen3_fourclass import parse


def sse_data(response):
    """Read line-delimited SSE without buffering the full HTTP response."""
    parts=[]
    size=total=0
    for line in response:
        total+=len(line)
        if total>2*1024*1024:raise ValueError('Stream exceeds size limit')
        line=line.rstrip(b'\r\n')
        if not line:
            if parts:yield b'\n'.join(parts).decode('utf-8')
            parts=[];size=0
        elif line.startswith(b'data:'):
            value=line[5:]
            if value.startswith(b' '):value=value[1:]
            size+=len(value)
            if size>1024*1024:raise ValueError('SSE event exceeds size limit')
            parts.append(value)
    if parts:raise ValueError('Unterminated SSE event')


class WholeItems:
    """Validate each finished row/object, keeping its exact original JSON text."""
    def __init__(self,profile,width,height,max_objects):
        self.profile=profile;self.width=width;self.height=height;self.limit=max_objects
        self.raw='';self.position=0;self.state='start';self.items=[];self.detections=[]
        self.decoder=json.JSONDecoder()

    def feed(self,text):
        self.raw+=text
        if len(self.raw)>65536:raise ValueError('Response text exceeds limit')
        updates=[]
        while True:
            while self.position<len(self.raw) and self.raw[self.position].isspace():self.position+=1
            if self.position==len(self.raw):break
            char=self.raw[self.position]
            if self.state=='start':
                if char!='[':raise ValueError('Expected outer JSON array')
                self.position+=1;self.state='first'
            elif self.state in ('first','item'):
                if char==']' and self.state=='first':
                    self.position+=1;self.state='done';continue
                expected='[' if self.profile in ('array_four','id_array_four','door_state_four','door_label_four','scene_path','scene_polygon') else '{'
                if char!=expected:raise ValueError('Expected a complete detection item')
                try:_,end=self.decoder.raw_decode(self.raw,self.position)
                except json.JSONDecodeError:break
                if len(self.items)>=self.limit:raise ValueError('Too many detection items')
                items=self.items+[self.raw[self.position:end]]
                # Only the enclosing list is completed for validation. Item bytes
                # (including coordinates and duplicate keys) remain unmodified.
                detections=parse('['+','.join(items)+']',self.profile,self.width,self.height,max_objects=self.limit)
                self.items=items;self.detections=detections;self.position=end;self.state='separator'
                updates.append(detections)
            elif self.state=='separator':
                if char==',':self.position+=1;self.state='item'
                elif char==']':self.position+=1;self.state='done'
                else:raise ValueError('Expected comma or end of array')
            else:raise ValueError('Extra data after detection array')
        return updates


def stream_completion(opener,url,payload,profile,width,height,on_update,max_objects=4,timeout=120):
    """Emit provisional boxes as they close; always validate the final full reply."""
    payload=dict(payload,stream=True,stream_options={'include_usage':True})
    message=urllib.request.Request(url,data=json.dumps(payload).encode(),
                                   headers={'Content-Type':'application/json','Accept':'text/event-stream'})
    started=time.monotonic();items=WholeItems(profile,width,height,max_objects)
    first=None;finish=None;timings=None;usage=None;done=False
    def snapshot(status,detections,final=False):
        return {'status':status,'is_final':final,'detections':detections,'raw_reply':items.raw,
                'finish_reason':finish,'inference_s':time.monotonic()-started,
                'first_box_s':first,'timings':timings,'usage':usage,'streaming':True}
    on_update(snapshot('processing',[]))
    try:
        with opener.open(message,timeout=timeout) as response:
            for event in sse_data(response):
                if event=='[DONE]':done=True;break
                chunk=json.loads(event)
                if not isinstance(chunk,dict):raise ValueError('Invalid SSE JSON object')
                if chunk.get('error'):raise ValueError('Model stream error: '+str(chunk['error']))
                if chunk.get('timings') is not None:timings=chunk['timings']
                if chunk.get('usage') is not None:usage=chunk['usage']
                for choice in chunk.get('choices',[]):
                    if choice.get('index',0)!=0:continue
                    delta=choice.get('delta',{}).get('content')
                    if delta:
                        if finish is not None:raise ValueError('Content after stream finish')
                        if not isinstance(delta,str):raise ValueError('Non-text detection stream')
                        for detections in items.feed(delta):
                            if first is None:first=time.monotonic()-started
                            on_update(snapshot('streaming',detections))
                    if choice.get('finish_reason') is not None:finish=choice['finish_reason']
        if not done or finish is None:raise ValueError('Model stream ended before completion')
        if finish!='stop':raise ValueError('Model response did not finish normally: '+str(finish))
        detections=parse(items.raw,profile,width,height,finish_reason=finish,max_objects=items.limit)
        return snapshot('ok',detections,True)
    except Exception as error:
        result=snapshot('invalid_response',[],True)
        result['parse_error']=str(error)
        return result
