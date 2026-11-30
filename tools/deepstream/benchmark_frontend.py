"""Jetson-only saved-JPEG microbenchmark; never opens a camera or changes the VLM."""
import argparse,hashlib,io,json,math,os,platform,shutil,statistics,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def command(args):
    if not shutil.which(args[0]):return {'available':False}
    try:
        result=subprocess.run(args,capture_output=True,text=True,timeout=12)
        output=result.stdout+result.stderr
        return {'available':result.returncode==0,'returncode':result.returncode,
                'output':output if len(output)<=1800 else output[:1400]+'\n...\n'+output[-400:]}
    except (OSError,subprocess.TimeoutExpired) as error:return {'available':False,'error':str(error)}


def inspect(out):
    release=Path('/etc/nv_tegra_release')
    report={'system':platform.system(),'machine':platform.machine(),
            'jetson_release':release.read_text().strip() if release.exists() else None,
            'gstreamer':command(['gst-inspect-1.0','--version']),
            'deepstream':command(['deepstream-app','--version-all']),
            'plugins':{name:command(['gst-inspect-1.0',name]) for name in ('appsrc','appsink','jpegparse','nvjpegdec','nvvidconv','nvvideoconvert','videoconvert')},
            'scope':'Saved-image preprocessing only. No camera, model service, robot motion or package changes.'}
    (out/'environment.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


class HardwareDecoder:
    def __init__(self,variant='compatible'):
        import gi
        gi.require_version('Gst','1.0')
        from gi.repository import Gst
        self.Gst=Gst;Gst.init(None)
        prefix='appsrc name=source is-live=false format=time block=true caps="image/jpeg,framerate=1/1" ! jpegparse ! nvjpegdec '
        if variant=='gpu':
            self.pipeline_text=(prefix+'! nvvidconv name=bridge compute-hw=2 nvbuf-memory-type=4 '
                '! video/x-raw(memory:NVMM),format=RGBA '
                '! nvvideoconvert name=color compute-hw=1 copy-hw=1 nvbuf-memory-type=2 '
                '! video/x-raw,format=RGB ! appsink name=sink sync=false max-buffers=1 drop=false')
        else:self.pipeline_text=(prefix+'! nvvidconv '
            '! video/x-raw(memory:NVMM),format=RGBA ! nvvideoconvert '
            '! video/x-raw,format=RGBA ! videoconvert ! video/x-raw,format=RGB '
            '! appsink name=sink sync=false max-buffers=1 drop=false')
        self.pipeline=Gst.parse_launch(self.pipeline_text)
        self.gpu_properties={}
        if variant=='gpu':
            for name in ('bridge','color'):
                element=self.pipeline.get_by_name(name)
                self.gpu_properties[name]={prop:element.get_property(prop) for prop in ('compute-hw','nvbuf-memory-type')}
                expected=1 if name=='color' else 2
                if self.gpu_properties[name]['compute-hw']!=expected:raise RuntimeError('Requested conversion hardware was not selected')
        self.source=self.pipeline.get_by_name('source');self.sink=self.pipeline.get_by_name('sink');self.sequence=0
        state=self.pipeline.set_state(Gst.State.PLAYING)
        if state==Gst.StateChangeReturn.FAILURE:self.close();raise RuntimeError('Pipeline could not start')
    def decode(self,data):
        Gst=self.Gst;buffer=Gst.Buffer.new_allocate(None,len(data),None);buffer.fill(0,data)
        buffer.pts=self.sequence*Gst.SECOND;buffer.duration=Gst.SECOND;self.sequence+=1
        if self.source.emit('push-buffer',buffer)!=Gst.FlowReturn.OK:raise RuntimeError('JPEG push failed')
        sample=self.sink.emit('try-pull-sample',10*Gst.SECOND)
        if sample is None:
            message=self.pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
            raise RuntimeError(str(message.parse_error()) if message else 'JPEG decode timed out')
        caps=sample.get_caps().get_structure(0);output=sample.get_buffer()
        ok,mapped=output.map(Gst.MapFlags.READ)
        if not ok:raise RuntimeError('RGB buffer could not be read')
        try:rgb=bytes(mapped.data)
        finally:output.unmap(mapped)
        width,height=caps.get_value('width'),caps.get_value('height')
        if len(rgb)!=width*height*3:raise RuntimeError('RGB buffer has unexpected stride; cannot compare safely')
        self.last_rgb=rgb
        return width,height,len(rgb)
    def close(self):self.pipeline.set_state(self.Gst.State.NULL)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inspect-only',action='store_true')
    ap.add_argument('--repeats',type=int,default=20)
    ap.add_argument('--variant',choices=('compatible','gpu'),default='compatible')
    args=ap.parse_args()
    if not 2<=args.repeats<=100:ap.error('repeats must be between 2 and 100')
    out=ROOT/'runtime/deepstream_compare'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True,exist_ok=False)
    # GStreamer registry writes are confined to this project, including inspection.
    os.environ['GST_REGISTRY']=str(out/'gst_registry.bin')
    os.environ['XDG_CACHE_HOME']=str(out/'cache')
    environment=inspect(out)
    print('REPORT='+str(out),flush=True)
    print(json.dumps({'jetson':bool(environment['jetson_release']),
                      'plugins':{k:v['available'] for k,v in environment['plugins'].items()}}),flush=True)
    if args.inspect_only:return
    if not environment['jetson_release']:raise RuntimeError('Run the hardware benchmark on the Go2 Jetson, not this Windows PC')
    if not all(v['available'] for v in environment['plugins'].values()):raise RuntimeError('Required GStreamer plugins are missing; no packages were installed')
    from PIL import Image,ImageChops,ImageStat
    def cpu(data):
        with Image.open(io.BytesIO(data)) as image:
            image=image.convert('RGB');rgb=image.tobytes()
            return image.width,image.height,len(rgb)
    inputs=sorted((ROOT/'results/model_comparison/inputs').glob('*.jpg'))
    if not inputs:raise RuntimeError('Saved reference JPEGs are missing')
    decoder=HardwareDecoder(args.variant);records=[];summaries=[];pixel_checks=[]
    try:
        for path in inputs:
            data=path.read_bytes();digest=hashlib.sha256(data).hexdigest()
            for _ in range(2):cpu(data);decoder.decode(data)
            with Image.open(io.BytesIO(data)) as source:reference=source.convert('RGB')
            hardware=Image.frombytes('RGB',reference.size,decoder.last_rgb)
            difference=ImageStat.Stat(ImageChops.difference(reference,hardware)).mean
            pixel_checks.append({'image':path.name,'mean_absolute_error_rgb':difference})
            reference.save(out/(path.stem+'_cpu.png'));hardware.save(out/(path.stem+'_deepstream.png'))
            if max(difference)>8:
                (out/'failed.json').write_text(json.dumps({'reason':'Decoded image differs substantially',
                    'pipeline':decoder.pipeline_text,'pixel_checks':pixel_checks,'records':records},indent=2))
                raise RuntimeError('Decoded colors differ substantially; do not treat timings as a valid replacement')
            for repeat in range(args.repeats):
                order=[('cpu_decode_reference',cpu),('deepstream_decode',decoder.decode)]
                if repeat%2:order.reverse()
                for name,decode in order:
                    start=time.perf_counter_ns();width,height,byte_count=decode(data)
                    milliseconds=(time.perf_counter_ns()-start)/1e6
                    records.append({'image':path.name,'input_sha256':digest,'mode':name,'repeat':repeat,
                                    'width':width,'height':height,'output_rgb_bytes':byte_count,'ms':milliseconds})
            for name in ('cpu_decode_reference','deepstream_decode'):
                selected=[r for r in records if r['image']==path.name and r['mode']==name]
                durations=sorted(r['ms'] for r in selected)
                summaries.append({'image':path.name,'mode':name,'median_ms':statistics.median(durations),
                                  'p95_ms':durations[math.ceil(.95*len(durations))-1]})
            sizes={(r['width'],r['height']) for r in records if r['image']==path.name}
            if len(sizes)!=1:raise RuntimeError('Decoder output dimensions disagree')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise RuntimeError('Reference image changed')
        report={'status':'complete','scope':'JPEG-to-host-RGB preprocessing microbenchmark, not VLM recognition latency',
                'existing_path':'The current SDK reader only validates JPEG headers and passes JPEG bytes to llama-server. CPU full decoding here is a diagnostic reference, not the current frontend.',
                'engine_and_weights_changed':False,'variant':args.variant,'pipeline':decoder.pipeline_text,
                'gpu_properties':decoder.gpu_properties,
                'rgb_channel_strip':'GPU nvvideoconvert' if args.variant=='gpu' else 'CPU videoconvert after hardware JPEG decode and DeepStream buffer conversion',
                'pixel_checks':pixel_checks,'records':records,'summary':summaries}
        (out/'benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(summaries,indent=2),flush=True)
    finally:decoder.close()


if __name__=='__main__':main()
