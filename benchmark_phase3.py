"""Observer-only benchmark: excludes SQLite, archive PNGs and full-frame host copies."""
import argparse
import json
from pathlib import Path
import time
from explorer.observer3 import Observer
from explorer.monitor3 import Monitor
from explorer.provenance3 import fingerprint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',type=int,default=1000);p.add_argument('--batch',type=int,default=8)
    p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080)
    p.add_argument('--seed',type=int,default=321321);p.add_argument('--output',required=True)
    a=p.parse_args()
    if min(a.frames,a.batch,a.width,a.height)<1 or a.batch>32:p.error('Invalid counts')
    monitor=Monitor(quiet=True);o=None;image=images=None
    try:
        monitor.guard();start=time.perf_counter()
        o=Observer(a.width,a.height,[0,8,16,24],a.batch,profile=True)
        for image in o.gpu.generate(0,0,1):
            for t,meta,components in o.observe(image,monitor.guard):
                for c in components:pass
        initialization=time.perf_counter()-start;o.timings.clear();o.transfers=0
        start=time.perf_counter();eligible=overflows=0;generation_ms=0.
        for first in range(0,a.frames,a.batch):
            monitor.guard();before=o.cp.cuda.Event();after=o.cp.cuda.Event();before.record()
            images=o.gpu.generate(first,a.seed,min(a.batch,a.frames-first));after.record();after.synchronize()
            generation_ms+=o.cp.cuda.get_elapsed_time(before,after)
            for image in images:
                for t,meta,components in o.observe(image,monitor.guard):
                    for c in components:eligible+=1
                    assert meta['complete'];overflows+=int(meta['overflow'])
        elapsed=time.perf_counter()-start
        result=dict(scope=__doc__,frames=a.frames,dimensions=[a.width,a.height],seed=str(a.seed),batch=a.batch,
            initialization_seconds=initialization,elapsed_seconds=elapsed,images_per_second=a.frames/elapsed,
            eligible_components=eligible,overflow_passes=overflows,host_transfers=o.transfers,
            generation_gpu_ms=generation_ms,timings=o.timings,hardware=monitor.summary,fingerprint=fingerprint())
        image=images=None;o.close();result['pool_used_after_close']=o.cp.get_default_memory_pool().used_bytes()
        result['pool_reserved_after_close']=o.cp.get_default_memory_pool().total_bytes();o=None
        output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2))
        print(json.dumps({k:v for k,v in result.items() if k!='fingerprint'},indent=2))
    finally:
        image=images=None
        if o:o.close()
        monitor.close()


if __name__=='__main__':main()
