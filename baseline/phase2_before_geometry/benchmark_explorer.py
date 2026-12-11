"""Measure generator and observer separately on the same GPU, without archive I/O."""
import json
from pathlib import Path
import time
from explorer.gpu import GPU
from explorer import VERSION


def main():
    g=GPU(1920,1080,8);cp=g.cp;image=None
    def measure(fn,count):
        fn();cp.cuda.get_current_stream().synchronize()
        begin,end=cp.cuda.Event(),cp.cuda.Event();begin.record();wall=time.perf_counter()
        for _ in range(count): fn()
        end.record();end.synchronize()
        return dict(wall_ms=1000*(time.perf_counter()-wall)/count,gpu_ms=cp.cuda.get_elapsed_time(begin,end)/count)
    try:
        g.generate(0,123,1);image=g.images[0]
        report=dict(algorithm=VERSION,
                    generation=measure(lambda:g.generate(0,123,1),100),
                    detection={str(t):measure(lambda:g.detect(image,t),10) for t in (0,8,16,24)})
        start=time.perf_counter()
        for i in range(100):
            g.generate(i,123,1)
            for t in (0,8,16,24): g.detect(image,t)
        cp.cuda.get_current_stream().synchronize()
        report['four_tolerance_images_per_second']=100/(time.perf_counter()-start)
        Path('benchmarks').mkdir(exist_ok=True)
        path=Path('benchmarks/components_'+str(int(time.time()))+'.json')
        path.write_text(json.dumps(report,indent=2));print(path);print(json.dumps(report,indent=2))
    finally:
        image=None;g.close()


if __name__=='__main__': main()
