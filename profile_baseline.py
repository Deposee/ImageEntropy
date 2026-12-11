"""Reproducible wall/event baseline; excludes disk archives and JIT warmup."""
import json
from pathlib import Path
import time
import numpy as np
from reborn import Engine


def measure(engine, fn, iterations):
    cp=engine.xp
    fn(); cp.cuda.get_current_stream().synchronize()
    start,end=cp.cuda.Event(),cp.cuda.Event()
    start.record(); wall=time.perf_counter()
    for _ in range(iterations):
        fn()
    end.record(); end.synchronize()
    return dict(wall_seconds=(time.perf_counter()-wall)/iterations,
                gpu_ms=cp.cuda.get_elapsed_time(start,end)/iterations)


def main():
    e=Engine('gpu',12345)
    image=None
    try:
        image=e.generate(1,1080,1920,'independent')
        report=dict(seed=12345,width=1920,height=1080,
                    gpu=e.xp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                    generation=measure(e,lambda:e.generate(1,1080,1920,'independent'),100),
                    tiny_detection=measure(e,lambda:e.tiny(image),100),
                    local_detection=measure(e,lambda:e.local(image),20),
                    combined_tiny=measure(e,lambda:e.tiny(e.generate(1,1080,1920,'independent')),100))
        report['combined_tiny']['images_per_second']=1/report['combined_tiny']['wall_seconds']
        Path('benchmarks').mkdir(exist_ok=True)
        Path('benchmarks/baseline.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
    finally:
        image=None
        e.close()


if __name__=='__main__':
    main()
