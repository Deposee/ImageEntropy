"""Compare serial vs double-buffered generation with the same observer workload."""
import json
from pathlib import Path
import time
from explorer.gpu import GPU


def main():
    g=GPU(1920,1080,4);cp=g.cp;other=cp.empty_like(g.images);current=None;image=None;incoming=None
    stream=cp.cuda.Stream(non_blocking=True);results={}
    try:
        g.generate(0,123,4)
        for t in (0,8,16,24):g.detect(g.images[0],t)
        for mode in ('serial','double_buffered'):
            elapsed=[]
            for repeat in range(3):
                first=g.images;second=other
                g.generate(0,123,4,target=first);cp.cuda.get_current_stream().synchronize()
                start=time.perf_counter()
                for batch in range(25):
                    if mode=='double_buffered':
                        with stream: g.generate((batch+1)*4,123,4,target=second)
                    for image in first:
                        for t in (0,8,16,24):g.detect(image,t)
                    if mode=='double_buffered':stream.synchronize()
                    else:g.generate((batch+1)*4,123,4,target=second);cp.cuda.get_current_stream().synchronize()
                    first,second=second,first
                elapsed.append(100/(time.perf_counter()-start))
            results[mode]=dict(images_per_second_trials=elapsed,average_images_per_second=sum(elapsed)/len(elapsed))
        Path('benchmarks/streams.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
    finally:
        stream.synchronize();other=current=image=incoming=first=second=None;g.close()


if __name__=='__main__':main()
