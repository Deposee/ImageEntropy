"""All-eligible-root observation. Size winner reduction is never used in this path."""
from pathlib import Path
import time
import numpy as np
from .gpu import GPU
from .geometry3 import describe

STRIDE=30
STATUS=293


class Observer:
    def __init__(self,width,height,tolerances,batch=1,min_area=4,capacity=1024,max_points=256,canonical_limit=128,bbox_limit=16384):
        if width*height*max(width,height)**2>2**64-1:raise ValueError('Coordinate moments could overflow uint64')
        self.gpu=GPU(width,height,batch);self.cp=self.gpu.cp;self.w,self.h,self.n=width,height,width*height
        self.tolerances=list(tolerances);self.minimum=min_area;self.capacity=min(capacity,self.n)
        self.max_points=max_points;self.canonical_limit=canonical_limit;self.bbox_limit=bbox_limit
        cp=self.cp
        self.module=cp.RawModule(code=Path(__file__).with_name('geometry_kernels.cu').read_text(),options=('--std=c++11',))
        self.fn={name:self.module.get_function(name) for name in ('compact','features','packet','line_distribution')}
        self.slots=cp.empty(self.n,cp.int32);self.status=cp.empty((len(tolerances),STATUS),cp.uint64)
        self.buffers=[];point_cap=min(self.n,self.capacity*max_points)
        free,_=cp.cuda.runtime.memGetInfo()
        estimate=len(tolerances)*(self.capacity*STRIDE*16+point_cap*12)+self.n*4
        if estimate>free*.6:raise MemoryError('Geometry workspace too large; lower capacity/max_points')
        for i in range(len(tolerances)):
            self.buffers.append(dict(roots=cp.empty(self.capacity,cp.int32),features=cp.empty((self.capacity,STRIDE),cp.uint64),
                points=cp.empty(point_cap,cp.uint32),packet=cp.empty(self.capacity*STRIDE+point_cap,cp.uint64),status=self.status[i]))
        self.timings={};self.transfers=0

    def call(self,name,n,args):self.fn[name](((max(1,n)+255)//256,),(256,),args)

    def label(self,image,t):
        g=self.gpu;g.call('initialize',self.n,(g.parents,g.counts,np.int32(self.n)));g.edges.fill(0)
        g.call('connect',self.n,(image,g.parents,np.int32(self.h),np.int32(self.w),np.int32(t),g.edges))
        g.call('count_roots',self.n,(g.parents,g.labels,g.counts,np.int32(self.n)))

    def enqueue(self,image,t,b,first=0,last=None,histogram=True):
        g=self.gpu;last=self.n if last is None else last
        self.slots.fill(-1);b['status'].fill(0)
        self.call('compact',last-first,(g.counts,self.slots,b['roots'],b['features'],b['status'],g.edges,
            np.int32(self.n),np.int32(self.w),np.int32(self.h),np.int32(self.minimum),np.int32(self.capacity),
            np.int32(self.max_points),np.int32(first),np.int32(last),np.int32(histogram)))
        self.call('features',self.n,(image,g.labels,self.slots,b['features'],b['points'],np.int32(self.n),np.int32(self.w),np.int32(self.h)))
        self.call('packet',self.capacity*STRIDE,(b['features'],b['points'],b['status'],b['packet'],np.int32(self.capacity)))
        if histogram:self.call('line_distribution',self.h+self.w,(image,b['status'],np.int32(self.h),np.int32(self.w),np.int32(t)))

    def decode(self,b,status):
        count=min(self.capacity,int(status[0]));point_count=int(status[1]);start=time.perf_counter()
        packet=self.cp.asnumpy(b['packet'][:count*STRIDE+point_count]);self.transfers+=1
        self.timings['packet_transfer_seconds']=self.timings.get('packet_transfer_seconds',0)+time.perf_counter()-start
        features=packet[:count*STRIDE].reshape(count,STRIDE);points=packet[count*STRIDE:]
        for raw in sorted(features,key=lambda row:int(row[29])):
            offset=int(raw[27]);n=int(raw[0]);positions=points[offset:offset+n] if offset!=2**64-1 else None
            if positions is not None and int(raw[28])!=n:raise RuntimeError('Incomplete coordinate gather')
            start=time.perf_counter();descriptor=describe(raw,positions,self.w,self.canonical_limit,self.bbox_limit)
            self.timings['cpu_geometry_seconds']=self.timings.get('cpu_geometry_seconds',0)+time.perf_counter()-start
            yield descriptor

    def observe(self,image):
        start=time.perf_counter()
        for t,b in zip(self.tolerances,self.buffers):self.label(image,t);self.enqueue(image,t,b)
        status=self.cp.asnumpy(self.status);self.transfers+=1
        self.timings['label_compaction_feature_sync_seconds']=self.timings.get('label_compaction_feature_sync_seconds',0)+time.perf_counter()-start
        for t,b,s in zip(self.tolerances,self.buffers,status):
            meta=dict(eligible=int(s[0]),matching_edges=int(s[2]),component_hist=[int(x) for x in s[3:99]],
                      line_h_hist=[int(x) for x in s[99:195]],line_v_hist=[int(x) for x in s[195:291]],
                      line_h_max=int(s[291])>>32,line_v_max=int(s[292])>>32,overflow=int(s[0])>self.capacity,
                      policy='all eligible roots; overflow re-observed in complete root-index tiles',complete=True)
            if not meta['overflow']:yield t,meta,self.decode(b,s)
            else:
                # Later tolerances reused labels. Re-label this exact frame; no RNG draw is repeated.
                self.label(image,t)
                def tiled(t=t,b=b,total=meta['eligible']):
                    seen=0
                    for first in range(0,self.n,self.capacity):
                        self.enqueue(image,t,b,first,min(self.n,first+self.capacity),False)
                        tile=self.cp.asnumpy(b['status']);self.transfers+=1
                        if int(tile[0])>self.capacity:raise RuntimeError('Root tile overflow')
                        for item in self.decode(b,tile):seen+=1;yield item
                    if seen!=total:raise RuntimeError('Eligible-root coverage mismatch')
                yield t,meta,tiled()

    def close(self):
        self.cp.cuda.get_current_stream().synchronize();self.buffers.clear();self.status=self.slots=None
        self.module=None;self.fn.clear();self.gpu.close()
