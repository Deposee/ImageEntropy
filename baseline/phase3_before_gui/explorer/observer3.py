"""All-eligible-root observation. Size winner reduction is never used in this path."""
from pathlib import Path
import time
import numpy as np
from .gpu import GPU
from .geometry3 import describe

STRIDE=30
STATUS=293


class Observer:
    def __init__(self,width,height,tolerances,batch=1,min_area=4,capacity=1024,max_points=256,canonical_limit=128,bbox_limit=16384,profile=False):
        if width*height*max(width,height)**2>2**64-1:raise ValueError('Coordinate moments could overflow uint64')
        self.gpu=GPU(width,height,batch);self.cp=self.gpu.cp;self.w,self.h,self.n=width,height,width*height
        self.tolerances=list(tolerances);self.minimum=min_area;self.capacity=min(capacity,self.n)
        self.max_points=max_points;self.canonical_limit=canonical_limit;self.bbox_limit=bbox_limit
        self.profile=profile;self.events=[]
        cp=self.cp
        self.module=cp.RawModule(code=Path(__file__).with_name('geometry_kernels.cu').read_text(),options=('--std=c++11',))
        self.fn={name:self.module.get_function(name) for name in ('compact','features','packet','line_distribution','merge_packets')}
        self.slots=cp.empty(self.n,cp.int32);self.status=cp.empty((len(tolerances),STATUS),cp.uint64)
        self.buffers=[];point_cap=min(self.n,self.capacity*max_points)
        free,_=cp.cuda.runtime.memGetInfo()
        estimate=len(tolerances)*(self.capacity*STRIDE*24+point_cap*20+self.capacity*4)+self.n*4
        if estimate>free*.6:raise MemoryError('Geometry workspace too large; lower capacity/max_points')
        for i in range(len(tolerances)):
            self.buffers.append(dict(roots=cp.empty(self.capacity,cp.int32),features=cp.empty((self.capacity,STRIDE),cp.uint64),
                points=cp.empty(point_cap,cp.uint32),packet=cp.empty(self.capacity*STRIDE+point_cap,cp.uint64),status=self.status[i]))
        self.addresses=cp.asarray([b['packet'].data.ptr for b in self.buffers],dtype=cp.uint64)
        self.merged=cp.empty(len(tolerances)*(self.capacity*STRIDE+point_cap),cp.uint64)
        self.timings={};self.transfers=0

    def call(self,name,n,args):self.fn[name](((max(1,n)+255)//256,),(256,),args)

    def event(self):
        if not self.profile:return None
        event=self.cp.cuda.Event();event.record();return event

    def end_event(self,name,start):
        if start is not None:
            end=self.cp.cuda.Event();end.record();self.events.append((name,start,end))

    def collect_events(self):
        for name,start,end in self.events:
            self.timings['gpu_'+name+'_ms']=self.timings.get('gpu_'+name+'_ms',0)+self.cp.cuda.get_elapsed_time(start,end)
        self.events.clear()

    def label(self,image,t):
        event=self.event()
        g=self.gpu;g.call('initialize',self.n,(g.parents,g.counts,np.int32(self.n)));g.edges.fill(0)
        g.call('connect',self.n,(image,g.parents,np.int32(self.h),np.int32(self.w),np.int32(t),g.edges))
        g.call('count_roots',self.n,(g.parents,g.labels,g.counts,np.int32(self.n)))
        self.end_event('connectivity',event)

    def enqueue(self,image,t,b,first=0,last=None,histogram=True):
        g=self.gpu;last=self.n if last is None else last
        event=self.event()
        self.slots.fill(-1);b['status'].fill(0)
        self.call('compact',last-first,(g.counts,self.slots,b['roots'],b['features'],b['status'],g.edges,
            np.int32(self.n),np.int32(self.w),np.int32(self.h),np.int32(self.minimum),np.int32(self.capacity),
            np.int32(self.max_points),np.int32(first),np.int32(last),np.int32(histogram)))
        self.end_event('root_compaction',event);event=self.event()
        self.call('features',self.n,(image,g.labels,self.slots,b['features'],b['points'],np.int32(self.n),np.int32(self.w),np.int32(self.h)))
        self.end_event('geometry_features',event);event=self.event()
        self.call('packet',self.capacity*STRIDE,(b['features'],b['points'],b['status'],b['packet'],np.int32(self.capacity)))
        self.end_event('packing',event);event=self.event()
        if histogram:self.call('line_distribution',self.h+self.w,(image,b['status'],np.int32(self.h),np.int32(self.w),np.int32(t)))
        self.end_event('line_distribution',event)

    def decode(self,b,status,packet=None):
        count=min(self.capacity,int(status[0]));point_count=int(status[1]);start=time.perf_counter()
        if packet is None:
            packet=self.cp.asnumpy(b['packet'][:count*STRIDE+point_count]);self.transfers+=1
        self.timings['packet_transfer_seconds']=self.timings.get('packet_transfer_seconds',0)+time.perf_counter()-start
        b=None  # Suspended CPU iterators must not retain device buffers during interruption cleanup.
        features=packet[:count*STRIDE].reshape(count,STRIDE);points=packet[count*STRIDE:]
        for index,raw in enumerate(sorted(features,key=lambda row:int(row[29]))):
            if self.guard and index%128==0:self.guard()
            offset=int(raw[27]);n=int(raw[0]);positions=points[offset:offset+n] if offset!=2**64-1 else None
            if positions is not None and int(raw[28])!=n:raise RuntimeError('Incomplete coordinate gather')
            start=time.perf_counter();descriptor=describe(raw,positions,self.w,self.canonical_limit,self.bbox_limit)
            self.timings['cpu_geometry_seconds']=self.timings.get('cpu_geometry_seconds',0)+time.perf_counter()-start
            yield descriptor

    def observe(self,image,guard=None):
        self.guard=guard
        start=time.perf_counter()
        for t,b in zip(self.tolerances,self.buffers):
            if guard:guard()
            self.label(image,t);self.enqueue(image,t,b)
        self.call('merge_packets',self.capacity*STRIDE,(self.addresses,self.status,self.merged,np.int32(len(self.tolerances)),np.int32(self.capacity)))
        status=self.cp.asnumpy(self.status);self.transfers+=1
        lengths=[min(self.capacity,int(s[0]))*STRIDE+int(s[1]) for s in status]
        merged=self.cp.asnumpy(self.merged[:sum(lengths)]);self.transfers+=1;offset=0
        self.collect_events()
        self.timings['label_compaction_feature_sync_seconds']=self.timings.get('label_compaction_feature_sync_seconds',0)+time.perf_counter()-start
        for t,b,s in zip(self.tolerances,self.buffers,status):
            meta=dict(eligible=int(s[0]),matching_edges=int(s[2]),component_hist=[int(x) for x in s[3:99]],
                      line_h_hist=[int(x) for x in s[99:195]],line_v_hist=[int(x) for x in s[195:291]],
                      line_h_max=int(s[291])>>32,line_v_max=int(s[292])>>32,overflow=int(s[0])>self.capacity,
                      policy='all eligible roots; overflow re-observed in complete root-index tiles',complete=False)
            packet=merged[offset:offset+min(self.capacity,int(s[0]))*STRIDE+int(s[1])];offset+=len(packet)
            def checked(iterator,meta=meta):
                seen=0
                for item in iterator:seen+=1;yield item
                if seen!=meta['eligible']:raise RuntimeError('Eligible-root coverage mismatch')
                meta['complete']=True
            if not meta['overflow']:yield t,meta,checked(self.decode(b,s,packet))
            else:
                # Later tolerances reused labels. Re-label this exact frame; no RNG draw is repeated.
                self.label(image,t)
                def tiled(t=t,b=b,total=meta['eligible']):
                    seen=0
                    for first in range(0,self.n,self.capacity):
                        if self.guard:self.guard()
                        self.enqueue(image,t,b,first,min(self.n,first+self.capacity),False)
                        tile=self.cp.asnumpy(b['status']);self.transfers+=1
                        self.collect_events()
                        if int(tile[0])>self.capacity:raise RuntimeError('Root tile overflow')
                        for item in self.decode(b,tile):seen+=1;yield item
                    if seen!=total:raise RuntimeError('Eligible-root coverage mismatch')
                yield t,meta,checked(tiled())

    def close(self):
        self.cp.cuda.get_current_stream().synchronize();self.buffers.clear();self.status=self.slots=self.addresses=self.merged=None
        self.module=None;self.fn.clear();self.gpu.close()
