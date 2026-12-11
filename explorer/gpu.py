from pathlib import Path
import gc
import numpy as np
from reborn import Engine


def philox_words(counter, seed):
    a,b,c,d=counter&0xffffffff,counter>>32,0,0
    k0,k1=seed&0xffffffff,seed>>32
    for _ in range(10):
        p0,p1=0xD2511F53*a,0xCD9E8D57*c
        a,b,c,d=((p1>>32)^b^k0)&0xffffffff,p1&0xffffffff,((p0>>32)^d^k1)&0xffffffff,p0&0xffffffff
        k0,k1=(k0+0x9E3779B9)&0xffffffff,(k1+0xBB67AE85)&0xffffffff
    return a,b,c,d


def reference_components(image,tolerance):
    h,w=image.shape[:2]; labels=np.full((h,w),-1,np.int32); sizes={}
    for y in range(h):
        for x in range(w):
            if labels[y,x]>=0: continue
            r=y*w+x;labels[y,x]=r;stack=[(y,x)];size=0
            while stack:
                yy,xx=stack.pop();size+=1
                for dy,dx in ((0,1),(1,0),(0,-1),(-1,0)):
                    ny,nx=yy+dy,xx+dx
                    if 0<=ny<h and 0<=nx<w and labels[ny,nx]<0 and np.max(np.abs(image[ny,nx].astype(int)-image[yy,xx].astype(int)))<=tolerance:
                        labels[ny,nx]=r;stack.append((ny,nx))
            sizes[r]=size
    return labels,sizes


class GPU:
    def __init__(self,width,height,batch=1):
        self.owner=Engine('gpu',0);self.cp=self.owner.xp
        cp=self.cp;self.w,self.h,self.n,self.batch=width,height,width*height,batch
        if self.n*3>=2**31: raise ValueError('Image too large for kernel indexing')
        free,total=cp.cuda.runtime.memGetInfo()
        estimate=self.n*(batch*3+12+96)
        if estimate>free*0.7: raise MemoryError('Dimensions/batch leave insufficient GPU workspace; reduce batch or dimensions')
        source=Path(__file__).with_name('kernels.cu').read_text()
        self.module=cp.RawModule(code=source,options=('--std=c++11',))
        self.functions={name:self.module.get_function(name) for name in ('random_rgb','initialize','connect','count_roots','reduce_components','lines')}
        self.images=cp.empty((batch,height,width,3),cp.uint8)
        self.parents=cp.empty(self.n,cp.int32);self.labels=cp.empty(self.n,cp.int32)
        self.counts=cp.empty(self.n,cp.int32)
        self.summary=cp.empty(115,cp.uint64)
        self.winners,self.hist,self.edges=self.summary[:18],self.summary[18:114],self.summary[114:]
        self.pinned=cp.cuda.alloc_pinned_memory(115*8)
        self.host=np.frombuffer(self.pinned,dtype=np.uint64,count=115)

    def call(self,name,n,args):
        self.functions[name](((n+255)//256,),(256,),args)

    def generate(self,first,seed,count=None,target=None):
        count=self.batch if count is None else count
        blocks=(self.n*3+15)//16
        if (first+count)*blocks>=2**64: raise OverflowError('Philox counter space exhausted; start a new seed')
        target=self.images if target is None else target
        self.call('random_rgb',blocks*count,(target,np.int32(self.n*3),np.int32(count),np.uint64(first),np.uint64(seed)))
        return target[:count]

    def detect(self,image,tolerance):
        cp=self.cp;n=self.n
        self.call('initialize',n,(self.parents,self.counts,np.int32(n)))
        self.edges.fill(0)
        self.call('connect',n,(image,self.parents,np.int32(self.h),np.int32(self.w),np.int32(tolerance),self.edges))
        self.call('count_roots',n,(self.parents,self.labels,self.counts,np.int32(n)))
        self.winners.fill(0);self.hist.fill(0)
        self.call('reduce_components',n,(self.counts,self.winners,self.hist,np.int32(n)))
        self.call('lines',self.h+self.w,(image,np.int32(self.h),np.int32(self.w),np.int32(tolerance),self.winners))
        # One small transfer per tolerance; no full-frame host copy in ordinary operation.
        self.summary.get(out=self.host)
        values=self.host
        self.last_edge_count=int(values[-1])
        found=[]
        for b,encoded in enumerate(values[:18]):
            value=int(encoded)
            if not value: continue
            size=value>>32;origin=n-1-(value&0xffffffff)
            category='component:'+str(b) if b<16 else ('line:h' if b==16 else 'line:v')
            found.append(dict(category=category,size=size,origin=origin,tolerance=tolerance))
        return found,[int(x) for x in values[18:-1]]

    def specimen(self,image,record):
        cp=self.cp;origin=record['origin'];y,x=divmod(origin,self.w)
        if record['category'].startswith('line'):
            horizontal=record['category']=='line:h';k=record['size']
            ys=cp.full(k,y,cp.int32) if horizontal else cp.arange(y,y+k,dtype=cp.int32)
            xs=cp.arange(x,x+k,dtype=cp.int32) if horizontal else cp.full(k,x,cp.int32)
        else:
            flat=cp.flatnonzero(self.labels==origin)
            ys,xs=flat//self.w,flat%self.w
        y0,y1=int(ys.min().item()),int(ys.max().item())+1
        x0,x1=int(xs.min().item()),int(xs.max().item())+1
        top,left=max(0,y0-4),max(0,x0-4)
        bottom,right=min(self.h,y1+4),min(self.w,x1+4)
        crop=cp.asnumpy(image[top:bottom,left:right])
        mask=cp.zeros((bottom-top,right-left),cp.uint8)
        mask[ys-top,xs-left]=1
        packed=np.packbits(cp.asnumpy(mask),axis=None)
        # Original RGB values are encoded losslessly by crop + membership mask.
        meta=dict(box=[x0,y0,x1-x0,y1-y0],context_box=[left,top,right-left,bottom-top],
                  shape_encoding='row-major-packbits-big',mask_shape=list(mask.shape))
        return crop,packed,meta

    def close(self):
        self.cp.cuda.get_current_stream().synchronize()
        self.images=self.parents=self.labels=self.counts=self.winners=self.hist=self.edges=self.summary=None
        self.host=self.pinned=None
        self.module=None;self.functions.clear();gc.collect();self.owner.close()
