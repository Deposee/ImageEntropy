"""CPU-only, bit-exact Philox reconstruction. No CUDA context in archive/UI workers."""
from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import uuid
import numpy as np
from PIL import Image,ImageDraw
from .provenance3 import raw_hash,component_mask,GENERATOR


def recipe(record):
    if record.get('generator') not in (GENERATOR,'Philox4x32-10, byte little-endian v1'):
        raise ValueError('Historical generator identity missing or unsupported; original metadata preserved')
    if not all(k in record for k in ('seed','frame','image_dimensions')):raise ValueError('Incomplete historical provenance')
    w,h=map(int,record['image_dimensions']);seed=int(record['seed']);frame=int(record['frame'])
    if min(w,h)<1 or w*h*3>=2**31 or not 0<=seed<2**64 or frame<0:raise ValueError('Invalid generator configuration')
    return w,h,seed,frame


def reconstruct(record):
    w,h,seed,frame=recipe(record);size=w*h*3;blocks=(size+15)//16
    if (frame+1)*blocks>=2**64:raise ValueError('Philox counter overflow')
    result=np.empty(blocks*16,np.uint8)
    # Chunked arrays bound intermediate RAM even for unusually large images.
    for first in range(0,blocks,65536):
        counter=np.arange(frame*blocks+first,frame*blocks+min(blocks,first+65536),dtype=np.uint64)
        a=counter.astype(np.uint32);b=(counter>>32).astype(np.uint32);c=np.zeros_like(a);d=np.zeros_like(a)
        k0=seed&0xffffffff;k1=seed>>32
        for _ in range(10):
            p0=a.astype(np.uint64)*np.uint64(0xD2511F53);p1=c.astype(np.uint64)*np.uint64(0xCD9E8D57)
            a,b,c,d=(p1>>32).astype(np.uint32)^b^np.uint32(k0),p1.astype(np.uint32),(p0>>32).astype(np.uint32)^d^np.uint32(k1),p0.astype(np.uint32)
            k0=(k0+0x9E3779B9)&0xffffffff;k1=(k1+0xBB67AE85)&0xffffffff
        words=np.column_stack((a,b,c,d)).astype('<u4',copy=False)
        result[first*16:(first+len(counter))*16]=words.view(np.uint8).reshape(-1)
    image=result[:size].reshape(h,w,3);digest=raw_hash(image)
    if record.get('image_sha256') and record['image_sha256']!=digest:raise ValueError('Original RGB hash mismatch')
    return image,digest


class FrameCache:
    def __init__(self,mib=64):self.maximum=int(mib*1024**2);self.bytes=0;self.items=OrderedDict()
    def get(self,record):
        key=recipe(record)
        if key in self.items:self.items.move_to_end(key);return self.items[key]
        image=reconstruct(record)[0];image.flags.writeable=False
        if image.nbytes<=self.maximum:
            while self.items and self.bytes+image.nbytes>self.maximum:
                _,old=self.items.popitem(last=False);self.bytes-=old.nbytes
            self.items[key]=image;self.bytes+=image.nbytes
        return image


def membership(record,image=None):
    w,h,seed,frame=recipe(record)
    if record.get('region'):
        x,y,bw,bh=record['region'];return np.array([yy*w+xx for yy in range(y,y+bh) for xx in range(x,x+bw)],np.int64)
    if record.get('fixed_shape'):
        x,y=record['box'][:2];return np.sort(np.array([(y+py)*w+x+px for px,py in record['fixed_shape']],np.int64))
    if record.get('area') and record.get('box') and record['area']==record['box'][2]*record['box'][3]:
        x,y,bw,bh=record['box'];return (np.arange(y,y+bh,dtype=np.int64)[:,None]*w+np.arange(x,x+bw,dtype=np.int64)[None,:]).reshape(-1)
    category=record.get('category','')
    if category.startswith('line:'):
        start=int(record['origin']);step=1 if category=='line:h' else w
        return np.arange(start,start+int(record['size'])*step,step,dtype=np.int64)
    if category=='spatial':
        raise ValueError('Historical spatial detector has no connected-component membership; kept separate')
    if image is None:image=reconstruct(record)[0]
    return np.flatnonzero(component_mask(image,record))


def atomic_png(image,target,managed_root=None):
    target=Path(target).resolve()
    if managed_root and Path(managed_root).resolve() in target.parents:raise ValueError('Export inside managed data directory refused')
    if target.exists():raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True);temp=target.with_name('.'+target.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temp.open('wb') as f:
            Image.fromarray(image).save(f,format='PNG',compress_level=1);f.flush();os.fsync(f.fileno())
        # Hard-link publishes without replacing any pre-existing user file.
        if os.name=='nt':os.rename(str(temp),str(target)) # Windows rename refuses an existing target
        else:os.link(str(temp),str(target))
    finally:
        if temp.exists():temp.unlink()


def view(record,image,kind='context',padding=4,scale=16):
    if kind=='original':return image
    x,y,w,h=record.get('region') or record['box'];p=0 if kind=='box' else padding
    left,top=max(0,x-p),max(0,y-p);right,bottom=min(image.shape[1],x+w+p),min(image.shape[0],y+h+p)
    crop=image[top:bottom,left:right].copy()
    if kind=='scientific':
        indices=membership(record,image);mask=np.zeros(image.shape[:2],bool);mask.reshape(-1)[indices]=True
        local=mask[top:bottom,left:right];edge=local.copy();pad=np.pad(local,1)
        interior=local.copy()
        for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):interior&=pad[1+dy:1+dy+local.shape[0],1+dx:1+dx+local.shape[1]]
        edge&=~interior;crop[edge]=[255,255,255]
    if kind in ('pixels','scientific'):
        crop=np.asarray(Image.fromarray(crop).resize((crop.shape[1]*scale,crop.shape[0]*scale),Image.Resampling.NEAREST))
    return crop
