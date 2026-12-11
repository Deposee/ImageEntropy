"""Stable generator identity, complete source manifests and deterministic reconstruction."""
import hashlib
import json
from pathlib import Path
import zipfile
import io
import sys
import sqlite3
import importlib.metadata
import numpy as np
from .gpu import GPU

GENERATOR='philox4x32-10-le-v1'
MODEL='maximal-four-neighbour-rgb-linf-v1'
IMPLEMENTATION='phase3-observer-v1'
FILES=('phase3.py','explorer/gpu.py','explorer/kernels.cu','explorer/geometry_kernels.cu',
       'explorer/geometry3.py','explorer/observer3.py','explorer/rarity3.py','explorer/stats3.py',
       'explorer/archive3.py','explorer/provenance3.py','explorer/monitor3.py','explorer/runner3.py',
       'explorer/selection3.py','explorer/views3.py',
       'reborn.py','live_stats.py','requirements.txt')


def fingerprint():
    root=Path(__file__).parent.parent
    files={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in FILES}
    runtime=dict(python=sys.version.split()[0],sqlite=sqlite3.sqlite_version,
                 packages={p:importlib.metadata.version(p) for p in ('numpy','Pillow','cupy-cuda11x')})
    encoded=json.dumps(dict(files=files,runtime=runtime),sort_keys=True,separators=(',',':')).encode()
    return dict(implementation=IMPLEMENTATION,source_sha256=hashlib.sha256(encoded).hexdigest(),files=files,
                generator=GENERATOR,observation_model=MODEL,runtime=runtime)


def source_bundle(manifest):
    root=Path(__file__).parent.parent;output=io.BytesIO()
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for name in manifest['files']:z.writestr(name,(root/name).read_bytes())
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    return output.getvalue()


def raw_hash(image):
    h,w=image.shape[:2]
    return hashlib.sha256(('RGB8:{}:{}:'.format(w,h)).encode()+image.tobytes(order='C')).hexdigest()


class PhiloxSource:
    """Random-source interface. Alternative source IDs must supply their own provenance/population."""
    identity=GENERATOR
    def __init__(self,gpu):self.gpu=gpu
    def generate(self,first,seed,count):return self.gpu.generate(first,seed,count)


def reconstruct(record):
    # Detector fingerprints intentionally do not gate reconstruction of the stable generator ABI.
    identity=record.get('generator',GENERATOR)
    if identity not in (GENERATOR,'Philox4x32-10, byte little-endian v1'):
        raise ValueError('Unsupported historical generator: '+identity)
    width,height=record['image_dimensions'];g=GPU(width,height,1)
    try:
        g.generate(int(record['frame']),int(record['seed']),1)
        image=g.cp.asnumpy(g.images[0])
    finally:g.close()
    digest=raw_hash(image)
    if record.get('image_sha256') and record['image_sha256']!=digest:raise ValueError('Regenerated image hash mismatch')
    return image,digest


def component_mask(image,record):
    if record.get('observation_model',MODEL)!=MODEL:raise ValueError('Unknown component model for annotation')
    h,w=image.shape[:2];root=int(record['origin']);y,x=divmod(root,w);t=int(record['tolerance'])
    mask=np.zeros((h,w),bool);mask[y,x]=True;stack=[(y,x)];rgb=image.astype(np.int16)
    while stack:
        yy,xx=stack.pop()
        for dy,dx in ((0,1),(1,0),(0,-1),(-1,0)):
            ny,nx=yy+dy,xx+dx
            if 0<=ny<h and 0<=nx<w and not mask[ny,nx] and np.max(np.abs(rgb[ny,nx]-rgb[yy,xx]))<=t:
                mask[ny,nx]=True;stack.append((ny,nx))
    return mask
