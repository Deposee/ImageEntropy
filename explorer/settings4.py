"""Persistent application configuration. Never changes device settings."""
import json
import math
import os
from pathlib import Path
import subprocess
import re
import time

DEFAULTS=dict(width=1920,height=1080,tolerances=[0,8,16,24],min_area=4,capacity=1024,max_points=256,canonical_limit=128,bbox_limit=16384,identity_cap=4096,
    batch='auto',frames=1000,continuous=True,seconds=0.,max_temp=82.,cool_temp=76.,emergency_temp=87.,max_power=0.,max_util=100.,telemetry_max_age=6.,
    telemetry_interval=2.,art_min_area=12,art_score=.62,art_budget_mib=512.,art_max_images=256,storage_gb=2.,thumbnail_cache_mib=32,
    export_directory='exports',label='default',objectives=['scientific','geometric','artistic'],exceptional_log10=-6.,quiet=True,allow_missing_telemetry=False)


def load(root):
    path=Path(root)/'phase4_config.json';result=dict(DEFAULTS)
    if path.exists():result.update(json.loads(path.read_text()))
    return result


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    with temp.open('w',encoding='utf-8') as f:json.dump(value,f);f.flush();os.fsync(f.fileno())
    # Windows readers may briefly open without FILE_SHARE_DELETE. Do not turn
    # that millisecond sharing race into a failed engine after a valid commit.
    try:
        for attempt in range(12):
            try:os.replace(str(temp),str(path));break
            except PermissionError:
                if attempt==11:raise
                time.sleep(min(.1,.005*2**attempt))
    finally:
        if temp.exists():temp.unlink()


def hardware_limits():
    flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    result=subprocess.run(['nvidia-smi','--id=0','-q','-d','TEMPERATURE'],capture_output=True,text=True,timeout=3,creationflags=flags)
    limits={}
    for key,label in (('operating','GPU Max Operating Temp'),('shutdown','GPU Shutdown Temp'),('slowdown','GPU Slowdown Temp')):
        match=re.search(re.escape(label)+r'\s*:\s*(\d+) C',result.stdout)
        if match:limits[key]=int(match.group(1))
    return limits


def validate(c,limits=None):
    for key in ('width','height','frames','min_area','capacity','max_points','canonical_limit','bbox_limit','identity_cap','art_max_images','art_min_area','thumbnail_cache_mib'):
        if type(c[key]) is not int:raise ValueError(key+' must be an integer')
    for key in ('max_temp','cool_temp','emergency_temp','seconds','storage_gb','art_budget_mib','telemetry_interval','telemetry_max_age'):
        if not math.isfinite(float(c[key])):raise ValueError('Nonfinite '+key)
    ceiling=min(90,(limits or {}).get('operating',91)-1,(limits or {}).get('shutdown',95)-5,(limits or {}).get('slowdown',92)-1)
    if not 0<=c['cool_temp']<=c['max_temp']-2 or not c['max_temp']<c['emergency_temp']<=ceiling:
        raise ValueError('Require resume <= pause-2, pause < emergency <= {} C'.format(ceiling))
    if c['max_temp']>82 and not limits:raise ValueError('Elevated limits require readable hardware temperature limits')
    if not .5<=c['telemetry_interval']<=3 or c['telemetry_max_age']<2*c['telemetry_interval']:raise ValueError('Invalid telemetry cadence/freshness')
    if c['storage_gb']<=0 or c['art_budget_mib']<=0 or c['seconds']<0 or int(c['frames'])<1:raise ValueError('Invalid duration/storage')
    if min(int(c[k]) for k in ('width','height','min_area','capacity','max_points','canonical_limit','bbox_limit','identity_cap','art_max_images','art_min_area'))<1:raise ValueError('Invalid positive count')
    if min(c['width'],c['height'])<16 or c['width']*c['height']*3>=2**31:raise ValueError('Invalid image dimensions')
    if not c['tolerances'] or any(not 0<=int(t)<=255 for t in c['tolerances']):raise ValueError('Tolerances must be 0..255')
    if c['canonical_limit']>c['max_points'] or c['max_points']>4096 or c['bbox_limit']>1048576:raise ValueError('Invalid bounded geometry limits')
    if str(c['batch'])!='auto' and not 1<=int(c['batch'])<=32:raise ValueError('Batch must be auto or 1..32')
    if not 0<=c['art_score']<=1 or not 1<=c['thumbnail_cache_mib']<=256:raise ValueError('Invalid cache/admission setting')
    if not 0<c['max_util']<=100 or c['max_power']<0 or c['exceptional_log10']>0:raise ValueError('Invalid throttle or rarity threshold')
    if not all(math.isfinite(float(c[k])) for k in ('art_score','max_util','max_power','exceptional_log10')):raise ValueError('Nonfinite numerical setting')
    return c


def save(root,changes):
    unknown=set(changes)-set(DEFAULTS)
    if unknown:raise ValueError('Unknown settings: '+','.join(unknown))
    c=load(root);c.update(changes);validate(c,hardware_limits());atomic_json(Path(root)/'phase4_config.json',c);return c
