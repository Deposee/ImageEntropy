"""Geometry/statistics observer and clean reproducible archive. No image construction in search."""
import argparse
import json
import math
from pathlib import Path
import signal
from explorer.runner3 import run
from explorer.stats3 import Store,report
from explorer.archive3 import export


def main():
    def interrupt(signum,frame):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupt)
    if hasattr(signal,'SIGBREAK'):signal.signal(signal.SIGBREAK,interrupt)
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ('run','calibrate'):
        s=sub.add_parser(command);s.add_argument('--data',default='exploration')
        s.add_argument('--width',type=int,default=1920);s.add_argument('--height',type=int,default=1080)
        s.add_argument('--tolerances',type=int,nargs='+',default=[0,8,16,24]);s.add_argument('--seed',type=int)
        s.add_argument('--frames',type=int,default=1000);s.add_argument('--continuous',action='store_true');s.add_argument('--seconds',type=float,default=0)
        s.add_argument('--batch',default='auto');s.add_argument('--resume',action='store_true');s.add_argument('--new-run',action='store_true')
        s.add_argument('--min-area',type=int,default=4);s.add_argument('--capacity',type=int,default=1024)
        s.add_argument('--max-points',type=int,default=256);s.add_argument('--canonical-limit',type=int,default=128)
        s.add_argument('--bbox-limit',type=int,default=16384);s.add_argument('--identity-cap',type=int,default=4096)
        s.add_argument('--objectives',nargs='+',choices=['scientific','geometric','artistic'],default=['scientific','geometric','artistic'])
        s.add_argument('--art-min-area',type=int,default=12);s.add_argument('--art-score',type=float,default=.62)
        s.add_argument('--art-budget-mib',type=float,default=512);s.add_argument('--art-max-images',type=int,default=256)
        s.add_argument('--storage-gb',type=float,default=2);s.add_argument('--exceptional-log10',type=float,default=-6)
        s.add_argument('--max-temp',type=float,default=82);s.add_argument('--cool-temp',type=float,default=76)
        s.add_argument('--max-power',type=float,default=0);s.add_argument('--max-util',type=float,default=100)
        s.add_argument('--telemetry-max-age',type=float,default=6);s.add_argument('--allow-missing-telemetry',action='store_true')
        s.add_argument('--quiet',action='store_true');s.add_argument('--label',default='default');s.add_argument('--calibration-id')
    s=sub.add_parser('report');s.add_argument('--data',default='exploration');s.add_argument('--output');s.add_argument('--chart')
    s=sub.add_parser('gallery');s.add_argument('--data',default='exploration');s.add_argument('--mode',choices=['science','art'],default='science')
    s.add_argument('--output',required=True);s.add_argument('--limit',type=int,default=10)
    s=sub.add_parser('export');s.add_argument('discovery');s.add_argument('--data',default='exploration')
    s.add_argument('--kind',choices=['original','context','pixels','scientific','verify'],default='original')
    s.add_argument('--output');s.add_argument('--scale',type=int,default=16);s.add_argument('--context',type=int,default=4)
    a=p.parse_args()
    if a.command in ('run','calibrate'):
        a.population='calibration' if a.command=='calibrate' else 'search'
        a.tolerances=sorted(set(a.tolerances))
        if a.seed is not None and not 0<=a.seed<2**64:p.error('Seed must be uint64')
        if min(a.width,a.height)<16 or a.width*a.height*3>=2**31:p.error('Dimensions must be >=16 and fit CUDA indexing')
        if not a.tolerances or min(a.tolerances)<0 or max(a.tolerances)>255:p.error('Tolerance must be 0..255')
        if a.batch!='auto' and (not a.batch.isdigit() or not 1<=int(a.batch)<=32):p.error('Batch must be auto or 1..32')
        if min(a.frames,a.min_area,a.capacity,a.max_points,a.canonical_limit,a.bbox_limit,a.identity_cap,a.art_min_area,a.art_max_images)<1:p.error('Counts/limits must be positive')
        if a.min_area>a.width*a.height:p.error('Minimum area exceeds frame')
        if a.canonical_limit>a.max_points:p.error('Canonical limit cannot exceed exact point limit')
        if a.max_points>4096 or a.bbox_limit>1048576:p.error('Exact geometry limits are too large for bounded CPU analysis')
        if not 0<=a.cool_temp<a.max_temp<=100 or not 0<a.max_util<=100 or a.max_power<0:p.error('Invalid thermal/power/utilization limits')
        if not 0<=a.art_score<=1 or a.art_budget_mib<=0 or a.storage_gb<=0 or a.telemetry_max_age<=0 or a.seconds<0 or a.exceptional_log10>0:p.error('Invalid budget, score, duration or rarity limit')
        if not all(math.isfinite(x) for x in (a.seconds,a.art_score,a.art_budget_mib,a.storage_gb,a.telemetry_max_age,a.max_temp,a.cool_temp,a.max_power,a.max_util,a.exceptional_log10)):p.error('Limits must be finite')
        if a.new_run and a.resume:p.error('Choose new-run or resume')
        if a.command=='calibrate' and a.calibration_id:p.error('Calibration cannot evaluate itself')
        run(a)
    else:
        store=Store(a.data,readonly=True)
        try:
            if a.command=='export':
                if a.scale<1 or a.scale>128 or a.context<0:p.error('Invalid export scale/context')
                print(json.dumps(export(store,a.discovery,a.kind,a.output,a.scale,a.context),indent=2))
            elif a.command=='report':
                result=report(store)
                if a.output:Path(a.output).write_text(json.dumps(result,indent=2))
                else:print(json.dumps(result,indent=2))
                if a.chart:
                    from explorer.views3 import chart
                    chart(result,a.chart)
            else:
                from explorer.views3 import gallery
                if not 1<=a.limit<=100:p.error('Gallery limit must be 1..100')
                gallery(store,a.output,a.mode,a.limit)
        finally:store.close()


if __name__=='__main__':main()
