"""Persistent GPU observer of independent uniform RGB noise. No generated patterns."""
import argparse
import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
import math
from pathlib import Path
import secrets
import signal
import time
import numpy as np
from explorer import VERSION
from explorer.gpu import GPU
from explorer.monitor import Monitor
from explorer.rarity import rarity
from explorer.store import Store


def autotune(gpu,tolerances,store=None):
    """Measure full detection workload and durable commit cost, not generation alone."""
    cp=gpu.cp;measurements=[];images=None
    commit_cost=0
    if store is not None:
        commit_started=time.perf_counter()
        for _ in range(8):
            with store.db:store.db.execute('UPDATE runs SET updated=? WHERE id=?',(time.time(),store.run))
        commit_cost=(time.perf_counter()-commit_started)/8
    for batch in (1,2,4,8,16,32):
        if batch>gpu.batch: continue
        gpu.generate(0,0,batch);gpu.detect(gpu.images[0],tolerances[-1])
        start=time.perf_counter()
        for repeat in range(3):
            images=gpu.generate(repeat*batch,0,batch)
            for image in images:
                for tolerance in tolerances: gpu.detect(image,tolerance)
        cp.cuda.get_current_stream().synchronize()
        elapsed=time.perf_counter()-start
        measurements.append(dict(batch=batch,images_per_second=3*batch/(elapsed+6*commit_cost),
                                 kernel_images_per_second=3*batch/elapsed,measured_commit_seconds=commit_cost,
                                 note='Selection includes two estimated durable commits per batch; final throughput is measured separately'))
    return max(measurements,key=lambda x:x['images_per_second'])['batch'],measurements


def family(record):
    return VERSION+':t'+str(record['tolerance'])+':'+record['category']


def run(args):
    store=Store(args.data);gpu=monitor=None;images=image=None
    logger=logging.getLogger('explorer');logger.setLevel(logging.INFO)
    handler=RotatingFileHandler(str(Path(args.data)/'errors.log'),maxBytes=1024**2,backupCount=3)
    logger.addHandler(handler)
    state='error';started=time.perf_counter();done=0;last_storage=0;storage=store.storage()
    histograms={};session_records=0;paused=0;wall_checkpoint=None
    try:
        store.cleanup()
        settings=dict(width=args.width,height=args.height,tolerances=args.tolerances,seed=args.seed,
                      seed_source='os' if args.seed_from_os else 'explicit',
                      algorithm=VERSION,generator='Philox4x32-10, byte little-endian v1',
                      kernel_sha256=hashlib.sha256((Path(__file__).parent/'explorer/kernels.cu').read_bytes()).hexdigest(),
                      spatial_every=args.spatial_every)
        pending=store.db.execute("SELECT 1 FROM runs WHERE state IN ('running','interrupted','error') LIMIT 1").fetchone()
        settings=store.start(settings,resume=args.resume or (bool(pending) and not args.new_run))
        for name in ('width','height','tolerances','spatial_every'):
            setattr(args,name,settings[name])
        gpu=GPU(args.width,args.height,32 if args.batch=='auto' else int(args.batch))
        cp=gpu.cp
        settings['execution']=dict(cupy=cp.__version__,numpy=np.__version__,cuda_driver=cp.cuda.runtime.driverGetVersion(),
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
        with store.db:
            store.db.execute('UPDATE runs SET settings=? WHERE id=?',(json.dumps(settings),store.run))
        if args.batch=='auto':
            batch,measurements=autotune(gpu,args.tolerances,store)
            store.benchmark(dict(type='autotune',algorithm=VERSION,measurements=measurements,
                                 benchmark_seed=0,excluded_from_search_totals=True,
                                 selected_batch=batch,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()))
        else: batch=int(args.batch)
        print('Persistent run:',store.run,'seed:',store.seed,'next frame:',store.next,'batch:',batch,flush=True)
        monitor=Monitor(not args.quiet)
        for name,metadata in store.db.execute('SELECT r.family,r.metadata FROM leaders l JOIN records r ON r.id=l.record'):
            record=json.loads(metadata)
            monitor.update(best_category=name,best_size=record['size'])
        budget=int(args.storage_gb*1024**3)
        families=18*len(args.tolerances)+1
        # Startup compilation/autotuning is excluded from session search runtime.
        started=time.perf_counter();checkpoint=time.time();wall_checkpoint=started;preview_at=started
        while (args.continuous or done<args.images) and (not args.seconds or time.perf_counter()-started<args.seconds):
            if storage>=budget:
                logger.warning('Protected archive reached storage budget; pausing without deleting records')
                state='interrupted';break
            hardware=monitor.hardware
            required={'temperature'}|({'power'} if args.max_power else set())|({'utilization'} if args.max_util<100 else set())
            if args.require_telemetry and not required.issubset(hardware):
                monitor.update(status='waiting for safety telemetry');time.sleep(0.25)
                if time.perf_counter()-started>10: raise RuntimeError('Required GPU safety telemetry unavailable')
                continue
            if hardware.get('temperature',0)>=args.max_temp:
                monitor.update(status='cooldown')
                cool_started=time.perf_counter()
                while monitor.hardware.get('temperature',0)>args.cool_temp and (not args.seconds or time.perf_counter()-started<args.seconds):
                    time.sleep(0.25)
                paused+=time.perf_counter()-cool_started
                continue
            batch_start=time.perf_counter()
            count=batch if args.continuous else min(batch,args.images-done)
            first=store.reserve(count)
            images=gpu.generate(first,store.seed,count)
            histograms={}
            for offset,image in enumerate(images):
                frame=first+offset
                for tolerance in args.tolerances:
                    candidates,hist=gpu.detect(image,tolerance)
                    key=VERSION+':components:t'+str(tolerance)
                    if key not in histograms: histograms[key]=np.zeros(96,np.int64)
                    histograms[key]+=hist
                    observations=VERSION+':observations:t'+str(tolerance)
                    histograms.setdefault(observations,np.zeros(3,np.int64))[:] += [1,2*gpu.n-args.width-args.height,gpu.last_edge_count]
                    for record in candidates:
                        name=family(record)
                        is_record=store.is_record(name,record['size'])
                        record.update(frame=frame,seed=str(store.seed),algorithm=VERSION,
                                      run=store.run,image_dimensions=[args.width,args.height],detected_at=time.time(),
                                      generator=settings['generator'],kernel_sha256=settings['kernel_sha256'],execution=settings['execution'],
                                      rule='4-connected graph; every neighboring edge max RGB difference <= tolerance')
                        fps=(done+offset+1)/max(time.perf_counter()-started,1e-9)
                        record['rarity']=rarity(record,args.width,args.height,families,fps)
                        if not is_record and record['rarity']['log10_per_image_familywise_probability_upper']>args.unusual_log10:
                            continue
                        record['rarity']['reserved_frames_this_run']=store.next
                        record['rarity']['log10_run_familywise_probability_upper']=min(0,
                            record['rarity']['log10_per_image_familywise_probability_upper']+math.log10(max(1,store.next)))
                        record['rarity']['run_bound_scope']='This fixed-configuration run, including reserved/unconfirmed frames; not all historical configurations'
                        crop,mask,meta=gpu.specimen(image,record)
                        component_pixels=np.unpackbits(mask)[:crop.shape[0]*crop.shape[1]].reshape(crop.shape[:2]).astype(bool)
                        colors=crop[component_pixels]
                        meta['rgb_min']=colors.min(axis=0).tolist();meta['rgb_max']=colors.max(axis=0).tolist()
                        record.update(meta)
                        exceptional=record['rarity']['log10_per_image_familywise_probability_upper']<=args.exceptional_log10
                        record.update(tier='exceptional-full-protected' if exceptional else ('record-crop-protected' if is_record else 'unusual-crop-disposable'))
                        full=cp.asnumpy(image) if exceptional else None
                        path=store.archive(record,crop,mask,meta,full)
                        store.record(name,record,path,promote=is_record,protected=is_record or exceptional)
                        storage=store.storage()
                        if storage>budget:store.cleanup(budget);storage=store.storage()
                        session_records+=int(is_record)
                        monitor.update(best_category=name,best_size=record['size'],
                            rarity_log10_upper=record['rarity']['log10_per_image_familywise_probability_upper'],
                            wait_log10_seconds_lower=record['rarity']['log10_wait_seconds_lower_bound'])
                if args.spatial_every and frame%args.spatial_every==0:
                    spatial=gpu.owner.local(image[None])[0]
                    key=VERSION+':spatial_scores'
                    histograms.setdefault(key,np.zeros(100,np.int64))[min(99,int(spatial['score']*100))]+=1
                    name=VERSION+':spatial'
                    rank=int(spatial['score']*10**9)
                    if store.is_record(name,rank):
                        x,y,w,h=spatial['box'] or [0,0,args.width,args.height]
                        crop=cp.asnumpy(image[y:y+h,x:x+w]);mask=np.packbits(np.ones(w*h,np.uint8))
                        record=dict(category='spatial',size=0,rank=rank,score=spatial['score'],frame=frame,seed=str(store.seed),
                            run=store.run,image_dimensions=[args.width,args.height],detected_at=time.time(),
                            generator=settings['generator'],kernel_sha256=settings['kernel_sha256'],execution=settings['execution'],
                            algorithm=VERSION,rarity={'method':'uncalibrated correlation heuristic; not a probability'},
                            box=[x,y,w,h],context_box=[x,y,w,h],mask_shape=[h,w],shape_encoding='row-major-packbits-big')
                        path=store.archive(record,crop,mask,dict(record),cp.asnumpy(image) if spatial['score']>=0.45 else None)
                        store.record(name,record,path);session_records+=1
                        storage=store.storage()
                        if storage>budget:store.cleanup(budget);storage=store.storage()
            images=image=None
            cp.cuda.get_current_stream().synchronize()
            elapsed=time.perf_counter()-batch_start
            edges=count*len(args.tolerances)*(2*gpu.n-args.width-args.height)
            wall_now=time.perf_counter()
            store.checkpoint(count,count*gpu.n,edges,wall_now-wall_checkpoint,histograms)
            wall_checkpoint=wall_now
            checkpoint=time.time();done+=count
            now=time.perf_counter();lifetime=store.totals()
            if now-last_storage>5:
                storage=store.storage();last_storage=now
                if storage>budget: store.cleanup(budget);storage=store.storage()
            if now-preview_at>30 and store.record_breaks:
                store.preview();preview_at=now
            rate=count/max(elapsed,1e-9);average=done/max(now-started,1e-9)
            components=sum(int(np.sum(v)) for k,v in histograms.items() if ':components:' in k)
            monitor.update(status='searching',session_images=done,target=None if args.continuous else args.images,lifetime_images=int(lifetime.get('images',0)),
                images_per_second=round(rate,1),average_images_per_second=round(average,1),
                pixels_per_second=round(rate*gpu.n),edges_per_second=round(edges/max(elapsed,1e-9)),
                components_per_second=round(components/max(elapsed,1e-9)),
                lifetime_runtime_seconds=round(lifetime.get('runtime',0),1),records_broken=session_records,
                storage_mib=round(storage/1024**2,1),checkpoint_frame=store.next,checkpoint_at=checkpoint)
            # Application duty-cycle throttling. Never change device-wide clock/power settings.
            power=hardware.get('power',0);util=hardware.get('utilization',0)
            fraction=max(power/args.max_power if args.max_power else 1,
                         util/args.max_util if args.max_util else 1,1)
            delay=min(2.0,elapsed*(fraction-1))
            if delay: time.sleep(delay);paused+=delay
        else: state='complete'
        monitor.close()
        print(json.dumps(dict(status=state,session_images=done,lifetime=store.totals(),records_broken=session_records,
                              storage_bytes=store.storage(),next_image=store.next,run=store.run)),flush=True)
    except KeyboardInterrupt:
        state='interrupted';print('Interrupted. Reserved unfinished frames will be skipped on recovery.',flush=True)
    except Exception:
        logger.exception('Exploration failed; last committed reservation/checkpoint preserved')
        raise
    finally:
        images=image=None
        if monitor: monitor.close()
        if gpu: gpu.close()
        if hasattr(store,'run'):
            if wall_checkpoint is not None: store.add_runtime(max(0,time.perf_counter()-wall_checkpoint))
            store.preview()
            store.benchmark(dict(type='session',algorithm=VERSION,run=store.run,status=state,images=done,
                wall_seconds=time.perf_counter()-started,paused_seconds=paused,
                hardware_ranges=monitor.summary if monitor else {},storage_bytes=store.storage()))
            store.finish(state);store.cleanup()
        store.close();logger.removeHandler(handler);handler.close()


def main():
    def stop_signal(signum,frame):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,stop_signal)
    if hasattr(signal,'SIGBREAK'):signal.signal(signal.SIGBREAK,stop_signal)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='exploration')
    p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080)
    p.add_argument('--tolerances',type=int,nargs='+',default=[0,8,16,24])
    p.add_argument('--seed',type=int,default=None)
    p.add_argument('--batch',default='auto');p.add_argument('--images',type=int,default=1000)
    p.add_argument('--continuous',action='store_true');p.add_argument('--seconds',type=float,default=0)
    p.add_argument('--resume',action='store_true');p.add_argument('--new-run',action='store_true')
    p.add_argument('--spatial-every',type=int,default=1000)
    p.add_argument('--storage-gb',type=float,default=2)
    p.add_argument('--exceptional-log10',type=float,default=-6)
    p.add_argument('--unusual-log10',type=float,default=-3)
    p.add_argument('--max-temp',type=float,default=82);p.add_argument('--cool-temp',type=float,default=76)
    p.add_argument('--max-power',type=float,default=0);p.add_argument('--max-util',type=float,default=100)
    p.add_argument('--require-telemetry',action='store_true');p.add_argument('--quiet',action='store_true')
    p.add_argument('--report',action='store_true',help='Read a consistent lifetime snapshot, including while the writer runs')
    a=p.parse_args()
    a.seed_from_os=a.seed is None
    a.seed=secrets.randbits(64) if a.seed is None else a.seed
    a.tolerances=sorted(set(a.tolerances))
    if not 0<=a.seed<2**64 or min(a.width,a.height)<16: p.error('Seed must be uint64 and dimensions at least 16')
    if not a.tolerances or min(a.tolerances)<0 or max(a.tolerances)>255: p.error('Tolerances must be 0..255')
    if a.batch!='auto' and (not a.batch.isdigit() or not 1<=int(a.batch)<=32): p.error('Batch must be auto or 1..32')
    if a.storage_gb<=0 or a.images<1 or a.seconds<0 or a.spatial_every<0: p.error('Invalid storage, count, duration or cadence')
    if a.cool_temp>=a.max_temp or a.max_power<0 or not 0<a.max_util<=100: p.error('Invalid safety limits')
    if a.resume and a.new_run: p.error('Choose resume or new-run')
    if not all(math.isfinite(x) for x in (a.seconds,a.storage_gb,a.max_temp,a.cool_temp,a.max_power,a.max_util,a.exceptional_log10,a.unusual_log10)):
        p.error('Numeric limits must be finite')
    if not 0<=a.cool_temp<a.max_temp<=100: p.error('Temperature limits must satisfy 0 <= cool < max <= 100 C')
    if a.exceptional_log10>a.unusual_log10 or a.unusual_log10>0: p.error('Rarity thresholds must satisfy exceptional <= unusual <= 0')
    if a.report:
        store=Store(a.data,readonly=True)
        try:
            print(json.dumps(dict(totals=store.totals(),storage_bytes=store.storage(),preview=str(store.root/'leaders.png'),leaders=list(store.db.execute('SELECT family,size,record FROM leaders')),empirical=store.empirical()),indent=2))
        finally: store.close()
    else: run(a)


if __name__=='__main__': main()
