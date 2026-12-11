"""Phase 3: complete eligible observation, bounded aggregates, independent record objectives."""
import json
import logging
from logging.handlers import RotatingFileHandler
import math
from pathlib import Path
import secrets
import time
import numpy as np
from .archive3 import Archive
from .geometry3 import VERSION as GEOMETRY_VERSION
from .runtime4 import Monitor,Deadline
from .observer4 import Observer
from .provenance3 import GENERATOR,MODEL,PhiloxSource,raw_hash
from .rarity3 import rarity,VERSION as RARITY_VERSION
from .selection4 import objectives,empirical_tail
from .runtime4 import Store, fingerprint, source_bundle
from .stats3 import Batch,VERSION as STATS_VERSION

OBSERVATION_FIELDS=('width','height','tolerances','min_area','capacity','max_points','canonical_limit','bbox_limit','identity_cap','population','label')


def model_for(args,tolerance,manifest):
    return dict(width=args.width,height=args.height,tolerance=tolerance,min_area=args.min_area,max_points=args.max_points,
        canonical_limit=args.canonical_limit,bbox_limit=args.bbox_limit,identity_cap=args.identity_cap,capacity=args.capacity,
        generator=GENERATOR,observation_model=MODEL,geometry_version=GEOMETRY_VERSION,statistics_version=STATS_VERSION,
        rarity_version=RARITY_VERSION,fingerprint=manifest['source_sha256'],population=args.population,label=args.label,
        data_origin='generated',sampling='none; all eligible cheap descriptors; exact point/bbox limits are reported per descriptor',
        binning='areas/dimensions 1..64 exact then log2; unit scores 32 equal bins; colour range exact bytes; colour variance log1p bins; joint range width 16; holes 0..30 then >=31')


def tune(observer,monitor,store):
    start=time.perf_counter()
    for _ in range(6):
        with store.db:store.db.execute('UPDATE p3_runs SET updated=? WHERE id=?',(time.time(),store.run))
    commit=(time.perf_counter()-start)/6;measurements=[]
    for b in (1,4,8,16,32):
        monitor.guard();start=time.perf_counter();count=0
        for repeat in range(2):
            images=observer.gpu.generate(repeat*b,0,b)
            for image in images:
                monitor.guard()
                for t,summary,components in observer.observe(image,monitor.guard):
                    for _ in components:pass
                count+=1
        elapsed=time.perf_counter()-start
        measurements.append(dict(batch=b,observer_fps=count/elapsed,estimated_checkpointed_fps=count/(elapsed+4*commit)))
    return max(measurements,key=lambda x:x['estimated_checkpointed_fps'])['batch'],measurements


def run(args):
    monitor=store=observer=None;batch=None;reserved=0;done=0;state='error';image=images=None
    timings={};started=time.perf_counter();search_started=None;last_commit=None;calibration=None;recovery={};accounted_runtime=0;components=None
    log=logging.getLogger('phase4');log.setLevel(logging.INFO);handler=None
    try:
        # Acquire the writer lock / control endpoint before thermal waiting.
        # This performs no CUDA work and keeps preflight stoppable from the GUI.
        store=Store(args.data,identity_cap=args.identity_cap)
        monitor=Monitor(args.max_temp,args.cool_temp,args.max_power,args.max_util,args.telemetry_max_age,args.quiet,args.seconds,not args.allow_missing_telemetry)
        monitor.guard()  # No CUDA initialization or benchmark precedes thermal/freshness checks.
        handler=RotatingFileHandler(str(store.root/'phase4_errors.log'),maxBytes=1024**2,backupCount=3)
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'));log.addHandler(handler)
        manifest=fingerprint();settings={name:getattr(args,name) for name in OBSERVATION_FIELDS}
        if args.calibration_id:
            row=store.db.execute('SELECT metadata FROM p3_calibrations WHERE id=?',(args.calibration_id,)).fetchone()
            if not row:raise ValueError('Frozen calibration not found')
            calibration=json.loads(row[0]);args.population='evaluation';settings['population']='evaluation'
        seed=secrets.randbits(64) if args.seed is None else args.seed
        forbidden=set(calibration.get('seeds',[])) if calibration else set()
        if args.seed is not None and str(seed) in forbidden:raise ValueError('Evaluation seed overlaps calibration cohort')
        if args.seed is None:
            while str(seed) in forbidden or store.db.execute('SELECT 1 FROM p3_runs WHERE seed=?',(str(seed),)).fetchone():seed=secrets.randbits(64)
        settings.update(seed=seed,fingerprint=manifest,generator=GENERATOR,calibration_id=args.calibration_id)
        settings=store.start3(settings,args.resume,args.new_run)
        for name in OBSERVATION_FIELDS:setattr(args,name,settings[name])
        if settings.get('calibration_id'):
            calibration=json.loads(store.db.execute('SELECT metadata FROM p3_calibrations WHERE id=?',(settings['calibration_id'],)).fetchone()[0])
            if str(store.seed) in set(calibration['seeds']):raise ValueError('Resumed evaluation seed is not held out')
        provenance=store.root/'phase3_provenance'/(manifest['source_sha256']+'.zip');provenance.parent.mkdir(exist_ok=True)
        if not provenance.exists():store.atomic(provenance,source_bundle(manifest))
        archive=Archive(store,int(args.art_budget_mib*1024**2),args.art_max_images)
        recovery=archive.reconcile(monitor.guard)
        monitor.guard()
        observer=Observer(args.width,args.height,args.tolerances,32 if args.batch=='auto' else int(args.batch),
            args.min_area,args.capacity,args.max_points,args.canonical_limit,args.bbox_limit)
        source=PhiloxSource(observer.gpu)
        if args.batch=='auto':
            selected,measurements=tune(observer,monitor,store)
            store.benchmark3(dict(type='autotune',selected=selected,measurements=measurements,benchmark_seed=0,excluded_from_observations=True))
        else:selected=int(args.batch)
        observer.timings.clear();observer.transfers=0
        search_started=last_commit=time.perf_counter();batch=Batch(store)
        print(json.dumps(dict(run=store.run,seed=str(store.seed),next_frame=store.next,batch=selected,population=args.population,
            source=GENERATOR,model=MODEL,recovery=recovery)),flush=True)
        while args.continuous or done<args.frames:
            monitor.guard()
            if store.storage()>=args.storage_gb*1024**3:state='storage_paused';break
            count=selected if args.continuous else min(selected,args.frames-done)
            first=store.reserve3(count);reserved=count;batch=Batch(store)
            gen_start=time.perf_counter();images=source.generate(first,store.seed,count)
            observer.cp.cuda.get_current_stream().synchronize()
            timings['generation_seconds']=timings.get('generation_seconds',0)+time.perf_counter()-gen_start
            work_start=time.perf_counter()
            for offset,image in enumerate(images):
                monitor.guard();frame=first+offset;local=Batch(store);candidates={};art_candidate=None;exceptional=False
                frame_start=time.perf_counter()
                for tolerance,summary,components in observer.observe(image,monitor.guard):
                    model=model_for(args,tolerance,manifest);stats_start=time.perf_counter();pop=local.population(model,summary)
                    timings['aggregation_seconds']=timings.get('aggregation_seconds',0)+time.perf_counter()-stats_start
                    evaluated=0
                    for c in components:
                        evaluated+=1;stats_start=time.perf_counter();local.component(pop,c,model)
                        timings['aggregation_seconds']+=time.perf_counter()-stats_start
                        if args.population=='calibration':continue
                        # Every possible area threshold and byte colour-range threshold is
                        # searched adaptively, even within a single leaderboard bucket.
                        comparison_count=(args.width*args.height*257+2)*len(args.tolerances)
                        estimates=rarity(c,tolerance,args.width,args.height,comparison_count,
                            (done+offset+1)/max(1e-9,time.perf_counter()-search_started))
                        empirical=empirical_tail(c,calibration,tolerance,model)
                        metadata=dict(c,seed=str(store.seed),frame=frame,image_dimensions=[args.width,args.height],
                            population_frame_ordinal=store.ordinal_cache.get(pop,0)+batch.coverage[(pop,'observed_frames','evaluated')]+1,
                            tolerance=tolerance,edge_tolerance=tolerance,generator=GENERATOR,observation_model=MODEL,
                            provenance_sha256=manifest['source_sha256'],statistics_version=STATS_VERSION,rarity=estimates,
                            empirical=empirical,population=args.population,data_origin='generated',observation_population=pop)
                        metadata['rarity']['log10_run_probability_upper']=min(0,estimates['log10_per_image_probability_upper']+math.log10(max(1,store.next)))
                        metadata['rarity']['run_bound_scope']='finite reserved prefix of this fixed-model run; not an anytime or all-history p-value'
                        for objective,rank in objectives(c,estimates,args.objectives):
                            family=pop+'/'+objective
                            if store.promote(family,rank) and (family not in candidates or tuple(rank)>candidates[family][0]):
                                candidates[family]=(tuple(rank),metadata,pop)
                        rare=min(estimates['log10_per_image_probability_upper'],estimates['log10_size_and_colour_range_probability_upper'])<=args.exceptional_log10
                        exceptional|=rare
                        if ('artistic' in args.objectives and c['area']>=args.art_min_area and c['artistic_score']>=args.art_score) or rare:
                            rank=(int(rare),c['artistic_score'],c['area'],-c['origin'])
                            if art_candidate is None or rank>art_candidate[0]:art_candidate=(rank,metadata)
                    if evaluated!=summary['eligible'] or not summary['complete']:raise RuntimeError('Eligible observation count mismatch; frame will not be committed')
                host=None;digest=None
                if candidates or art_candidate:
                    host=observer.cp.asnumpy(image);digest=raw_hash(host)
                for family,(rank,metadata,pop) in candidates.items():
                    metadata=dict(metadata,image_sha256=digest,selection_policy='independent objectives; all eligible measured before frame reduction')
                    store.stage_record(local,pop,family,rank,metadata)
                if art_candidate and args.population in ('search','evaluation'):
                    _,metadata=art_candidate;metadata=dict(metadata,image_sha256=digest)
                    score=metadata['artistic_score']
                    if archive.want(score,exceptional):
                        art_start=time.perf_counter();local.art.append(archive.prepare(host,metadata,score,exceptional,local.records))
                        timings['image_preservation_seconds']=timings.get('image_preservation_seconds',0)+time.perf_counter()-art_start
                host=None;local.frames=1;batch.merge(local)
                monitor.update(status='observing',confirmed_session_frames=done,batch_completed=batch.frames,
                    eligible_complete=True,last_frame=frame,art_candidates=len(batch.art))
                timings['frame_seconds']=timings.get('frame_seconds',0)+time.perf_counter()-frame_start
            image=images=None
            commit_start=time.perf_counter();runtime=time.perf_counter()-last_commit;store.commit3(batch,runtime);accounted_runtime+=runtime
            timings['database_commit_seconds']=timings.get('database_commit_seconds',0)+time.perf_counter()-commit_start
            eligible_completed=sum(n for (p,m,k),n in batch.coverage.items() if m=='area' and k=='evaluated')
            last_commit=time.perf_counter();done+=batch.frames;batch=None;reserved=0
            art_state=archive.cleanup()
            if art_state['protected_budget_exceeded']:state='storage_paused';break
            elapsed=time.perf_counter()-search_started
            confirmed=store.db.execute('SELECT coalesce(sum(confirmed),0) FROM p3_runs').fetchone()[0]
            monitor.update(status='searching',confirmed_session_frames=done,lifetime_confirmed_frames=confirmed,
                target_frames=None if args.continuous else args.frames,elapsed_seconds=round(elapsed,1),passes=done*len(args.tolerances),
                average_fps=round(done/max(elapsed,1e-9),2),pixels_per_second=round(done*args.width*args.height/max(elapsed,1e-9)),
                current_fps=round(count/max(1e-9,time.perf_counter()-work_start),2),
                eligible_per_second=round(eligible_completed/max(1e-9,time.perf_counter()-work_start)),
                confirmed_records=store.db.execute('SELECT count(*) FROM p3_records WHERE confirmed=1').fetchone()[0],
                art_bytes=art_state['present_bytes'],checkpoint_next=store.next,checkpoint_at=time.monotonic(),
                pool_mib=[round(observer.cp.get_default_memory_pool().used_bytes()/1024**2,1),round(observer.cp.get_default_memory_pool().total_bytes()/1024**2,1)],
                skipped_frames=store.db.execute('SELECT sum(skipped) FROM p3_runs').fetchone()[0])
            monitor.throttle(time.perf_counter()-work_start)
        else:state='complete'
        if state=='error':state='complete'
    except Deadline:state='complete'
    except KeyboardInterrupt:state='interrupted'
    except BaseException:
        log.exception('Phase 3 failed; reservation and confirmed observations preserved')
        raise
    finally:
        image=images=None
        if components is not None and hasattr(components,'close'):components.close()
        try:
            if store and hasattr(store,'run'):
                if batch is not None and reserved:
                    runtime=max(0,time.perf_counter()-(last_commit or started));store.commit3(batch,runtime,unused=reserved-batch.frames);accounted_runtime+=runtime
                    done+=batch.frames;batch=None;reserved=0
                if observer:timings.update(observer.timings,host_transfers=observer.transfers)
                elapsed=time.perf_counter()-(search_started or started)
                with store.db:store.db.execute('UPDATE p3_runs SET runtime=runtime+? WHERE id=?',(max(0,time.perf_counter()-started-accounted_runtime),store.run))
                if monitor:monitor.close()
                result=dict(state=state,frames=done,elapsed_seconds=elapsed,paused_seconds=monitor.paused if monitor else 0,images_per_second=done/max(elapsed,1e-9),
                    thermal_paused_seconds=monitor.thermal_paused,manual_paused_seconds=monitor.manual_paused,
                    total_wall_seconds=time.perf_counter()-started,
                    timings=timings,recovery=recovery,hardware=monitor.summary if monitor else {},storage_bytes=store.storage())
                store.benchmark3(dict(type='session',**result));store.finish3(state)
                if args.population=='calibration' and state=='complete' and done:result['calibration_id']=store.freeze(args.label)
                print(json.dumps(result),flush=True)
        finally:
            try:
                if observer:observer.close()
            finally:
                if monitor:monitor.close()
                if store:store.close()
                if handler:log.removeHandler(handler);handler.close()
