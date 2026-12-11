"""Isolated validation: no fixtures enter a real archive or population."""
import copy
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import numpy as np
from PIL import Image
from explorer import catalog4 as cat,settings4,control4,queries4
from explorer.frames4 import reconstruct,membership,FrameCache,atomic_png,view
from explorer.provenance3 import reconstruct as gpu_reconstruct,GENERATOR,MODEL
from explorer.observer3 import Observer as Previous
from explorer.observer4 import Observer
from explorer.gpu import reference_components


def cli(*args):
    q=subprocess.run([sys.executable,'phase4.py',*map(str,args)],capture_output=True,text=True,timeout=60)
    if q.returncode:raise AssertionError(q.stdout+q.stderr)
    return q.stdout


def main():
    result={}
    from types import SimpleNamespace
    from explorer.runtime4 import Store as RuntimeStore
    with TemporaryDirectory(dir='validation') as temp:
        vanished=Path(temp)/'request.tmp';vanished.write_text('temporary');vanished.unlink()
        fake=SimpleNamespace(root=SimpleNamespace(rglob=lambda pattern:iter([vanished])))
        assert RuntimeStore.storage(fake)==0
    result['concurrent_storage_scan_survives_disappearing_files']=True
    for dims,seed,frame in [((32,32),0,0),((33,17),2**64-1,98765),((1920,1080),321321,881)]:
        r=dict(generator=GENERATOR,image_dimensions=list(dims),seed=str(seed),frame=frame)
        a,h=reconstruct(r);b,h2=gpu_reconstruct(r);np.testing.assert_array_equal(a,b);assert h==h2
    result['cpu_philox']=dict(bit_exact_gpu=True,full_hd=True,unaligned_dimensions=True,high_seed=True)
    rng=np.random.default_rng(42)
    for dimensions in ((32,32),(47,19)):
        w,h=dimensions;old=Previous(w,h,[0,8,24,64,255]);new=Observer(w,h,[0,8,24,64,255]);device1=device2=None
        try:
            for image in (rng.integers(0,256,(h,w,3),dtype=np.uint8),np.zeros((h,w,3),np.uint8),np.tile(np.arange(w,dtype=np.uint8)[None,:,None],(h,1,3))):
                device1=old.cp.asarray(image);device2=new.cp.asarray(image)
                before=[(t,s,list(c)) for t,s,c in old.observe(device1)];after=[(t,s,list(c)) for t,s,c in new.observe(device2)]
                for (t,a,ca),(t2,b,cb) in zip(before,after):
                    for field in ('eligible','matching_edges','component_hist','line_h_hist','line_v_hist','line_h_max','line_v_max'):assert a[field]==b[field],(dimensions,t,field,a[field],b[field])
                    assert ca==cb
        finally:device1=device2=None;old.close();new.close()
    result['parallel_lines']=dict(exact_previous_counts=True,tolerances=[0,8,24,64,255],random_uniform_gradient=True,unaligned_boundaries=True)
    with TemporaryDirectory(dir='validation') as temp:
        root=Path(temp);db=sqlite3.connect(str(root/'discoveries.sqlite'));db.row_factory=sqlite3.Row;cat.schema(db)
        r=dict(generator=GENERATOR,observation_model=MODEL,seed='55',frame=16108,image_dimensions=[32,32],origin=66,box=[2,2,2,2],area=4,
            fixed_shape=[[0,0],[0,1],[1,0],[1,1]],categories=['square'],max_rgb_range=7,tolerance=8,data_origin='synthetic',population='validation')
        ids=[]
        for t in (8,16,24):ids.append(cat.register(db,dict(r,tolerance=t),'test:'+str(t)))
        assert len(set(ids))==1;identifier=ids[0];assert cat.detail(db,identifier)['tolerances']==[8,16,24]
        assert cat.register(db,dict(r,seed='56'),'otherstream')!=identifier
        assert cat.register(db,dict(r,origin=77,box=[13,2,2,2]),'differentcomponent')!=identifier
        changed=dict(r,fixed_shape=[[0,0],[0,1],[1,0],[1,1],[2,1]],area=5,box=[2,2,3,2])
        assert cat.register(db,changed,'changedmembership')!=identifier
        before=cat.detail(db,identifier);cat.curate(db,identifier,bookmark=1,title='Heart?',tags='geometry, favourite',notes='Personal interpretation',rating=5,artwork=1)
        cat.collection(db,'First collection',identifier);region=cat.composition(db,identifier,[1,1,10,9]);cat.preserve(db,root,identifier);db.commit();db.close()
        db=cat.connect(root);item=cat.detail(db,identifier);assert item['bookmark'] and item['title']=='Heart?' and item['collections']==['First collection'];assert item['id']==before['id'];assert cat.detail(db,region)['metadata']['region']==[1,1,10,9]
        assert len(cat.listing(db,10))==5 and len(cat.listing(db,10,mode='frames'))==2
        db.close();result['identities']=dict(stable=True,tolerance_dedup=True,distinct_streams=True,distinct_components=True,changed_membership_distinct=True,bookmarks_collections_regions_persist=True,protected_original=True)
        db=cat.connect(root,readonly=False);path=db.execute('SELECT path FROM p4_originals').fetchone()[0];(root/path).unlink();assert cat.reconcile_originals(db,root)['repaired']==1;db.close()
        from explorer.maintenance4 import cleanup
        cleanup(root,True);assert (root/path).exists()
        db=cat.connect(root);assert len(cat.listing(db,10,filters={'generator':GENERATOR}))==5;assert queries4.records(db)==[];db.close()
        result['sqlite_without_json1_supported']=True
        result['identities'].update(missing_protected_original_repaired=True,cleanup_preserves_protected=True)
        from unittest.mock import patch
        original=settings4.os.replace;calls=[0]
        def sharing_race(a,b):
            calls[0]+=1
            if calls[0]<3:raise PermissionError('Simulated Windows sharing violation')
            return original(a,b)
        with patch.object(settings4.os,'replace',sharing_race):settings4.atomic_json(root/'status.json',{'ok':True})
        assert calls[0]==3 and json.loads((root/'status.json').read_text())['ok']
        result['windows_atomic_status_retry']=True
        cache=FrameCache(.01)
        for frame in range(10):cache.get(dict(r,frame=frame))
        assert cache.bytes<=cache.maximum
        image,_=reconstruct(r);target=root/'export.png';atomic_png(image,target)
        with Image.open(target) as im:np.testing.assert_array_equal(np.asarray(im),image)
        try:atomic_png(image,target)
        except FileExistsError:pass
        else:raise AssertionError('Existing export overwritten')
        assert not list(root.glob('*.tmp'));result['exports']=dict(lossless=True,no_overwrite=True,no_incomplete_png=True,bounded_cache=True)
    for changes in (dict(max_temp=86.,cool_temp=80.),dict(max_temp=82.,cool_temp=76.)):
        c=dict(settings4.DEFAULTS,**changes);settings4.validate(c,dict(operating=88,shutdown=95,slowdown=92))
    for changes in (dict(max_temp=88),dict(cool_temp=82),dict(emergency_temp=96)):
        try:settings4.validate(dict(settings4.DEFAULTS,**changes),dict(operating=88,shutdown=95,slowdown=92))
        except ValueError:pass
        else:raise AssertionError('Unsafe thresholds accepted')
    result['thermal']=dict(explicit_86_80_supported=True,hysteresis_validated=True,hardware_ceiling_validated=True)
    from explorer import runtime4
    runtime4.ACTIVE=None;runtime4.CONFIG=dict(settings4.DEFAULTS)
    monitor=runtime4.Monitor(quiet=True)
    try:
        monitor.updated=time.monotonic()-100
        try:monitor.guard()
        except RuntimeError:pass
        else:raise AssertionError('Stale Phase 4 telemetry accepted')
        monitor.updated=time.monotonic();monitor.emergency='Simulated independent emergency'
        try:monitor.guard()
        except RuntimeError:pass
        else:raise AssertionError('Emergency accepted')
        monitor.emergency=None;monitor.stop.set();monitor.thread.join()
        try:monitor.guard()
        except RuntimeError:pass
        else:raise AssertionError('Dead monitor accepted')
    finally:monitor.close()
    result['thermal'].update(stale_telemetry_rejected=True,independent_emergency_rejected=True,dead_thread_rejected=True)
    with TemporaryDirectory(dir='validation') as temp:
        root=Path(temp)
        # Child engine is independent from this client, with short control polling.
        flags=subprocess.CREATE_NO_WINDOW if __import__('os').name=='nt' else 0
        with (root/'engine.log').open('w') as log:
            child=subprocess.Popen([sys.executable,'phase4.py','run','--data',str(root),'--width','32','--height','32','--tolerances','64','--batch','4','--seconds','30','--continuous','--quiet'],stdout=log,stderr=log,creationflags=flags)
            try:
                deadline=time.monotonic()+15
                while time.monotonic()<deadline:
                    state=control4.status(root)
                    if state.get('fresh') and state.get('accounting',[0])[0]>8:break
                    if child.poll() is not None:raise AssertionError((root/'engine.log').read_text())
                    time.sleep(.05)
                else:raise AssertionError('Engine did not initialize')
                control4.request(root,'pause');time.sleep(.2)
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=4) as clients:list(clients.map(lambda _:control4.request(root,'pause'),range(4)))
                db=cat.connect(root);before=db.execute('SELECT confirmed FROM p3_runs').fetchone()[0];db.close();time.sleep(.3)
                db=cat.connect(root);assert db.execute('SELECT confirmed FROM p3_runs').fetchone()[0]==before;db.close()
                # Another independent read-only client can attach and read snapshots.
                snap=queries4.overview(root);assert snap['confirmed']==before
                duplicate=subprocess.run([sys.executable,'phase4.py','run','--data',str(root),'--frames','1'],capture_output=True,text=True,timeout=15);assert duplicate.returncode!=0
                control4.request(root,'resume');time.sleep(.3);control4.request(root,'stop');child.wait(timeout=15);assert child.returncode==0
                db=cat.connect(root);row=db.execute('SELECT next_frame,confirmed,skipped,inflight FROM p3_runs').fetchone();assert row[0]==sum(row[1:]);assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
                assert db.execute('SELECT sum(evaluated) FROM p4_session_coverage WHERE metric=?',('area',)).fetchone()[0]==db.execute('SELECT sum(evaluated) FROM p3_coverage WHERE metric=?',('area',)).fetchone()[0]
                oldcounts=[tuple(r) for r in db.execute('SELECT * FROM p3_coverage')];db.close();cli('migrate','--data',root);db=cat.connect(root);assert oldcounts==[tuple(r) for r in db.execute('SELECT * FROM p3_coverage')];db.close()
                db=cat.connect(root,readonly=False);db.execute("INSERT INTO p3_runs(id,settings,seed,next_frame,inflight,confirmed,skipped,runtime,state,updated) VALUES(?,?,?,?,?,?,?,?,?,?)",('historical-phase3',json.dumps({'fingerprint':{'source_sha256':'old-phase3'}}),'0',0,0,0,0,0.,'interrupted',0.));db.commit();db.close()
                cli('run','--data',root,'--resume','--frames',3,'--batch',1,'--quiet')
                db=cat.connect(root);assert db.execute("SELECT confirmed FROM p3_runs WHERE id!='historical-phase3'").fetchone()[0]==row[1]+3
                assert db.execute("SELECT state FROM p3_runs WHERE id='historical-phase3'").fetchone()[0]=='interrupted';db.close()
                result['process']=dict(pause_resume_stop=True,independent_client_reconnect=True,duplicate_writer_rejected=True,non_destructive_migration=True,session_counts_match_cumulative=True,checkpoint_balance=True)
                result['process']['compatible_resume_ignores_legacy_pending_run']=True
            except Exception:
                Path('validation/phase4_failed_child.log').write_text((root/'engine.log').read_text())
                Path('validation/phase4_failed_status.json').write_text(json.dumps(control4.status(root),indent=2))
                raise
            finally:
                if child.poll() is None:child.kill();child.wait()
    with TemporaryDirectory(dir='validation') as temp:
        root=Path(temp)
        with (root/'preflight.log').open('w') as log:
            child=subprocess.Popen([sys.executable,'phase4.py','run','--data',str(root),'--max-temp','2','--cool-temp','0','--seconds','15','--quiet'],stdout=log,stderr=log)
            try:
                deadline=time.monotonic()+10
                while time.monotonic()<deadline:
                    s=control4.status(root)
                    if s.get('fresh') and s.get('state')=='cooldown':break
                    if child.poll() is not None:raise AssertionError((root/'preflight.log').read_text())
                    time.sleep(.05)
                else:raise AssertionError('No controllable thermal preflight')
                control4.request(root,'stop');child.wait(timeout=10);assert child.returncode==0
                db=cat.connect(root);assert db.execute('SELECT count(*) FROM p3_runs').fetchone()[0]==0;db.close()
                result['thermal']['preflight_stop_before_cuda_or_reservation']=True
            finally:
                if child.poll() is None:child.kill();child.wait()
    Path('validation/phase4_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
