"""CLI, provenance, held-out calibration, clean exports, budgets and recovery."""
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import numpy as np
from PIL import Image
from explorer.stats3 import Store,Batch,report
from explorer.archive3 import Archive,export
from explorer.provenance3 import fingerprint,GENERATOR,MODEL,reconstruct,raw_hash
from explorer.monitor3 import Monitor,Deadline


def command(*args,ok=True):
    flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    result=subprocess.run([sys.executable,'-B','phase3.py',*map(str,args)],capture_output=True,text=True,timeout=120,creationflags=flags)
    if ok and result.returncode:raise AssertionError(result.stdout+'\n'+result.stderr)
    if not ok and result.returncode==0:raise AssertionError('Expected rejection')
    parsed=[]
    for line in result.stdout.splitlines():
        try:parsed.append(json.loads(line))
        except ValueError:pass
    return result,parsed


def main():
    output={};manifest=fingerprint()
    with TemporaryDirectory(dir='.') as tmp:
        base=Path(tmp);data=base/'curation'
        _,parsed=command('run','--data',data,'--width',32,'--height',32,'--tolerances',64,'--frames',64,'--batch',8,
            '--seed',1234,'--art-min-area',4,'--art-score',0,'--art-max-images',2,'--art-budget-mib',1,'--quiet')
        store=Store(data,readonly=True);result=report(store)
        assert result['runs'][0]['confirmed']==64
        assert all(p['model']['data_origin']=='generated' for p in result['populations'])
        for pop in result['populations']:
            assert pop['distributions']['observed_frames']['evaluated']==64
            assert pop['distributions']['area']['eligible']==pop['distributions']['area']['evaluated']
            assert pop['distributions']['canonical_shape']['evaluated']==sum(n for b,n in pop['distributions']['canonical_shape']['bins'])
        present=[a for a in result['art'] if a['status']=='present']
        assert len(present)<=2 and present
        for art in present:
            path=data/art['path']
            with Image.open(path) as im:original=np.asarray(im.convert('RGB'))
            assert original.shape==(32,32,3) and raw_hash(original)==art['hash']
        record=result['records'][0];identifier=record['id']
        original_path=base/'untouched.png';context_path=base/'context.png';pixels_path=base/'pixels.png';science_path=base/'science.png'
        check=export(store,identifier,'verify');assert check['verification']=='full raw RGB hash verified'
        export(store,identifier,'original',original_path);export(store,identifier,'context',context_path)
        export(store,identifier,'pixels',pixels_path,scale=4);export(store,identifier,'scientific',science_path,scale=4)
        with Image.open(original_path) as im:original=np.asarray(im)
        assert raw_hash(original)==record['metadata']['image_sha256']
        with Image.open(context_path) as im:context=np.asarray(im)
        with Image.open(pixels_path) as im:pixels=np.asarray(im)
        np.testing.assert_array_equal(pixels,np.repeat(np.repeat(context,4,0),4,1))
        assert (data/'phase3_art').exists() and not list((data/'phase3_art').rglob('*crop*'))
        assert not list(data.rglob('shape.bin.z'))
        art_id=present[0]['id'];export(store,art_id,'verify')
        store.close()
        output['curation']=dict(frames=64,present_images=len(present),metadata_records=len(result['records']),
                                clean_original_hashes=True,pixel_preserving_exports=True,no_per_component_files=True)
        _,_=command('report','--data',data,'--output',base/'report.json','--chart',base/'statistics.svg')
        assert (base/'statistics.svg').read_text().startswith('<svg')
        _,_=command('gallery','--data',data,'--mode','science','--limit',3,'--output',base/'gallery.png')
        assert (base/'gallery.png').exists()
        # A completed frozen cohort is separate from held-out evaluation and never archives artwork.
        calibration=base/'calibration'
        _,parsed=command('calibrate','--data',calibration,'--label','cohort','--width',32,'--height',32,'--tolerances',64,
                         '--frames',300,'--batch',16,'--seed',9000,'--quiet')
        calibration_id=next(x['calibration_id'] for x in parsed if 'calibration_id' in x)
        with closing(sqlite3.connect(str(calibration/'discoveries.sqlite'))) as db:
            assert db.execute('SELECT count(*) FROM p3_art').fetchone()[0]==0
            assert db.execute('SELECT count(*) FROM p3_records').fetchone()[0]==0
        command('run','--data',calibration,'--width',32,'--height',32,'--tolerances',64,'--calibration-id',calibration_id,
                '--frames',5,'--batch',1,'--seed',9000,'--new-run','--quiet',ok=False)
        _,parsed=command('run','--data',calibration,'--width',32,'--height',32,'--tolerances',64,'--calibration-id',calibration_id,
                '--frames',16,'--batch',4,'--seed',9001,'--new-run','--quiet')
        with closing(sqlite3.connect(str(calibration/'discoveries.sqlite'))) as db:
            evaluated=[json.loads(r[0]) for r in db.execute('SELECT metadata FROM p3_records')]
        assert evaluated and any(r['empirical'] and r['empirical']['available'] for r in evaluated)
        output['calibration']=dict(training_frames=300,evaluation_frames=16,seeds_disjoint=True,
                                   frozen=calibration_id,empirical_estimates_labeled=True,calibration_artifacts_zero=True)
        # Simulate interruption after durable artifact intent but before the observation transaction.
        recovery=base/'intent';store=Store(recovery);settings=dict(seed=55,fingerprint=manifest,population='search',label='test')
        store.start3(settings);store.reserve3(4);run_id=store.run
        source=dict(seed='55',frame=0,image_dimensions=[16,16],box=[0,0,4,4],origin=0,tolerance=0,
            generator=GENERATOR,observation_model=MODEL,population='search',data_origin='generated')
        image,digest=reconstruct(source);source['image_sha256']=digest
        archive=Archive(store,1,1);artifact=archive.prepare(image,source,1,True,[])
        (recovery/artifact['path']).unlink()  # Protected intent must permit deterministic repair.
        store.close();store=Store(recovery);archive=Archive(store,1,1)
        repaired=archive.reconcile();assert repaired['recovered']==1
        assert (recovery/artifact['path']).exists()
        assert archive.cleanup()['protected_budget_exceeded'] and (recovery/artifact['path']).exists()
        (recovery/artifact['path']).unlink()
        assert archive.reconcile()['recovered']==1,'Committed protected image was not repaired'
        Image.fromarray(np.zeros_like(image)).save(recovery/artifact['path'])
        try:archive.reconcile()
        except ValueError:pass
        else:raise AssertionError('Committed hash corruption was accepted')
        (recovery/artifact['path']).unlink();assert archive.reconcile()['recovered']==1
        unknown=recovery/'phase3_art'/'unknown.png';Image.fromarray(image).save(unknown)
        assert archive.reconcile()['unknown_originals_preserved'] and unknown.exists()
        store.start3(settings,resume=True)
        assert store.next==4 and store.db.execute('SELECT skipped FROM p3_runs WHERE id=?',(run_id,)).fetchone()[0]==4
        store.finish3('complete');store.close()
        output['intent_recovery']=dict(protected_original_rebuilt=True,committed_original_rebuilt=True,corruption_rejected=True,unknown_orphan_preserved=True,hash_verified=True,budget_did_not_delete=True,unconfirmed_explicit=4)
        _,parsed=command('run','--data',base/'budget','--width',32,'--height',32,'--frames',5,'--batch',1,'--storage-gb',.0000001,'--quiet')
        budget=next(x for x in parsed if 'state' in x)
        assert budget['state']=='storage_paused' and budget['frames']==0
        output['storage_budget']=dict(paused_before_generation=True,completed_frames=0)
        # Actual process death and automatic continuation; no old indices are revisited.
        crash=base/'crash';flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
        child=subprocess.Popen([sys.executable,'-B','phase3.py','run','--data',str(crash),'--continuous','--width','32','--height','32',
                                '--batch','4','--quiet'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=flags)
        try:
            deadline=time.monotonic()+30
            while time.monotonic()<deadline:
                if child.poll() is not None:raise AssertionError(child.communicate())
                path=crash/'discoveries.sqlite'
                if path.exists():
                    try:
                        with closing(sqlite3.connect(str(path),timeout=1)) as db:row=db.execute('SELECT confirmed FROM p3_runs').fetchone()
                        if row and row[0]>=8:break
                    except sqlite3.OperationalError:pass
                time.sleep(.02)
            else:raise AssertionError('Child never checkpointed')
            child.kill();child.communicate(timeout=10)
        finally:
            if child.poll() is None:child.kill();child.communicate(timeout=10)
        with closing(sqlite3.connect(str(crash/'discoveries.sqlite'))) as db:
            before=db.execute('SELECT next_frame,confirmed,inflight FROM p3_runs').fetchone()
        _,parsed=command('run','--data',crash,'--resume','--frames',7,'--batch',2,'--quiet')
        with closing(sqlite3.connect(str(crash/'discoveries.sqlite'))) as db:after=db.execute('SELECT next_frame,confirmed,skipped,state FROM p3_runs').fetchone()
        assert after==(before[0]+7,before[1]+7,before[2],'complete'),(before,after)
        output['process_recovery']=dict(before=list(before),after=list(after),repeated_indices=False)
        # Sensor freshness/health and pre-initialization thermal guarding.
        monitor=Monitor(quiet=True)
        try:
            monitor.updated=time.monotonic()-100
            try:monitor.guard()
            except RuntimeError:pass
            else:raise AssertionError('Stale telemetry was accepted')
        finally:monitor.close()
        monitor=Monitor(quiet=True);monitor.stop.set();monitor.thread.join()
        try:
            try:monitor.guard()
            except RuntimeError:pass
            else:raise AssertionError('Dead monitor thread was accepted')
        finally:monitor.close()
        monitor=Monitor(max_temp=1,cool_temp=0,quiet=True,seconds=.2)
        try:
            try:monitor.guard()
            except Deadline:pass
            else:raise AssertionError('Thermal preflight failed to block')
            assert monitor.paused>0
        finally:monitor.close()
        output['safety']=dict(stale_telemetry_rejected=True,thermal_preflight_before_generation=True)
        # Existing archives/metadata remain exportable through their stable generator ABI.
        old=Path('Z:/EntropyProj/validation/final_cli')
        if old.exists():
            copy=base/'legacy';shutil.copytree(old,copy)
            store=Store(copy,readonly=True)
            row=store.db.execute('SELECT id,metadata,archive FROM records LIMIT 1').fetchone()
            if row:
                record=json.loads(row[1]);image,digest=reconstruct(dict(record,image_dimensions=record.get('image_dimensions',[32,32])))
                with Image.open(copy/row[2]/'context.png') as im:expected=np.asarray(im)
                x,y,w,h=record['context_box'];np.testing.assert_array_equal(image[y:y+h,x:x+w],expected)
                export(store,'legacy:'+str(row[0]),'original',base/'legacy_original.png')
                output['legacy']=dict(context_pixels_match=True,clean_original_export=True,historical_files_unchanged=True)
            store.close()
    Path('validation').mkdir(exist_ok=True);Path('validation/phase3_runtime.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
