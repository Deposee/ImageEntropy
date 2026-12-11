"""Phase 4 adapters keep the Phase 3 baseline executable and untouched."""
import json
import math
from pathlib import Path
import re
import subprocess
import time
from . import monitor3
from .monitor3 import Deadline
from .stats3 import Store as BaseStore
from .catalog4 import schema,migrate,register,reconcile_originals
from .provenance3 import fingerprint as baseline_fingerprint,source_bundle as baseline_bundle
from .control4 import Service
from .settings4 import load,hardware_limits,validate

ACTIVE=None
CONFIG=None


class Monitor(monitor3.Monitor):
    def __init__(self,*args,**kwargs):
        self.config=CONFIG or load('.');self.thermal_paused=0.;self.manual_paused=0.;self.emergency=None;self.service=ACTIVE;self.cooldown_started=None
        self.limits=hardware_limits();validate(self.config,self.limits)
        if self.config['max_temp']>82:print('Elevated temperature policy explicitly selected: {} / {} C; emergency {} C'.format(self.config['max_temp'],self.config['cool_temp'],self.config['emergency_temp']),flush=True)
        super().__init__(*args,**kwargs)
    def _query(self):
        super()._query()
        try:
            flags=subprocess.CREATE_NO_WINDOW if __import__('os').name=='nt' else 0
            q=subprocess.run(['nvidia-smi','--id=0','--query-gpu=fan.speed','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=1,creationflags=flags)
            fan=float(q.stdout.strip()) if q.returncode==0 and q.stdout.strip() not in ('[N/A]','N/A') else None
            with self.lock:
                self.hardware['fan']=fan
                self.hardware['hotspot']=None # unsupported by this driver's public telemetry; never label memory/core as hotspot
                if self.hardware.get('temperature',0)>=self.config['emergency_temp']:self.emergency='Independent emergency core temperature threshold reached'
        except Exception:pass
    def worker(self):
        try:
            while not self.stop.wait(self.config['telemetry_interval']):self._query();self.display()
        except BaseException as exc:
            with self.lock:self.error='Monitor thread failed: '+str(exc)
    def guard(self):
        self.service=ACTIVE
        if self.emergency:raise RuntimeError(self.emergency)
        if self.service:
            self.service.monitor=self
            self.service.poll();self.service.publish(self)
            if self.service.stopping:raise KeyboardInterrupt()
            if self.service.paused:
                start=time.monotonic()
                try:
                    while self.service.paused:
                        if self.emergency:raise RuntimeError(self.emergency)
                        if not self.thread.is_alive() or time.monotonic()-self.updated>self.max_age or self.error:raise RuntimeError('Telemetry failed during manual pause')
                        if time.monotonic()>=self.deadline:raise Deadline()
                        self.service.poll();self.service.publish(self)
                        if self.service.stopping:raise KeyboardInterrupt()
                        time.sleep(.05)
                finally:self.manual_paused+=time.monotonic()-start
        if time.monotonic()>=self.deadline:raise Deadline()
        if not self.thread.is_alive():raise RuntimeError('Hardware monitor thread is not alive')
        if self.required and (self.error or time.monotonic()-self.updated>self.max_age):raise RuntimeError('GPU telemetry stale or unavailable')
        if self.hardware.get('temperature',0)>=self.max_temp:
            start=time.monotonic();self.cooldown_started=start;self.update(status='cooldown')
            try:
                while self.hardware.get('temperature',float('inf'))>self.cool_temp:
                    if self.emergency:raise RuntimeError(self.emergency)
                    if time.monotonic()>=self.deadline:raise Deadline()
                    if not self.thread.is_alive() or self.error or time.monotonic()-self.updated>self.max_age:raise RuntimeError('Telemetry failed during cooldown')
                    if self.service:
                        self.service.poll();self.service.publish(self)
                        if self.service.stopping:raise KeyboardInterrupt()
                    time.sleep(.05)
            finally:
                duration=time.monotonic()-start;self.paused+=duration;self.thermal_paused+=duration;self.cooldown_started=None
    def display(self):
        # Publish only from the engine main thread, never share its SQLite connection.
        super().display()
    def close(self):
        super().close()
        if ACTIVE and ACTIVE.store and hasattr(ACTIVE.store,'run'):
            store=ACTIVE.store;row=store.db.execute('SELECT confirmed,skipped,inflight FROM p3_runs WHERE id=?',(store.run,)).fetchone()
            elapsed=time.monotonic()-self.started
            self.update(confirmed_session_frames=row[0]-getattr(store,'start_confirmed',0),elapsed_seconds=round(elapsed,1),average_fps=round((row[0]-getattr(store,'start_confirmed',0))/max(elapsed,.001),2))
            ACTIVE.publish(self,force=True)


class Store(BaseStore):
    def storage(self):
        import stat
        total=0
        for path in self.root.rglob('*'):
            try:info=path.stat()
            except FileNotFoundError:continue # concurrent IPC publication/consumption
            if stat.S_ISREG(info.st_mode):total+=info.st_size
        return total
    def __init__(self,*args,**kwargs):
        global ACTIVE
        super().__init__(*args,**kwargs)
        if not kwargs.get('readonly'):
            import sqlite3
            self.db.row_factory=sqlite3.Row
            if ACTIVE is None:ACTIVE=Service(self.root)
            migrate(self.db)
            self.original_recovery=reconcile_originals(self.db,self.root)
    def start3(self,settings,resume=False,new=False):
        if resume and new:raise ValueError('Choose resume or new-run')
        if resume:
            # An interrupted Phase 3 stream must not hide a newer completed,
            # compatible Phase 4 stream. Never rewrite historical run states.
            compatible=None
            for row in self.db.execute('SELECT id,settings,seed,next_frame,inflight FROM p3_runs ORDER BY updated DESC'):
                saved=json.loads(row[1])
                if saved.get('fingerprint',{}).get('source_sha256')==settings['fingerprint']['source_sha256']:
                    compatible=(row,saved);break
            if compatible is None:raise ValueError('No compatible Phase 4 stream to resume; keep historical Phase 3 runs with their original CLI or start a new stream')
            row,saved=compatible;self.run,self.settings,self.seed,self.next=row[0],saved,int(row[2]),row[3]
            with self.db:self.db.execute("UPDATE p3_runs SET skipped=skipped+inflight,inflight=0,state='running',updated=? WHERE id=?",(time.time(),self.run))
            settings=saved
        else:settings=super().start3(settings,resume=False,new=new)
        self.start_confirmed=self.db.execute('SELECT confirmed FROM p3_runs WHERE id=?',(self.run,)).fetchone()[0]
        import uuid
        self.invocation=uuid.uuid4().hex
        now=time.time()
        with self.db:
            self.db.execute('INSERT INTO p4_sessions VALUES(?,?,?,?,?) ON CONFLICT(run) DO UPDATE SET ended=NULL,state=excluded.state',
                (self.run,now,None,'running',json.dumps(dict(configuration=CONFIG))))
            self.db.execute('INSERT INTO p4_invocations VALUES(?,?,?,?,?,?,?,?,?)',(self.invocation,self.run,now,None,'running',0,0.,0.,json.dumps(dict(configuration=CONFIG))))
        if ACTIVE:ACTIVE.store=self
        return settings
    def commit3(self,batch,seconds,unused=0):
        with self.db:
            for pop,model in batch.models.items():self.db.execute('INSERT OR IGNORE INTO p3_populations VALUES(?,?)',(pop,json.dumps(model,sort_keys=True)))
            for (pop,metric,bin_value),count in batch.hist.items():
                self.db.execute('INSERT INTO p3_hist VALUES(?,?,?,?) ON CONFLICT(pop,metric,bin) DO UPDATE SET count=count+excluded.count',(pop,metric,bin_value,int(count)))
            for pop,metric in {(p,m) for p,m,k in batch.coverage}:
                self.db.execute('INSERT INTO p3_coverage VALUES(?,?,?,?) ON CONFLICT(pop,metric) DO UPDATE SET eligible=eligible+excluded.eligible,evaluated=evaluated+excluded.evaluated',
                    (pop,metric,batch.coverage[(pop,metric,'eligible')],batch.coverage[(pop,metric,'evaluated')]))
            for row in batch.records:
                self.db.execute('INSERT INTO p3_records VALUES(?,?,?,?,?,?,?,?,?)',row)
                self.db.execute('INSERT INTO p3_leaders VALUES(?,?,?) ON CONFLICT(family) DO UPDATE SET rank=excluded.rank,record_id=excluded.record_id',(row[3],row[4],row[0]))
            for art in batch.art:
                self.db.execute('INSERT INTO p3_art(hash,path,score,protected,metadata,created,bytes,status) VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(hash) DO UPDATE SET protected=max(protected,excluded.protected),score=max(score,excluded.score),status=excluded.status',
                    (art['hash'],art['path'],art['score'],int(art['protected']),json.dumps(art),art['created'],art['bytes'],'present'))
                self.db.execute('DELETE FROM p3_intents WHERE hash=?',(art['hash'],))
            self.db.execute('UPDATE p3_runs SET confirmed=confirmed+?,skipped=skipped+?,inflight=0,runtime=runtime+?,updated=? WHERE id=?',
                (batch.frames,unused,seconds,time.time(),self.run))
            self._commit4(batch)
        for (pop,metric,kind),count in batch.coverage.items():
            if metric=='observed_frames' and kind=='evaluated':self.ordinal_cache[pop]=self.ordinal_cache.get(pop,0)+count

    def _commit4(self,batch):
        for row in batch.records:register(self.db,json.loads(row[7]),row[0],run=self.run,created=row[6])
        for art in batch.art:register(self.db,art['source'],'art:'+art['hash'],'art',run=self.run,created=art['created'])
        for (pop,metric,b),count in batch.hist.items():
            self.db.execute('INSERT INTO p4_session_hist VALUES(?,?,?,?,?) ON CONFLICT(run,pop,metric,bin) DO UPDATE SET count=count+excluded.count',(self.run,pop,metric,b,int(count)))
        for pop,metric in {(p,m) for p,m,k in batch.coverage}:
            self.db.execute('INSERT INTO p4_session_coverage VALUES(?,?,?,?,?) ON CONFLICT(run,pop,metric) DO UPDATE SET eligible=eligible+excluded.eligible,evaluated=evaluated+excluded.evaluated',
                (self.run,pop,metric,batch.coverage[(pop,metric,'eligible')],batch.coverage[(pop,metric,'evaluated')]))

    def finish3(self,state):
        monitor=getattr(ACTIVE,'monitor',None);confirmed=self.db.execute('SELECT confirmed FROM p3_runs WHERE id=?',(self.run,)).fetchone()[0]
        with self.db:
            self.db.execute('UPDATE p4_sessions SET ended=?,state=? WHERE run=?',(time.time(),state,self.run))
            self.db.execute('UPDATE p4_invocations SET ended=?,state=?,frames=?,thermal=?,manual=? WHERE id=?',
                (time.time(),state,confirmed-self.start_confirmed,monitor.thermal_paused if monitor else 0.,monitor.manual_paused if monitor else 0.,self.invocation))
        super().finish3(state)


def fingerprint():
    import hashlib
    result=baseline_fingerprint();root=Path(__file__).parent.parent
    # Presentation/curation modules are tracked separately and do not invalidate
    # generator ABI. Full search-affecting implementation remains fingerprinted.
    for name in ('phase4.py','explorer/runner4.py','explorer/runtime4.py','explorer/observer4.py','explorer/lines4.cu','explorer/catalog4.py','explorer/frames4.py','explorer/control4.py','explorer/settings4.py','explorer/selection4.py'):
        result['files'][name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
    result['implementation']='phase4-v1';result['source_sha256']=hashlib.sha256(json.dumps(dict(files=result['files'],runtime=result['runtime']),sort_keys=True).encode()).hexdigest()
    return result


def source_bundle(manifest):return baseline_bundle(manifest)
