"""Local bounded file IPC; the existing writer lock remains the authority."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import uuid
from .settings4 import atomic_json


def status(root):
    try:
        s=json.loads((Path(root)/'phase4_control'/'status.json').read_text());s['fresh']=time.time()-s['updated']<10
        return s
    except (OSError,ValueError):return dict(state='not connected',fresh=False)


def request(root,action,args=None,wait=10):
    root=Path(root);state=status(root)
    if not state['fresh'] or state.get('finished'):raise RuntimeError('No live compatible Phase 4 engine. Stop legacy engine before offline changes.')
    directory=root/'phase4_control';pending=list(directory.glob('request-*.json'))
    if len(pending)>=32:raise RuntimeError('Control queue full; retry after current action completes')
    identifier=uuid.uuid4().hex;path=directory/('request-'+identifier+'.json');reply=directory/('reply-'+identifier+'.json')
    atomic_json(path,dict(action=action,args=args or {},token=state['token'],id=identifier))
    deadline=time.monotonic()+wait
    while time.monotonic()<deadline:
        if reply.exists():
            value=json.loads(reply.read_text());reply.unlink()
            if not value['ok']:raise RuntimeError(value['error'])
            return value.get('result')
        time.sleep(.05)
    raise TimeoutError('Command pending; do not assume completion')


class Service:
    def __init__(self,root):
        self.root=Path(root);self.directory=self.root/'phase4_control';self.directory.mkdir(parents=True,exist_ok=True)
        self.token=secrets.token_hex(24);self.paused=False;self.stopping=False;self.last_poll=0;self.last_publish=0;self.snapshot={};self.store=None
        for p in list(self.directory.glob('request-*.json')):p.unlink() # old token / prior process requests cannot replay
    def poll(self):
        now=time.monotonic()
        if now-self.last_poll<.15:return
        self.last_poll=now
        for file in sorted(self.directory.glob('request-*.json'))[:8]:
            reply=self.directory/('reply-'+file.stem.split('-',1)[1]+'.json')
            try:
                q=json.loads(file.read_text())
                if q.get('token')!=self.token:raise ValueError('Stale engine token')
                action=q['action'];result=None
                if action=='pause':self.paused=True
                elif action=='resume':self.paused=False
                elif action=='stop':self.stopping=True;self.paused=False
                elif self.store:
                    from .catalog4 import command
                    result=command(self.store.db,self.root,action,q['args'])
                else:raise ValueError('Engine still initializing')
                atomic_json(reply,dict(ok=True,result=result))
            except Exception as exc:atomic_json(reply,dict(ok=False,error=str(exc)))
            finally:file.unlink(missing_ok=True)
        replies=[]
        for path in self.directory.glob('reply-*.json'):
            try:replies.append((path.stat().st_mtime,path))
            except FileNotFoundError:pass # a client consumed its acknowledgement
        for _,old in sorted(replies)[:-64]:
            try:old.unlink(missing_ok=True)
            except PermissionError:pass # a Windows reader will release it; retry next poll
    def publish(self,monitor,force=False):
        if not force and time.monotonic()-self.last_publish<1:return
        self.last_publish=time.monotonic()
        with monitor.lock:values=dict(monitor.values);hardware=dict(monitor.hardware)
        elapsed=time.monotonic()-monitor.started
        state='paused' if self.paused else values.get('status','starting')
        thermal=monitor.thermal_paused+(time.monotonic()-monitor.cooldown_started if monitor.cooldown_started is not None else 0.)
        self.snapshot=dict(updated=time.time(),pid=os.getpid(),token=self.token,state=state,elapsed=elapsed,thermal_paused=thermal,
            thermal_percent=100*thermal/max(elapsed,.001),values=values,hardware=hardware,error=monitor.error,
            target_frames=None if monitor.config['continuous'] else monitor.config['frames'],duration_limit=monitor.config['seconds'],
            telemetry_age=time.monotonic()-monitor.updated)
        self.snapshot['error']=monitor.emergency or monitor.error
        if self.store:
            s=self.store
            row=s.db.execute('SELECT confirmed,skipped,inflight FROM p3_runs WHERE id=?',(s.run,)).fetchone()
            self.snapshot.update(run=s.run,seed=str(s.seed),accounting=list(row),next_frame=s.next)
        atomic_json(self.directory/'status.json',self.snapshot)
    def close(self,state):
        self.snapshot.update(state=state,updated=time.time(),finished=True);atomic_json(self.directory/'status.json',self.snapshot)


def launch(root,resume=False):
    root=Path(root).resolve()
    if status(root).get('fresh') and not status(root).get('finished'):raise RuntimeError('An engine is already connected')
    root.mkdir(parents=True,exist_ok=True)
    from .store import Store as WriterLock
    probe=WriterLock(root);probe.close() # also detects a legacy writer that has no Phase 4 IPC
    command=[sys.executable,str(Path(__file__).parent.parent/'phase4.py'),'run','--data',str(root),'--resume' if resume else '--new-run']
    logs=root/'phase4_engine.log'
    if logs.exists() and logs.stat().st_size>1024**2:logs.replace(root/'phase4_engine.previous.log')
    with logs.open('ab') as out:
        flags=(subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP) if os.name=='nt' else 0
        child=subprocess.Popen(command,stdout=out,stderr=out,stdin=subprocess.DEVNULL,creationflags=flags,close_fds=True,start_new_session=os.name!='nt')
    return dict(pid=child.pid,log=str(logs))
