"""Freshness-checked monitoring starts before CUDA initialization or autotuning."""
import json
import math
import os
import shutil
import subprocess
import threading
import textwrap
import time
from live_stats import ram_mib,terminal_ansi


class Deadline(Exception):pass


class Monitor:
    def __init__(self,max_temp=82,cool_temp=76,max_power=0,max_util=100,max_age=6,quiet=False,seconds=0,required=True):
        self.started=time.monotonic();self.deadline=self.started+seconds if seconds else float('inf')
        self.max_temp,self.cool_temp,self.max_power,self.max_util=max_temp,cool_temp,max_power,max_util
        self.max_age,self.quiet,self.required=max_age,quiet,required;self.values={};self.hardware={};self.updated=0.;self.error=None
        self.summary={};self.stop=threading.Event();self.lock=threading.Lock();self.paused=0.;self.last_display=0.
        self.ansi=terminal_ansi() if not quiet else False
        self.drawn_lines=0
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in (None,'','0'):raise ValueError('This monitor targets physical GPU 0; remapped CUDA_VISIBLE_DEVICES is unsupported')
        self._query()
        self.thread=threading.Thread(target=self.worker,daemon=True);self.thread.start()

    def _query(self):
        try:
            result=subprocess.run(['nvidia-smi','--id=0','--query-gpu=temperature.gpu,power.draw,utilization.gpu,clocks.current.sm,memory.used,memory.total',
                '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=1,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            if result.returncode:raise RuntimeError(result.stderr.strip() or 'nvidia-smi failed')
            values={}
            process_ram=ram_mib()
            if process_ram is not None:values['process_ram_mib']=process_ram
            for name,text in zip(('temperature','power','utilization','clock','memory','capacity'),result.stdout.strip().split(',')):
                try:
                    value=float(text)
                    if math.isfinite(value):values[name]=value
                except ValueError:pass
            needed={'temperature'}|({'power'} if self.max_power else set())|({'utilization'} if self.max_util<100 else set())
            if not needed.issubset(values):raise RuntimeError('Required hardware fields unavailable')
            with self.lock:
                self.hardware=values;self.updated=time.monotonic();self.error=None
                for key,value in values.items():
                    bounds=self.summary.setdefault(key,dict(min=value,max=value));bounds['min']=min(bounds['min'],value);bounds['max']=max(bounds['max'],value)
        except Exception as exc:
            with self.lock:self.error=str(exc)

    def worker(self):
        try:
            while not self.stop.wait(2):self._query();self.display()
        except BaseException as exc:
            with self.lock:self.error='Monitor thread failed: '+str(exc)

    def guard(self):
        if time.monotonic()>=self.deadline:raise Deadline()
        if not self.thread.is_alive():raise RuntimeError('Hardware monitor thread is not alive')
        with self.lock:
            valid=time.monotonic()-self.updated<=self.max_age and self.error is None
            hardware=dict(self.hardware)
        if self.required and not valid:raise RuntimeError('GPU telemetry stale or unavailable: '+str(self.error))
        if hardware.get('temperature',0)>=self.max_temp:
            start=time.monotonic();self.update(status='cooldown')
            try:
                while True:
                    if time.monotonic()>=self.deadline:raise Deadline()
                    with self.lock:
                        fresh=time.monotonic()-self.updated<=self.max_age and self.error is None
                        temperature=self.hardware.get('temperature')
                    if not self.thread.is_alive() or (self.required and not fresh):raise RuntimeError('Telemetry failed during cooldown')
                    if fresh and temperature is not None and temperature<=self.cool_temp:break
                    time.sleep(.1)
            finally:self.paused+=time.monotonic()-start

    def throttle(self,work_seconds):
        with self.lock:h=dict(self.hardware)
        factor=max(1,h.get('power',0)/self.max_power if self.max_power else 1,h.get('utilization',0)/self.max_util)
        delay=min(2.,work_seconds*(factor-1))
        if delay:
            end=time.monotonic()+delay
            while time.monotonic()<end:self.guard();time.sleep(min(.05,max(0,end-time.monotonic())))
            self.paused+=delay

    def update(self,**values):
        with self.lock:self.values.update(values)

    def display(self):
        if self.quiet:return
        with self.lock:snapshot=dict(self.values,gpu=dict(self.hardware),telemetry_age_seconds=round(time.monotonic()-self.updated,2),ram_mib=round(ram_mib() or 0))
        snapshot['checkpoint_age_seconds']=round(time.monotonic()-snapshot.pop('checkpoint_at',time.monotonic()),2)
        text=json.dumps(snapshot,separators=(',',':'))
        if self.ansi:
            s=snapshot;h=s['gpu']
            target=s.get('target_frames');elapsed=s.get('elapsed_seconds',0)
            fraction=min(1,s.get('confirmed_session_frames',0)/target) if target else min(1,(time.monotonic()-self.started)/(self.deadline-self.started)) if math.isfinite(self.deadline) else None
            progress=('['+'#'*int(fraction*20)+'-'*(20-int(fraction*20))+'] {:.1%}'.format(fraction)) if fraction is not None else '[continuous]'
            lines=[
                '{} | elapsed {}s | passes {}'.format(progress,elapsed,s.get('passes',0)),
                '{} | confirmed session {} | lifetime {} | current {} FPS / average {} FPS'.format(s.get('status','starting'),s.get('confirmed_session_frames',0),s.get('lifetime_confirmed_frames',0),s.get('current_fps',0),s.get('average_fps',0)),
                'Pixels/s {} | eligible components/s {} | records {} | art {:.1f} MiB'.format(s.get('pixels_per_second',0),s.get('eligible_per_second',0),s.get('confirmed_records',0),s.get('art_bytes',0)/1024**2),
                'GPU {} C | {} W | {}% | {} MHz | VRAM {}/{} MiB | RAM {} MiB'.format(h.get('temperature','N/A'),h.get('power','N/A'),h.get('utilization','N/A'),h.get('clock','N/A'),h.get('memory','N/A'),h.get('capacity','N/A'),s['ram_mib']),
                'Pool used/reserved {} MiB | checkpoint frame {} age {}s | telemetry age {}s | skipped {}'.format(s.get('pool_mib','--'),s.get('checkpoint_next',0),s['checkpoint_age_seconds'],s['telemetry_age_seconds'],s.get('skipped_frames',0))]
            width=max(20,shutil.get_terminal_size().columns-1);lines=[p for line in lines for p in textwrap.wrap(line,width)]
            prefix='\x1b[{}A'.format(self.drawn_lines-1) if self.drawn_lines>1 else ''
            print(prefix+'\n'.join('\r\x1b[2K'+line for line in lines),end='',flush=True);self.drawn_lines=len(lines)
        else:print(text,flush=True)

    def close(self):
        if self.stop.is_set():return
        self.stop.set();self.thread.join()
        if not self.quiet and self.ansi:print()
