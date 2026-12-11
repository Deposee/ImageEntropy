"""One telemetry query every two seconds; also supplies application safety limits."""
from datetime import datetime
import json
import math
import os
import subprocess
import threading
import textwrap
import shutil
import time
from live_stats import ram_mib, duration, terminal_ansi


class Monitor:
    def __init__(self,enabled=True):
        self.started=time.perf_counter();self.enabled=enabled;self.hardware={};self.values={}
        self.stop=threading.Event();self.lock=threading.Lock();self.ansi=terminal_ansi() if enabled else False
        self.drawn_lines=0
        self.summary={};self.best={}
        self.thread=threading.Thread(target=self.worker,daemon=True);self.thread.start()

    def update(self,**values):
        with self.lock:
            self.values.update(values)
            if 'best_category' in values:
                self.best[values['best_category']]=values.get('best_size',0)

    def worker(self):
        while not self.stop.is_set():
            try:
                result=subprocess.run(['nvidia-smi','--id=0',
                    '--query-gpu=temperature.gpu,power.draw,utilization.gpu,clocks.current.sm,memory.used,memory.total',
                    '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=1,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                fields=result.stdout.strip().split(',')
                hardware={}
                for key,value in zip(('temperature','power','utilization','clock','memory','capacity'),fields):
                    try:
                        number=float(value.strip())
                        if math.isfinite(number):hardware[key]=number
                    except ValueError: pass
                self.hardware=hardware
                for key,value in hardware.items():
                    bounds=self.summary.setdefault(key,dict(min=value,max=value))
                    bounds['min']=min(bounds['min'],value);bounds['max']=max(bounds['max'],value)
            except (OSError,subprocess.TimeoutExpired): self.hardware={}
            if self.enabled:
                with self.lock:
                    snapshot=dict(self.values)
                    snapshot['category_records']=dict(self.best)
                snapshot.update(clock=datetime.now().astimezone().strftime('%H:%M:%S'),
                                elapsed=duration(time.perf_counter()-self.started),ram_mib=round(ram_mib() or 0),gpu=self.hardware)
                snapshot['checkpoint_age_seconds']=round(time.time()-snapshot.pop('checkpoint_at',time.time()),1)
                # JSON lines are suitable for redirected long-term logs; interactive terminal overwrites one line.
                text=json.dumps(snapshot,separators=(',',':'))
                if self.ansi:
                    v=snapshot;h=self.hardware;done=v.get('session_images',0);target=v.get('target')
                    progress='continuous' if not target else '[{}{}] {:.1f}%'.format('#'*int(20*done/target),'-'*(20-int(20*done/target)),100*done/target)
                    lines=[
                        '{} | {} | {} frames | {} | {}'.format(v['clock'],progress,done,v.get('status','starting'),v['elapsed']),
                        '{} img/s current | {} avg | {} pixels/s | {} edges/s | {} components/s'.format(v.get('images_per_second',0),v.get('average_images_per_second',0),v.get('pixels_per_second',0),v.get('edges_per_second',0),v.get('components_per_second',0)),
                        'Lifetime: {} frames / {}s | records this session: {} | RAM: {} MiB | archive+DB: {} MiB'.format(v.get('lifetime_images',0),v.get('lifetime_runtime_seconds',0),v.get('records_broken',0),v['ram_mib'],v.get('storage_mib',0)),
                        'GPU: {} C | {} W | {}% | {} MHz | VRAM {}/{} MiB'.format(h.get('temperature','N/A'),h.get('power','N/A'),h.get('utilization','N/A'),h.get('clock','N/A'),h.get('memory','N/A'),h.get('capacity','N/A')),
                        'Checkpoint: frame {} / {}s old | best: {} size {} | log10 rarity upper: {} | log10 wait seconds lower: {}'.format(v.get('checkpoint_frame',0),v['checkpoint_age_seconds'],v.get('best_category','--'),v.get('best_size','--'),v.get('rarity_log10_upper','--'),v.get('wait_log10_seconds_lower','--'))]
                    width=max(20,shutil.get_terminal_size().columns-1)
                    lines=[part for line in lines for part in textwrap.wrap(line,width)]
                    prefix='\x1b[{}A'.format(self.drawn_lines-1) if self.drawn_lines>1 else ''
                    print(prefix+'\n'.join('\r\x1b[2K'+line for line in lines),end='',flush=True)
                    self.drawn_lines=len(lines)
                else: print(text,flush=True)
            self.stop.wait(2)

    def close(self):
        if self.stop.is_set(): return
        self.stop.set();self.thread.join()
        if self.enabled and self.ansi: print()
