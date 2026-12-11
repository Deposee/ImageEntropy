"""Read-only GUI attachment endurance probe. Never stops the independent engine."""
import argparse
import json
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import time
from PySide6 import QtCore as C,QtWidgets as W
from explorer.gui4 import Window,configure
from explorer.control4 import status
from live_stats import ram_mib


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--seconds',type=float,default=300);p.add_argument('--output',default='validation/phase4_gui_soak.json');a=p.parse_args()
    deadline=time.monotonic()+180
    while time.monotonic()<deadline:
        s=status(a.data)
        if s.get('fresh') and not s.get('finished') and s.get('run'):break
        time.sleep(.2)
    else:raise RuntimeError('No compatible engine started in the wait period')
    app=W.QApplication([]);configure(app);window=Window(a.data);errors=[];window.work.error=lambda x:errors.append(str(x));window.show()
    started=last=time.monotonic();gaps=[];samples=[];sampled=0.;peak_ram=0.
    while time.monotonic()-started<a.seconds:
        now=time.monotonic();gaps.append(now-last);last=now;app.processEvents();time.sleep(.02)
        if now-sampled>=5:
            sampled=now;ram=ram_mib() or 0;peak_ram=max(peak_ram,ram)
            samples.append(dict(elapsed=now-started,ram_mib=ram,frame_cache=window.backend.frames.bytes,thumbnail_cache=window.backend.cache_bytes,pending=len(window.work.callbacks),state=status(a.data).get('state')))
    window.grab().save(str(Path(a.output).with_suffix('.png')));window.timer.stop()
    deadline=time.monotonic()+15
    while window.work.callbacks and time.monotonic()<deadline:app.processEvents();time.sleep(.02)
    window.close();app.processEvents()
    result=dict(elapsed_seconds=time.monotonic()-started,qt_platform=os.environ.get('QT_QPA_PLATFORM'),max_event_gap_seconds=max(gaps),p99_event_gap_seconds=sorted(gaps)[int(len(gaps)*.99)],peak_ram_mib=peak_ram,
        errors=errors,samples=samples,cache_bounded=all(x['frame_cache']<=64*1024**2 and x['thumbnail_cache']<=window.backend.cache_limit and x['pending']<=4 for x in samples))
    Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))


if __name__=='__main__':main()
