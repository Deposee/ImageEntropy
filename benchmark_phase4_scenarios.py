"""Real independent engine + Qt event-loop workloads. Fixtures remain in benchmark directories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from PySide6 import QtWidgets as W
from explorer.gui4 import Window,configure
from explorer.control4 import status
from explorer.frames4 import reconstruct,atomic_png
from explorer.provenance3 import GENERATOR


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--frames',type=int,default=2000);p.add_argument('--output',default='benchmarks/phase4_scenarios.json');p.add_argument('--modes',nargs='+',default=['cli','dashboard','browse','reconstruct','statistics','export']);a=p.parse_args()
    app=W.QApplication([]);configure(app);results=[];run_root=Path('validation')/('phase4_scenarios_'+str(int(time.time())));run_root.mkdir(parents=True)
    for mode in a.modes:
        root=run_root/mode;root.mkdir();window=None;work=None;executor=ThreadPoolExecutor(max_workers=1);completed=0;last=0;maximum_gap=0;previous=time.monotonic();errors=[]
        with TemporaryDirectory(dir=str(root)) as exports:
            flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
            child=subprocess.Popen([sys.executable,'phase4.py','run','--data',str(root),'--frames',str(a.frames),'--seed','321321','--batch','8','--quiet'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=flags)
            try:
                while child.poll() is None:
                    now=time.monotonic();maximum_gap=max(maximum_gap,now-previous);previous=now
                    app.processEvents()
                    s=status(root)
                    if mode!='cli' and window is None and s.get('run'):
                        window=Window(root);window.work.error=lambda x:errors.append(str(x));window.show()
                        if mode=='browse':window.select('Discoveries');window.sort.setCurrentText('random')
                        if mode=='statistics':window.select('Statistics')
                    if work is not None and work.done():work.result();completed+=1;work=None
                    if now-last>=1 and window:
                        last=now
                        if mode=='browse':window.reload_gallery()
                        elif mode=='statistics' and window.population.count():window.population.setCurrentIndex(window.population.count()-1);window.load_stats()
                        elif mode in ('reconstruct','export') and work is None:
                            frame=completed;target=Path(exports)/(str(frame)+'.png')
                            def background(frame=frame,target=target):
                                image,digest=reconstruct(dict(generator=GENERATOR,seed='7654321',frame=frame,image_dimensions=[1920,1080]))
                                if mode=='export':atomic_png(image,target)
                                return digest
                            work=executor.submit(background)
                    time.sleep(.01)
                stdout,stderr=child.communicate(timeout=10)
                if child.returncode:raise RuntimeError(stdout.decode(errors='replace')+stderr.decode(errors='replace'))
                parsed=[json.loads(line) for line in stdout.decode().splitlines() if line.startswith('{')];result=next(r for r in reversed(parsed) if 'state' in r)
                result.update(mode=mode,background_operations=completed,maximum_driver_event_gap_seconds=maximum_gap,gui_errors=errors,
                    qt_platform=os.environ.get('QT_QPA_PLATFORM'),data=str(root));results.append(result)
                (root/'engine.log').write_bytes(stdout+stderr)
            finally:
                if child.poll() is None:child.kill();child.communicate()
                executor.shutdown(wait=True)
                if window:
                    window.timer.stop();deadline=time.monotonic()+10
                    while window.work.callbacks and time.monotonic()<deadline:app.processEvents();time.sleep(.02)
                    window.close();app.processEvents()
        print(json.dumps(results[-1]),flush=True)
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(dict(frames=a.frames,scope='Separate Full HD engine; Qt offscreen raster rendering by default. Not a measurement of native window-compositor cost. Thermal waits included.',results=results),indent=2))


if __name__=='__main__':main()
