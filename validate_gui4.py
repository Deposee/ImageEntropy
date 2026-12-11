"""Offscreen Qt interaction tests and screenshots of actual random discoveries."""
import json
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import subprocess
import sys
import time
from PySide6 import QtCore as C,QtWidgets as W
from explorer.gui4 import Window,STYLE,Viewer,configure
from explorer.control4 import status,request


def wait(app,window,seconds=8):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        app.processEvents();time.sleep(.02)
        if not window.work.callbacks:return
    raise AssertionError('Background work did not settle: '+str(window.work.callbacks))


def main():
    root=Path(sys.argv[1] if len(sys.argv)>1 else 'validation/gui_archive').resolve();out=Path('validation');out.mkdir(exist_ok=True)
    app=W.QApplication([]);configure(app);window=Window(root);window.show();wait(app,window);window.timer.stop()
    errors=[];window.work.error=lambda x:errors.append(str(x))
    window.refresh_status();wait(app,window);window.grab().save(str(out/'phase4_overview.png'))
    window.select('Discoveries');wait(app,window);assert len(window.items)>0
    assert len({i['serial'] for i in window.items})==len(window.items)
    window.grab().save(str(out/'phase4_discoveries.png'))
    viewer=Viewer(window,[i['serial'] for i in window.items],0);viewer.show();wait(app,window);assert viewer.item and viewer.array.shape==(1080,1920,3)
    viewer.custom_title.setText('Validation favourite');viewer.tags.setText('validation, pixel art');viewer.bookmark.setChecked(True);viewer.save();wait(app,window)
    assert viewer.item['title']=='Validation favourite' and viewer.item['bookmark']
    viewer.overlay.setCurrentText('Mask');app.processEvents();assert viewer.canvas.overlays
    viewer.overlay.setCurrentText('Clean');assert not viewer.canvas.overlays
    viewer.grab().save(str(out/'phase4_viewer.png'));viewer.close()
    window.select('Statistics');wait(app,window);assert window.population.count()>0;window.population.setCurrentIndex(window.population.count()-1);window.load_stats();wait(app,window);assert window.stats_result['evaluated']>0
    window.grab().save(str(out/'phase4_statistics.png'))
    window.select('Shape atlas');wait(app,window);window.load_atlas();wait(app,window);assert window.atlas_grid.count()==5;window.grab().save(str(out/'phase4_atlas.png'))
    window.select('Sessions');wait(app,window);assert window.table.rowCount()>0
    window.select('Records');wait(app,window);assert window.table.rowCount()>0
    assert window.backend.cache_bytes<=window.backend.cache_limit
    assert not errors,errors
    # Start a compatible process, close the GUI, reopen and reconnect.
    live=out/'gui_process';live.mkdir(exist_ok=True)
    flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    with (live/'engine.log').open('w') as log:
        child=subprocess.Popen([sys.executable,'phase4.py','run','--data',str(live),'--width','32','--height','32','--tolerances','64','--batch','4','--seconds','30','--continuous','--new-run','--quiet'],stdout=log,stderr=log,creationflags=flags)
        try:
            deadline=time.monotonic()+15
            while time.monotonic()<deadline:
                app.processEvents()
                state=status(live)
                if state.get('fresh') and state.get('run') and not state.get('finished') and state.get('pid')==child.pid:break
                if child.poll() is not None:raise AssertionError((live/'engine.log').read_text())
                time.sleep(.05)
            attached=Window(live);attached.show();wait(app,attached);attached.close();app.processEvents();assert child.poll() is None
            reopened=Window(live);reopened.show();wait(app,reopened);assert 'Offline' not in reopened.status.text();reopened.close();app.processEvents()
            request(live,'stop');child.wait(timeout=15);assert child.returncode==0
        finally:
            if child.poll() is None:child.kill();child.wait()
    window.close();app.processEvents()
    result=dict(native_qt=True,background_loading=True,unique_serial_cards=True,full_hd_cpu_viewer=True,persistent_curation=True,clean_optional_overlays=True,
        statistics=True,five_tetromino_atlas=True,sessions_records=True,bounded_thumbnail_cache=True,gui_close_keeps_engine=True,reopen_reconnect=True,screenshots=5)
    (out/'phase4_gui_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
