"""Read-only screenshots of the installed Qt interface and actual archived specimens."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import sys
import time
from PySide6 import QtWidgets as W
from explorer.gui4 import Window,Viewer,configure


def wait(app,window):
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        app.processEvents();time.sleep(.02)
        if not window.work.callbacks:
            app.processEvents();time.sleep(.05);app.processEvents();return
    raise RuntimeError('Screenshot background work timed out')


def main():
    root=Path(sys.argv[1] if len(sys.argv)>1 else 'exploration');output=Path('validation/phase4_screenshots');output.mkdir(parents=True,exist_ok=True)
    app=W.QApplication([]);configure(app);window=Window(root);window.show();wait(app,window)
    settled=time.monotonic()+3
    while time.monotonic()<settled:app.processEvents();time.sleep(.03)
    wait(app,window);window.timer.stop();window.grab().save(str(output/'overview.png'))
    window.select('Discoveries');wait(app,window);window.grab().save(str(output/'discoveries.png'))
    if window.items:
        viewer=Viewer(window,[x['serial'] for x in window.items]);viewer.show();wait(app,window);viewer.grab().save(str(output/'viewer.png'));viewer.close()
    window.select('Statistics');wait(app,window);window.population.setCurrentIndex(window.population.count()-1);window.load_stats();wait(app,window);window.grab().save(str(output/'statistics.png'))
    window.select('Shape atlas');wait(app,window);window.atlas_population.setCurrentIndex(window.atlas_population.count()-1);window.load_atlas();wait(app,window);window.grab().save(str(output/'atlas.png'))
    window.close();app.processEvents();print('Saved five read-only GUI screenshots in '+str(output))


if __name__=='__main__':main()
