"""Console-free Windows entry with visible startup errors, including missing Qt."""
from pathlib import Path
import sys
import traceback


if __name__=='__main__':
    try:
        from phase4 import main
        main(['gui']+sys.argv[1:])
    except Exception as exc:
        log=Path(__file__).with_name('gui_startup_errors.log')
        with log.open('a',encoding='utf-8') as f:f.write(traceback.format_exc()+'\n')
        import ctypes
        ctypes.windll.user32.MessageBoxW(None,'ImgReborn could not open:\n'+str(exc)+'\n\nDetails: '+str(log),'ImgReborn startup error',0x10)
        sys.exit(1)
