"""Kill an owned child mid-search; verify actual CLI restart and budget pause."""
import json
from contextlib import closing
from pathlib import Path
import os
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


def main():
    flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
    with TemporaryDirectory(dir='.') as tmp:
        data=str(Path(tmp)/'recovery')
        child=subprocess.Popen([sys.executable,'explore.py','--continuous','--width','64','--height','64',
            '--data',data,'--batch','4','--spatial-every','0','--quiet'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=flags)
        before=None;dbfile=Path(data)/'discoveries.sqlite'
        try:
            deadline=time.monotonic()+20
            while time.monotonic()<deadline:
                if child.poll() is not None: raise AssertionError(child.communicate())
                if dbfile.exists():
                    try:
                        with closing(sqlite3.connect(str(dbfile),timeout=1)) as db:
                            row=db.execute('SELECT next_image,images FROM runs').fetchone()
                        if row and row[1]>=8:
                            before=row;break
                    except sqlite3.OperationalError:pass
                time.sleep(0.02)
            assert before is not None,'Child never checkpointed'
            child.kill();child.communicate(timeout=10)
        finally:
            if child.poll() is None:child.kill();child.communicate(timeout=10)
        with closing(sqlite3.connect(str(dbfile))) as db:
            reserved,completed,inflight=db.execute('SELECT next_image,images,inflight FROM runs').fetchone()
            run_id=db.execute('SELECT id FROM runs').fetchone()[0]
        result=subprocess.run([sys.executable,'explore.py','--resume','--data',data,'--images','7','--batch','2','--quiet'],
            capture_output=True,text=True,timeout=30,creationflags=flags)
        assert result.returncode==0,result.stderr
        with closing(sqlite3.connect(str(dbfile))) as db:
            row=db.execute('SELECT id,next_image,images,skipped,state FROM runs').fetchone()
        assert row==(run_id,reserved+7,completed+7,inflight,'complete'),row
        assert '0 bytes in use, 0 bytes reserved' in result.stdout
        budget=str(Path(tmp)/'budget')
        result=subprocess.run([sys.executable,'explore.py','--data',budget,'--width','32','--height','32','--batch','1',
            '--images','10','--storage-gb','0.00001','--quiet'],capture_output=True,text=True,timeout=30,creationflags=flags)
        assert result.returncode==0,result.stderr
        with closing(sqlite3.connect(str(Path(budget)/'discoveries.sqlite'))) as db:
            assert db.execute('SELECT images,state FROM runs').fetchone()==(0,'interrupted')
        cooling=str(Path(tmp)/'cooldown')
        result=subprocess.run([sys.executable,'explore.py','--data',cooling,'--width','32','--height','32','--batch','1',
            '--continuous','--seconds','2','--max-temp','1','--cool-temp','0','--require-telemetry','--quiet'],
            capture_output=True,text=True,timeout=30,creationflags=flags)
        assert result.returncode==0,result.stderr
        with closing(sqlite3.connect(str(Path(cooling)/'discoveries.sqlite'))) as db:
            assert db.execute('SELECT images,state FROM runs').fetchone()==(0,'complete')
            benchmark=json.loads(db.execute('SELECT metadata FROM benchmarks ORDER BY id DESC LIMIT 1').fetchone()[0])
            assert benchmark['paused_seconds']>0
        report=dict(killed_child_reservation=reserved,completed_before_crash=completed,
                    unconfirmed_skipped=inflight,recovered_next=reserved+7,recovered_images=completed+7,
                    budget_pause='Passed: no image generated when protected storage already over budget',
                    thermal_pause='Passed: forced low limit blocked generation and respected the duration limit')
        Path('validation/recovery_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
