"""Read-only validation evidence collector; does not initialize CUDA."""
import json
from pathlib import Path
import sqlite3


def collect(root):
    root=Path(root);db=sqlite3.connect((root/'discoveries.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    tables={r[0] for r in db.execute('select name from sqlite_master')};result={}
    if 'p3_runs' in tables:
        result['runs']=[dict(zip(('id','seed','next','inflight','confirmed','skipped','state','runtime'),r)) for r in db.execute('select id,seed,next_frame,inflight,confirmed,skipped,state,runtime from p3_runs')]
        for r in result['runs']:assert r['next']==r['confirmed']+r['skipped']+r['inflight']
        result['benchmarks']=[json.loads(r[0]) for r in db.execute('select metadata from p3_benchmarks order by id')]
        for table in ('p3_records','p3_hist','p3_coverage','p3_populations','p3_art','p3_intents'):
            result[table+'_rows']=db.execute('select count(*) from '+table).fetchone()[0]
        result['invalid_coverage']=db.execute('select count(*) from p3_coverage where evaluated>eligible').fetchone()[0]
        assert not result['invalid_coverage']
        result['eligible_components']=db.execute("select coalesce(sum(evaluated),0) from p3_coverage where metric='area'").fetchone()[0]
        result['art_counts']=list(db.execute('select status,protected,count(*),sum(bytes) from p3_art group by status,protected'))
    else:
        result['runs']=list(db.execute('select images,runtime,skipped from runs'))
        result['benchmarks']=[json.loads(r[0]) for r in db.execute('select metadata from benchmarks')]
    result['database_integrity']=db.execute('pragma integrity_check').fetchone()[0];assert result['database_integrity']=='ok'
    db.close();result['files']=sum(1 for p in root.rglob('*') if p.is_file())
    result['storage_bytes']=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    result['png_files']=[str(p.relative_to(root)) for p in root.rglob('*.png')]
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',nargs='+');p.add_argument('--output');a=p.parse_args()
    result={name:collect(name) for name in a.data};text=json.dumps(result,indent=2)
    if a.output:Path(a.output).write_text(text)
    else:print(text)
