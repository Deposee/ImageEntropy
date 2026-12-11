"""Read-only evidence: scientific counts, serial links, invocation accounting and closed footprint."""
import argparse
import json
from pathlib import Path
from explorer.catalog4 import connect
from explorer.queries4 import storage


def collect(root):
    db=connect(root);db.execute('BEGIN')
    try:
        result={};result['integrity']=db.execute('PRAGMA integrity_check').fetchone()[0]
        result['runs']=[dict(r) for r in db.execute('SELECT id,seed,next_frame,confirmed,skipped,inflight,runtime,state FROM p3_runs')]
        for r in result['runs']:assert r['next_frame']==r['confirmed']+r['skipped']+r['inflight']
        for table in ('p3_records','p3_hist','p3_coverage','p4_discoveries','p4_links','p4_session_hist','p4_invocations','p4_originals'):
            result[table+'_rows']=db.execute('SELECT count(*) FROM '+table).fetchone()[0]
        result['eligible_components']=db.execute("SELECT coalesce(sum(evaluated),0) FROM p3_coverage WHERE metric='area'").fetchone()[0]
        result['invalid_coverage']=db.execute('SELECT count(*) FROM p3_coverage WHERE evaluated>eligible').fetchone()[0];assert result['invalid_coverage']==0
        result['unresolved_intents']=db.execute('SELECT count(*) FROM p3_intents').fetchone()[0]
        result['invocations']=[dict(r) for r in db.execute('SELECT id,run,started,ended,state,frames,thermal,manual FROM p4_invocations')]
        result['missing_record_links']=db.execute('SELECT count(*) FROM p3_records r WHERE NOT EXISTS(SELECT 1 FROM p4_links l WHERE l.record=r.id)').fetchone()[0]
        assert result['integrity']=='ok' and result['missing_record_links']==0
    finally:db.close()
    result['storage']=storage(root);result['png_files']=[str(p.relative_to(root)) for p in Path(root).rglob('*.png')];return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',nargs='+');p.add_argument('--output',required=True);a=p.parse_args()
    Path(a.output).write_text(json.dumps({root:collect(root) for root in a.data},indent=2));print('Accounting and integrity passed for '+str(len(a.data))+' archives')
