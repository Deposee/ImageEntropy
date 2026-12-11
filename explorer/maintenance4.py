"""Offline, explicitly requested cleanup of unprotected automatic art only."""
import json
from .stats3 import Store
from .archive3 import Archive
from .settings4 import load


def cleanup(root,apply=False):
    # Reuse the authoritative writer lock. Refuse concurrent live cleanup rather
    # than racing image admission. No metadata, manual originals or unknown files
    # are removed by this operation.
    store=Store(root)
    try:
        c=load(root);rows=list(store.db.execute("SELECT bytes,protected FROM p3_art WHERE status='present'"))
        before=dict(images=len(rows),bytes=sum(r[0] for r in rows),protected_images=sum(bool(r[1]) for r in rows))
        result=dict(before=before,budget_bytes=int(c['art_budget_mib']*1024**2),ordinary_image_limit=c['art_max_images'],applied=apply)
        if apply:result['after']=Archive(store,result['budget_bytes'],c['art_max_images']).cleanup()
        return result
    finally:store.close()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',default='exploration');p.add_argument('--apply',action='store_true');a=p.parse_args();print(json.dumps(cleanup(a.data,a.apply),indent=2))
