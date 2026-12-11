"""ImgReborn native desktop and independent engine, permanent archive serials."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from explorer import catalog4 as catalog,control4 as control,queries4 as queries,settings4 as settings


def write_action(root,action,args):
    state=control.status(root)
    if state.get('fresh') and not state.get('finished'):return control.request(root,action,args,wait=60)
    from explorer.stats3 import Store
    store=Store(root)
    import sqlite3
    store.db.row_factory=sqlite3.Row
    try:catalog.migrate(store.db);return catalog.command(store.db,root,action,args)
    finally:store.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for name in ('gui','run','start','migrate','status','control','list','show','export','gallery','curate','region','collection','stats','atlas','sessions','records','settings'):
        s=sub.add_parser(name);s.add_argument('--data',default='exploration')
        if name in ('run','start'):
            s.add_argument('--resume',action='store_true');s.add_argument('--new-run',action='store_true');s.add_argument('--seed',type=int)
        if name=='run':
            for key,default in settings.DEFAULTS.items():
                if key=='continuous':s.add_argument('--continuous',action='store_true',default=None);s.add_argument('--finite',action='store_true')
                elif isinstance(default,bool):s.add_argument('--'+key.replace('_','-'),action='store_true',default=None)
                elif isinstance(default,list):s.add_argument('--'+key.replace('_','-'),nargs='+',type=int if key=='tolerances' else str)
                else:s.add_argument('--'+key.replace('_','-'),type=type(default) if key!='batch' else str)
        if name=='control':s.add_argument('action',choices=['pause','resume','stop'])
        if name in ('show','export','curate','region'):s.add_argument('serial',nargs='?')
        if name in ('show','list'):s.add_argument('--stream');s.add_argument('--frame',type=int)
        if name in ('list','gallery'):s.add_argument('--sort',choices=list(catalog.SORTS),default='recent');s.add_argument('--limit',type=int,default=10);s.add_argument('--mode',choices=['unique','frames','raw','art'],default='unique')
        if name=='list':s.add_argument('--offset',type=int,default=0);s.add_argument('--filters',default='{}')
        if name=='export':s.add_argument('--kind',choices=['original','context','box','pixels','scientific','verify','locate'],default='original');s.add_argument('--output');s.add_argument('--padding',type=int,default=4);s.add_argument('--scale',type=int,default=16)
        if name=='gallery':s.add_argument('--output',required=True);s.add_argument('--padding',type=int,default=4);s.add_argument('--clean',action='store_true')
        if name=='curate':s.add_argument('--changes',default='{}');s.add_argument('--preserve',action='store_true')
        if name=='region':s.add_argument('--box',type=int,nargs=4,required=True)
        if name=='collection':s.add_argument('name');s.add_argument('--serial')
        if name in ('stats','atlas'):s.add_argument('--population');s.add_argument('--session')
        if name=='stats':s.add_argument('--metric',default='area');s.add_argument('--output')
        if name=='atlas':s.add_argument('--area',type=int,default=4)
        if name=='settings':s.add_argument('--set',default=None)
    a=p.parse_args(argv);root=Path(a.data).resolve();result=None
    if a.command=='gui':
        from explorer.gui4 import launch
        launch(root);return
    if a.command=='run':
        from explorer import runtime4
        from explorer.runner4 import run
        import signal
        signal.signal(signal.SIGTERM,lambda *x:(_ for _ in ()).throw(KeyboardInterrupt()))
        c=settings.load(root)
        for key in settings.DEFAULTS:
            if getattr(a,key,None) is not None:c[key]=getattr(a,key)
        if a.finite or (a.frames is not None and not a.continuous):c['continuous']=False
        settings.validate(c,settings.hardware_limits());runtime4.CONFIG=c;runtime4.ACTIVE=None
        args=SimpleNamespace(**c);args.data=str(root);args.seed=a.seed;args.resume=a.resume;args.new_run=a.new_run;args.population='search';args.calibration_id=None
        if a.seed is not None and not 0<=a.seed<2**64:p.error('Seed must be uint64')
        failed=False
        try:run(args)
        except BaseException:failed=True;raise
        finally:
            if runtime4.ACTIVE:
                state='error' if failed else 'stopped'
                try:
                    db=catalog.connect(root);last=db.execute('SELECT state FROM p3_runs ORDER BY updated DESC LIMIT 1').fetchone();db.close()
                    if not failed and last:state=last[0]
                except Exception:pass
                runtime4.ACTIVE.close(state)
        return
    if a.command=='start':result=control.launch(root,a.resume)
    elif a.command=='status':result=control.status(root)
    elif a.command=='control':result=control.request(root,a.action)
    elif a.command=='settings':result=settings.save(root,json.loads(a.set)) if a.set else settings.load(root)
    elif a.command=='migrate':result=write_action(root,'migrate',{})
    elif a.command=='curate':
        result=write_action(root,'preserve' if a.preserve else 'curate',dict(serial=a.serial,changes=json.loads(a.changes)))
    elif a.command=='region':result=write_action(root,'region',dict(serial=a.serial,box=a.box))
    elif a.command=='collection':result=write_action(root,'collection',dict(name=a.name,serial=a.serial))
    else:
        db=catalog.connect(root)
        try:
            db.execute('BEGIN')
            if a.command=='list':
                f=json.loads(a.filters)
                if a.stream:f['stream']=a.stream
                result=catalog.listing(db,a.limit,a.offset,a.sort,f,'frames' if a.mode=='frames' else 'unique')
                if a.frame is not None:result=[r for r in result if r['frame']==a.frame]
            elif a.command in ('show','export'):
                if a.command=='show' and a.stream and a.frame is not None:
                    result=[catalog.detail(db,catalog.serial(r[0])) for r in db.execute('SELECT id FROM p4_discoveries WHERE stream=? AND frame=?',(a.stream,a.frame))]
                elif a.command=='show':result=catalog.detail(db,a.serial)
                else:
                    from explorer.frames4 import reconstruct,view,atomic_png
                    r=catalog.detail(db,a.serial)['metadata']
                    if a.kind=='locate':
                        h=r.get('image_sha256');row=db.execute('SELECT path FROM p4_originals WHERE hash=?',(h,)).fetchone()
                        if not row:row=db.execute("SELECT path FROM p3_art WHERE hash=? AND status='present'",(h,)).fetchone()
                        result=dict(path=str(root/row[0]) if row else None)
                    else:
                        image,h=reconstruct(r);result=dict(serial=a.serial,sha256=h,verification='verified stored RGB hash' if r.get('image_sha256') else 'historical full hash absent; deterministic ABI reconstruction')
                        if a.kind!='verify':
                            if not a.output:raise ValueError('--output required')
                            if a.padding<0 or not 1<=a.scale<=128:raise ValueError('Invalid padding/scale')
                            atomic_png(view(r,image,a.kind,a.padding,a.scale),a.output,root)
            elif a.command=='gallery':
                from explorer.gallery4 import export_gallery
                result=export_gallery(db,a.output,a.limit,a.sort,a.mode,a.padding,a.clean)
            elif a.command in ('stats','atlas'):
                if not a.population:result=queries.populations(db)
                elif a.command=='stats':
                    result=queries.distribution(db,a.population,a.metric,a.session)
                    if a.output:queries.export_statistics(result,a.output)
                else:result=queries.atlas(db,a.population,a.area)
            elif a.command=='sessions':result=queries.sessions(db)
            elif a.command=='records':result=queries.records(db)
        finally:db.close()
    print(json.dumps(result,indent=2,default=str))


if __name__=='__main__':main()
