"""Additive permanent identities and curation. Existing scientific rows are never rewritten."""
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import numpy as np
from .frames4 import membership,recipe,reconstruct,atomic_png,FrameCache
from .provenance3 import GENERATOR,raw_hash


def json_support(db):
    # Windows Python 3.8's bundled SQLite may omit JSON1. Only scalar object
    # paths and json_array are needed; supply deterministic stdlib fallbacks.
    try:db.execute("SELECT json_extract('{}','$.x'),json_array(1)").fetchone()
    except sqlite3.OperationalError:
        def extract(payload,path):
            if payload is None or not str(path).startswith('$.'):return None
            value=json.loads(payload)
            for part in path[2:].split('.'):
                if not isinstance(value,dict):return None
                value=value.get(part)
            return json.dumps(value) if isinstance(value,(dict,list)) else value
        db.create_function('json_extract',2,extract,deterministic=True)
        db.create_function('json_array',-1,lambda *values:json.dumps(values),deterministic=True)


def connect(root,readonly=True):
    path=(Path(root)/'discoveries.sqlite').resolve()
    db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=3) if readonly else sqlite3.connect(str(path),timeout=3)
    db.row_factory=sqlite3.Row;db.execute('PRAGMA busy_timeout=3000');json_support(db)
    return db


def schema(db):
    json_support(db)
    db.executescript('''
    CREATE TABLE IF NOT EXISTS p4_discoveries(id INTEGER PRIMARY KEY AUTOINCREMENT,identity TEXT UNIQUE,stream TEXT,frame INTEGER,membership TEXT,metadata TEXT,created REAL,area INTEGER,colour_range INTEGER,geometry REAL,artistic REAL,rarity REAL,canonical TEXT,bookmark INTEGER DEFAULT 0,artwork INTEGER DEFAULT 0,protected INTEGER DEFAULT 0,title TEXT DEFAULT '',notes TEXT DEFAULT '',tags TEXT DEFAULT '',rating INTEGER DEFAULT 0,region TEXT);
    CREATE TABLE IF NOT EXISTS p4_links(record TEXT PRIMARY KEY,discovery INTEGER,kind TEXT,run TEXT,tolerance INTEGER,category TEXT,metadata TEXT);
    CREATE INDEX IF NOT EXISTS p4_frame ON p4_discoveries(stream,frame);
    CREATE INDEX IF NOT EXISTS p4_created ON p4_discoveries(created,id);
    CREATE INDEX IF NOT EXISTS p4_link_discovery ON p4_links(discovery);
    CREATE TABLE IF NOT EXISTS p4_collections(name TEXT PRIMARY KEY,created REAL);
    CREATE TABLE IF NOT EXISTS p4_collection_items(name TEXT,discovery INTEGER,PRIMARY KEY(name,discovery));
    CREATE TABLE IF NOT EXISTS p4_originals(hash TEXT PRIMARY KEY,path TEXT,bytes INTEGER,protected INTEGER,metadata TEXT);
    CREATE TABLE IF NOT EXISTS p4_sessions(run TEXT PRIMARY KEY,started REAL,ended REAL,state TEXT,metadata TEXT);
    CREATE TABLE IF NOT EXISTS p4_invocations(id TEXT PRIMARY KEY,run TEXT,started REAL,ended REAL,state TEXT,frames INTEGER,thermal REAL,manual REAL,metadata TEXT);
    CREATE TABLE IF NOT EXISTS p4_session_hist(run TEXT,pop TEXT,metric TEXT,bin TEXT,count INTEGER,PRIMARY KEY(run,pop,metric,bin));
    CREATE TABLE IF NOT EXISTS p4_session_coverage(run TEXT,pop TEXT,metric TEXT,eligible INTEGER,evaluated INTEGER,PRIMARY KEY(run,pop,metric));
    CREATE TABLE IF NOT EXISTS p4_state(key TEXT PRIMARY KEY,value TEXT);
    ''');db.commit()


def serial(value):return 'IR-{:08d}'.format(int(value))
def number(value):
    if not str(value).startswith('IR-'):raise ValueError('Use a permanent IR-00000001 serial')
    return int(str(value)[3:])
def stream(record):
    w,h,seed,frame=recipe(record)
    return 'S-'+hashlib.sha256(json.dumps([GENERATOR,str(seed),w,h]).encode()).hexdigest()[:20]


def register(db,record,record_id,kind='p3',run=None,created=None,cache=None):
    if db.execute('SELECT 1 FROM p4_links WHERE record=?',(record_id,)).fetchone():return
    record=dict(record);created=created or time.time();status=None
    try:
        sid=stream(record)
        framehash=record.get('image_sha256')
        if not framehash:framehash=raw_hash(cache.get(record)) if cache else reconstruct(record)[1]
        try:indices=membership(record)
        except ValueError:
            if record.get('category')=='spatial':raise
            indices=membership(record,cache.get(record) if cache else None)
        digest=hashlib.sha256(np.asarray(indices,dtype='<u8').tobytes()).hexdigest()
        identity=hashlib.sha256(json.dumps([sid,int(record['frame']),framehash,digest]).encode()).hexdigest()
    except (ValueError,KeyError) as exc:
        # No guessed dimensions, generator or grouping when historical evidence is insufficient.
        sid='unresolved';digest=None;identity='unresolved:'+record_id;status=str(exc)
    if status:record['provenance_limitation']=status
    rarity=record.get('rarity') or {};bound=rarity.get('log10_per_image_probability_upper')
    db.execute('''INSERT OR IGNORE INTO p4_discoveries(identity,stream,frame,membership,metadata,created,area,colour_range,geometry,artistic,rarity,canonical)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?)''',(identity,sid,record.get('frame'),digest,json.dumps(record),created,record.get('area',record.get('size',0)),record.get('max_rgb_range'),record.get('geometric_significance'),record.get('artistic_score'),bound,record.get('canonical_id')))
    did=db.execute('SELECT id FROM p4_discoveries WHERE identity=?',(identity,)).fetchone()[0]
    db.execute('INSERT OR IGNORE INTO p4_links VALUES(?,?,?,?,?,?,?)',(record_id,did,kind,run,record.get('tolerance'),record.get('objective',record.get('category','art')),json.dumps(record)))
    if kind=='art':db.execute('UPDATE p4_discoveries SET artwork=1 WHERE id=?',(did,))
    return serial(did)


def migrate(db):
    schema(db);cache=FrameCache(32);before=db.execute('SELECT count(*) FROM p4_discoveries').fetchone()[0]
    tables={r[0] for r in db.execute('SELECT name FROM sqlite_master')}
    if 'p3_records' in tables:
        for row in db.execute('SELECT id,run,created,metadata FROM p3_records ORDER BY created,id').fetchall():
            register(db,json.loads(row['metadata']),row['id'],run=row['run'],created=row['created'],cache=cache)
        for row in db.execute('SELECT hash,created,metadata FROM p3_art ORDER BY created').fetchall():
            register(db,json.loads(row['metadata'])['source'],'art:'+row['hash'],'art',created=row['created'],cache=cache)
    if 'records' in tables:
        for row in db.execute('SELECT id,created,metadata,seed,frame FROM records ORDER BY created,id').fetchall():
            r=json.loads(row['metadata']);r.setdefault('seed',row['seed']);r.setdefault('frame',row['frame'])
            if not r.get('image_dimensions'):
                dims={tuple((s['width'],s['height'])) for s in (json.loads(x[0]) for x in db.execute('SELECT settings FROM runs WHERE seed=?',(str(row['seed']),))) if 'width' in s and 'height' in s}
                if len(dims)==1:r['image_dimensions']=list(dims.pop())
            register(db,r,'legacy:'+str(row['id']),'legacy',created=row['created'],cache=cache)
    db.commit();return dict(before=before,after=db.execute('SELECT count(*) FROM p4_discoveries').fetchone()[0],scientific_records_preserved=True)


SORTS={'recent':'d.created DESC,d.id DESC','oldest':'d.created,d.id','area':'d.area DESC','coherence':'d.colour_range IS NULL,d.colour_range ASC',
       'rarity':'d.rarity IS NULL,d.rarity ASC','geometry':'d.geometry DESC','artistic':'d.artistic DESC','random':'random()'}


def listing(db,limit=20,offset=0,sort='recent',filters=None,mode='unique'):
    filters=filters or {};where=[];params=[]
    for field in ('stream','canonical','bookmark','artwork'):
        if filters.get(field) not in (None,''):where.append('d.'+field+'=?');params.append(filters[field])
    for field,sign in (('area_min','>='),('area_max','<='),('date_from','>='),('date_to','<=')):
        if filters.get(field) not in (None,''):where.append(('d.area' if field.startswith('area') else 'd.created')+sign+'?');params.append(float(filters[field]))
    for name in ('category','tolerance','run'):
        if filters.get(name) not in (None,''):
            column='l.category' if name=='category' else 'l.'+name
            where.append('EXISTS(SELECT 1 FROM p4_links l WHERE l.discovery=d.id AND '+column+(' LIKE ?)' if name=='category' else '=?)'))
            params.append('%'+filters[name]+'%' if name=='category' else filters[name])
    if filters.get('query'):
        where.append('(d.title LIKE ? OR d.notes LIKE ? OR d.tags LIKE ?)');params.extend(['%'+filters['query']+'%']*3)
    if filters.get('collection'):
        where.append('EXISTS(SELECT 1 FROM p4_collection_items c WHERE c.discovery=d.id AND c.name=?)');params.append(filters['collection'])
    if filters.get('generator'):
        where.append("json_extract(d.metadata,'$.generator')=?");params.append(filters['generator'])
    if mode=='frames':where.append('d.id=(SELECT min(x.id) FROM p4_discoveries x WHERE x.stream=d.stream AND x.frame=d.frame)')
    sql=' WHERE '+' AND '.join(where) if where else ''
    rows=db.execute('SELECT d.* FROM p4_discoveries d'+sql+' ORDER BY '+SORTS.get(sort,SORTS['recent'])+' LIMIT ? OFFSET ?',params+[min(100,max(1,int(limit))),max(0,int(offset))]).fetchall()
    return [detail(db,serial(row['id']),row) for row in rows]


def detail(db,identifier,row=None):
    row=row or db.execute('SELECT * FROM p4_discoveries WHERE id=?',(number(identifier),)).fetchone()
    if not row:raise KeyError(identifier)
    result=dict(row);result['serial']=serial(row['id']);result['metadata']=json.loads(row['metadata'])
    links=[dict(r) for r in db.execute('SELECT * FROM p4_links WHERE discovery=?',(row['id'],))]
    result['records']=links;result['tolerances']=sorted({r['tolerance'] for r in links if r['tolerance'] is not None})
    result['record_categories']=sorted({r['category'] for r in links if r['category']})
    result['collections']=[r[0] for r in db.execute('SELECT name FROM p4_collection_items WHERE discovery=?',(row['id'],))]
    return result


def curate(db,identifier,**changes):
    did=number(identifier);detail(db,identifier)
    allowed={'bookmark','artwork','protected','title','notes','tags','rating'}
    if set(changes)-allowed:raise ValueError('Unsupported curation field')
    if 'rating' in changes and not 0<=int(changes['rating'])<=5:raise ValueError('Rating must be 0..5')
    for field,value in changes.items():
        if field in ('title','notes','tags') and len(str(value))>16384:raise ValueError('Text too long')
        db.execute('UPDATE p4_discoveries SET '+field+'=? WHERE id=?',(value,did))
    if changes.get('protected'):
        r=detail(db,identifier)['metadata'];digest=r.get('image_sha256')
        db.execute('UPDATE p3_art SET protected=1 WHERE hash=?',(digest,))
        db.execute('UPDATE p4_originals SET protected=1 WHERE hash=?',(digest,))
    return detail(db,identifier)


def composition(db,identifier,box):
    original=detail(db,identifier);r=dict(original['metadata']);w,h,*_=recipe(r);x,y,bw,bh=map(int,box)
    if min(x,y)<0 or min(bw,bh)<1 or x+bw>w or y+bh>h:raise ValueError('Region outside original frame')
    source=dict(r)
    r={key:value for key,value in r.items() if key in ('generator','seed','frame','image_dimensions','image_sha256','provenance_sha256','observation_model')}
    r.update(region=[x,y,bw,bh],box=[x,y,bw,bh],area=bw*bh,categories=['manual composition'],parent_detector_metadata=source,manual_region=True)
    sid=stream(r);identity='region:'+hashlib.sha256(json.dumps([sid,r['frame'],r['region']]).encode()).hexdigest()
    db.execute('INSERT OR IGNORE INTO p4_discoveries(identity,stream,frame,metadata,created,area,bookmark,artwork,region) VALUES(?,?,?,?,?,?,?,?,?)',
        (identity,sid,r['frame'],json.dumps(r),time.time(),bw*bh,1,1,json.dumps(r['region'])))
    return serial(db.execute('SELECT id FROM p4_discoveries WHERE identity=?',(identity,)).fetchone()[0])


def collection(db,name,identifier=None):
    name=name.strip()
    if not name or len(name)>200:raise ValueError('Invalid collection name')
    db.execute('INSERT OR IGNORE INTO p4_collections VALUES(?,?)',(name,time.time()))
    if identifier:db.execute('INSERT OR IGNORE INTO p4_collection_items VALUES(?,?)',(name,number(identifier)))


def preserve(db,root,identifier):
    item=detail(db,identifier);r=item['metadata'];image,digest=reconstruct(r);path=Path('phase4_originals')/digest[:2]/(digest+'.png');target=Path(root)/path
    tables={row[0] for row in db.execute('SELECT name FROM sqlite_master')}
    existing=db.execute('SELECT path FROM p4_originals WHERE hash=?',(digest,)).fetchone()
    if not existing and 'p3_art' in tables:existing=db.execute("SELECT path FROM p3_art WHERE hash=? AND status='present'",(digest,)).fetchone()
    if existing:path=Path(existing[0]);target=Path(root)/path
    if target.exists():
        from PIL import Image
        with Image.open(target) as im:
            if raw_hash(np.asarray(im.convert('RGB')))!=digest:raise ValueError('Preserved original corrupt')
    else:atomic_png(image,target)
    db.execute('INSERT INTO p4_originals VALUES(?,?,?,?,?) ON CONFLICT(hash) DO UPDATE SET protected=1',(digest,str(path),target.stat().st_size,1,json.dumps(r)))
    db.execute('UPDATE p4_discoveries SET protected=1,artwork=1 WHERE id=?',(item['id'],))
    if 'p3_art' in tables:db.execute('UPDATE p3_art SET protected=1 WHERE hash=?',(digest,))
    return str(target)


def command(db,root,action,args):
    if action=='curate':result=curate(db,args['serial'],**args['changes'])
    elif action=='region':result=composition(db,args['serial'],args['box'])
    elif action=='collection':result=collection(db,args['name'],args.get('serial'))
    elif action=='preserve':result=preserve(db,root,args['serial'])
    elif action=='migrate':result=migrate(db)
    else:raise ValueError('Unknown archival action')
    db.commit();return result


def reconcile_originals(db,root):
    from PIL import Image
    root=Path(root).resolve();base=root/'phase4_originals';known=set();repaired=0
    for row in db.execute('SELECT * FROM p4_originals').fetchall():
        digest=row['hash'];known.add(digest);target=(root/row['path']).resolve()
        if base not in target.parents and root/'phase3_art' not in target.parents:raise ValueError('Unsafe preserved-original path')
        if not target.exists():
            image,actual=reconstruct(json.loads(row['metadata']))
            if actual!=digest:raise ValueError('Preserved original provenance mismatch')
            atomic_png(image,target);repaired+=1
        with Image.open(target) as im:actual=raw_hash(np.asarray(im.convert('RGB')))
        if actual!=digest:raise ValueError('Preserved original corrupt: '+str(target))
    unknown=[]
    if base.exists():
        for path in base.rglob('*.png'):
            if path.stem in known:continue
            row=db.execute("SELECT metadata FROM p4_discoveries WHERE json_extract(metadata,'$.image_sha256')=? LIMIT 1",(path.stem,)).fetchone()
            if row:
                with Image.open(path) as im:actual=raw_hash(np.asarray(im.convert('RGB')))
                if actual!=path.stem:raise ValueError('Orphan original corrupt')
                db.execute('INSERT OR IGNORE INTO p4_originals VALUES(?,?,?,?,?)',(actual,str(path.relative_to(root)),path.stat().st_size,1,row['metadata']));repaired+=1
            else:unknown.append(str(path.relative_to(root)))
    db.commit();return dict(repaired=repaired,unknown_originals_preserved=unknown)
