"""Short read-only snapshots, explicit populations and paginated archive views."""
import csv
import io
import json
from pathlib import Path
import time
from .catalog4 import connect,listing,detail,serial
from .control4 import status
from .rarity import edge_probability,fixed_shapes
from .geometry3 import variants,identity


def snapshot(root,fn):
    db=connect(root)
    try:db.execute('BEGIN');return fn(db)
    finally:db.close()


def overview(root):
    def query(db):
        tables={r[0] for r in db.execute('SELECT name FROM sqlite_master')};state=status(root);runs=[]
        for table,count in (('p3_runs','confirmed'),('runs','images')):
            if table in tables:
                for row in db.execute('SELECT settings,'+count+',skipped,inflight FROM '+table):
                    c=json.loads(row[0]);w,h=c.get('width',0),c.get('height',0);runs.append((row[1],w*h,row[2],row[3],len(c.get('tolerances',[])),2*w*h-w-h))
        total=sum(r[0] for r in runs)
        result=dict(state=state,confirmed=total,pixels=sum(r[0]*r[1] for r in runs),rgb_bytes=sum(r[0]*r[1]*3 for r in runs),
            comparisons=sum(r[0]*r[4]*r[5] for r in runs),skipped=sum(r[2] for r in runs),inflight=sum(r[3] for r in runs),catalog_ready='p4_discoveries' in tables)
        result['eligible']=db.execute("SELECT coalesce(sum(evaluated),0) FROM p3_coverage WHERE metric='area'").fetchone()[0] if 'p3_coverage' in tables else 0
        if result['catalog_ready']:
            row=db.execute('SELECT count(*),coalesce(sum(bookmark),0),coalesce(sum(artwork),0) FROM p4_discoveries').fetchone()
            result.update(discoveries=row[0],bookmarks=row[1],artworks=row[2])
            result['original_bytes']=db.execute("SELECT coalesce(sum(bytes),0) FROM (SELECT hash,max(bytes) bytes FROM (SELECT hash,bytes FROM p4_originals UNION ALL SELECT hash,bytes FROM p3_art WHERE status='present') GROUP BY hash)").fetchone()[0]
        result['database_bytes']=0
        for p in (Path(root)/'discoveries.sqlite',Path(root)/'discoveries.sqlite-wal'):
            try:result['database_bytes']+=p.stat().st_size
            except FileNotFoundError:pass
        try:
            import ctypes
            class Memory(ctypes.Structure):
                _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
            memory=Memory();memory.length=ctypes.sizeof(memory)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):result['system_ram']=dict(used=memory.total-memory.available,total=memory.total,percent=memory.load)
        except (AttributeError,OSError):pass
        return result
    return snapshot(root,query)


def populations(db):return [dict(id=r[0],model=json.loads(r[1])) for r in db.execute('SELECT id,model FROM p3_populations')]


def distribution(db,pop,metric,run=None):
    model=json.loads(db.execute('SELECT model FROM p3_populations WHERE id=?',(pop,)).fetchone()[0]);params=[pop,metric]
    if run:
        params.append(run);rows=list(db.execute('SELECT bin,count FROM p4_session_hist WHERE pop=? AND metric=? AND run=?',params))
        c=db.execute('SELECT eligible,evaluated FROM p4_session_coverage WHERE pop=? AND metric=? AND run=?',params).fetchone()
    else:
        rows=list(db.execute('SELECT bin,count FROM p3_hist WHERE pop=? AND metric=?',params));c=db.execute('SELECT eligible,evaluated FROM p3_coverage WHERE pop=? AND metric=?',params).fetchone()
    result=dict(model=model,population=pop,metric=metric,session=run,eligible=c[0] if c else 0,evaluated=c[1] if c else 0,bins=[list(r) for r in rows],
        explanation=EXPLANATIONS.get(metric,'Bounded eligible-population aggregate; see binning policy in model. Counts are not calibrated per-frame probabilities.'),
        session_coverage='Phase 4 checkpointed session counts only; historical Phase 3 session aggregates unavailable' if run else 'Cumulative within this exact population only')
    if metric=='neighbor_match':
        count=sum(n for b,n in rows);matches=sum(n for b,n in rows if str(b)=='1')
        result.update(observed_frequency=matches/count if count else None,theoretical_iid_frequency=edge_probability(model['tolerance']))
    return result


EXPLANATIONS={
    'area':'Maximal connected component area. Eligible area >= configured minimum. Bins 0..63 represent areas 1..64, then powers of two.',
    'colour_range':'Maximum whole-component RGB channel range, exact 0..255. This is separate from joining-edge tolerance.',
    'colour_variance':'Mean population variance of the RGB channels, using exact integer sums/squares. 32 log1p bins scaled to the byte-variance maximum 255²/4; bin number is not raw variance.',
    'canonical_shape':'D4 canonical identity frequencies among measured components. Conditional-on-area frequencies are component frequencies, not per-frame probabilities.',
    'category':'Multi-label geometric heuristic categories; bins overlap and must not be summed as unique components.',
    'circularity':'4*pi*area/lattice-perimeter², in 32 bins; approximate geometric descriptor, not a circle probability.',
    'radial_consistency':'max(0,1-standard-deviation/mean boundary radius about the centroid), 32 unit bins. Missing when exact point/bounding-box analysis limits are exceeded; not by itself a circle test.',
    'linearity':'1-minor/major principal coordinate variance, 32 unit bins. Measures elongation, including connected staircase lines; not a calibrated probability.',
    'rectangularity':'Area divided by axis-aligned bounding-box area, 32 unit bins. Does not recognize arbitrarily rotated rectangles.',
    'hole_count':'Enclosed 8-connected background holes for a 4-connected foreground component. Exact bins 0..30, then >=31; expensive-analysis limits appear in missing coverage.',
    'symmetry':'Maximum tested digital reflection or half-turn overlap. Exact and approximate symmetry are distinct categories.',
    'neighbor_match':'All distinct horizontal/vertical neighbor pairs per tolerance. Exact iid marginal comparison; overlapping pairs/tolerances are not independent trials.',
    'line_length_h':'All maximal horizontal runs; lengths 1..64 exact then logarithmic. Each run counted once.',
    'line_length_v':'All maximal vertical runs; lengths 1..64 exact then logarithmic. Each run counted once.',
    'joint_area_range_symmetry':'Joint bins: area bin : colour range//16 : symmetry bin//4 (or unmeasured). Not a product of independent marginals.',
    'record_interval_confirmed_frames_plus_one':'Promoted-record improvement intervals measured in confirmed population frames; stored as delta+1 before area-style binning.',
}


def sessions(db):
    result=[]
    for r in db.execute('SELECT * FROM p3_runs ORDER BY updated DESC'):
        d=dict(r);d['settings']=json.loads(d['settings']);d['effective_fps']=d['confirmed']/d['runtime'] if d['runtime'] else 0
        s=db.execute('SELECT * FROM p4_sessions WHERE run=?',(d['id'],)).fetchone()
        if s:
            d['phase4_session']=dict(s);d['started']=s['started'];d['ended']=s['ended']
            d['invocations']=[dict(x) for x in db.execute('SELECT * FROM p4_invocations WHERE run=? ORDER BY started',(d['id'],))]
            d['thermal_paused']=sum(x['thermal'] for x in d['invocations'])
        result.append(d)
    for r in db.execute('SELECT * FROM runs ORDER BY updated DESC'):
        d=dict(r,phase='legacy Phase 2');d['id']='legacy:'+d['id'];d['confirmed']=d['images'];d['settings']=json.loads(d['settings']);d['effective_fps']=d['images']/d['runtime'] if d['runtime'] else 0;d['historical_timestamps']='Original start/end not recorded; updated timestamp preserved';result.append(d)
    return result


def records(db,limit=200,offset=0,family=None):
    rows=[]
    clause=' WHERE r.family=?' if family else '';params=([family] if family else [])+[limit,offset]
    sql="""WITH all_records AS (
        SELECT id,run,pop,family,rank,frame,created,metadata,confirmed FROM p3_records
        UNION ALL SELECT 'legacy:'||id,NULL,'legacy','legacy/'||family,json_array(size),frame,created,metadata,NULL FROM records)
        SELECT r.*,l.discovery FROM all_records r LEFT JOIN p4_links l ON l.record=r.id"""
    for r in db.execute(sql+clause+' ORDER BY r.created DESC LIMIT ? OFFSET ?',params):
        d=dict(r);d['serial']=serial(d['discovery']) if d['discovery'] else None;d['metadata']=json.loads(d['metadata']);rows.append(d)
    return rows


def atlas(db,pop,area=4):
    # Full theoretical catalogs are inexpensive through area eight; frequencies
    # remain observational and no null probabilities are invented.
    counts=dict(db.execute("SELECT bin,count FROM p3_hist WHERE pop=? AND metric='canonical_shape' AND bin LIKE ?",(pop,str(area)+':%')))
    denominator=db.execute("SELECT count FROM p3_hist WHERE pop=? AND metric='canonical_area' AND bin=?",(pop,str(area))).fetchone();denominator=denominator[0] if denominator else 0
    catalog={}
    if area<=8:
        for fixed in fixed_shapes(area):
            points=tuple((x,y) for y,x in fixed);transforms=variants(points);canonical=transforms[0];cid=identity(canonical)
            catalog[cid]=dict(points=canonical,orientations=len(transforms))
    for key in counts:catalog.setdefault(key.split(':',1)[1],dict(points=None,orientations=None))
    result=[]
    for cid,shape in catalog.items():
        specimens=db.execute('SELECT id,metadata FROM p4_discoveries WHERE canonical=? ORDER BY colour_range ASC LIMIT 1',(cid,)).fetchone()
        if shape['points'] is None and specimens:shape['points']=json.loads(specimens['metadata']).get('fixed_shape')
        n=counts.get(str(area)+':'+cid,0)
        result.append(dict(canonical=cid,area=area,count=n,frequency_given_area=n/denominator if denominator else None,
            specimen=serial(specimens['id']) if specimens else None,observed=n>0,**shape))
    return sorted(result,key=lambda r:(-r['count'],r['canonical']))


def storage(root):
    result=dict(metadata=0,automatic_art=0,protected_art=0,caches=0,other=0)
    db=connect(root)
    try:protected={r[0] for r in db.execute("SELECT path FROM p3_art WHERE protected=1 AND status='present'")}
    finally:db.close()
    for p in Path(root).rglob('*'):
        if not p.is_file():continue
        rel=str(p.relative_to(root))
        try:size=p.stat().st_size
        except FileNotFoundError:continue
        key='protected_art' if rel in protected or rel.startswith('phase4_originals') else 'automatic_art' if rel.startswith('phase3_art\\') or rel.startswith('phase3_art/') else 'metadata' if p.suffix in ('.sqlite','.json','.zip') or '-wal' in p.name else 'other'
        result[key]+=size
    result['total']=sum(result.values());return result


def export_statistics(result,path):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    if path.suffix.lower()=='.csv':
        with path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f);writer.writerow(['population','session','metric','bin','count','eligible','evaluated'])
            for b,n in result['bins']:writer.writerow([result['population'],result['session'],result['metric'],b,n,result['eligible'],result['evaluated']])
    else:path.write_text(json.dumps(result,indent=2),encoding='utf-8')
