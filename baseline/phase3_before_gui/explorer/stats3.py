"""Bounded population statistics. Ordinary components never become database rows."""
from collections import Counter,defaultdict
import hashlib
import json
import math
import sqlite3
import time
import uuid
from .store import Store as LegacyStore

VERSION='eligible-population-stats-v1'
DESCRIPTORS=('area','perimeter','boundary_pixels','bbox_width','bbox_height','linearity','circularity','rectangularity',
    'bbox_fill','aspect_balance','symmetry','reflection_symmetry','rotation_180','rotation_90','radial_consistency',
    'angular_coverage','disk_template_iou','ring_template_iou','regularity','colour_range','colour_variance',
    'colour_range_0','colour_range_1','colour_range_2','exact_uniform','internal_gradient','elongation','hole_count',
    'geometric_significance','canonical_shape','fixed_shape','canonical_area','bbox_joint','joint_area_range_symmetry','category')


def key_of(model):return hashlib.sha256(json.dumps(model,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def size_bin(value):
    value=max(1,int(value));return value-1 if value<=64 else 64+value.bit_length()-1-6


def unit_bin(value):return min(31,max(0,int(float(value)*32)))


class Batch:
    def __init__(self,store):
        self.store=store;self.hist=Counter();self.coverage=Counter();self.models={};self.frames=0
        self.records=[];self.art=[];self.overflow_passes=0

    def add(self,pop,metric,bin_value,count=1,evaluated=True,eligible=None):
        eligible=count if eligible is None else eligible
        self.coverage[(pop,metric,'eligible')]+=int(eligible)
        if evaluated:
            self.coverage[(pop,metric,'evaluated')]+=int(count)
            value=self.store.bounded_bin(pop,metric,str(bin_value))
            self.hist[(pop,metric,value)]+=int(count)

    def population(self,model,summary):
        pop=key_of(model);self.models[pop]=model
        for metric in DESCRIPTORS:
            self.coverage[(pop,metric,'eligible')]+=0;self.coverage[(pop,metric,'evaluated')]+=0
        for b,count in enumerate(summary['component_hist']):
            if count:self.add(pop,'all_component_area',b,count)
        edges=2*model['width']*model['height']-model['width']-model['height']
        self.add(pop,'neighbor_match',1,summary['matching_edges'])
        self.add(pop,'neighbor_match',0,edges-summary['matching_edges'])
        for orientation in ('h','v'):
            for b,count in enumerate(summary['line_'+orientation+'_hist']):
                if count:self.add(pop,'line_length_'+orientation,b,count)
        self.add(pop,'observed_frames',0)
        self.add(pop,'buffer_overflow',int(summary['overflow']))
        self.overflow_passes+=int(summary['overflow'])
        return pop

    def component(self,pop,c,model):
        for metric,value in [('area',c['area']),('perimeter',c['perimeter']),('boundary_pixels',c['boundary_pixels']),
                             ('bbox_width',c['box'][2]),('bbox_height',c['box'][3])]:self.add(pop,metric,size_bin(value))
        for metric in ('linearity','circularity','rectangularity','bbox_fill','aspect_balance','symmetry','reflection_symmetry',
                       'rotation_180','rotation_90','radial_consistency','angular_coverage','disk_template_iou','ring_template_iou','regularity'):
            value=c.get(metric);self.add(pop,metric,unit_bin(value) if value is not None else -1,evaluated=value is not None)
        self.add(pop,'colour_range',c['max_rgb_range'])
        for channel in range(3):self.add(pop,'colour_range_'+str(channel),c['rgb_ranges'][channel])
        self.add(pop,'colour_variance',unit_bin(math.log1p(c['mean_colour_variance'])/math.log1p(255*255/4)))
        self.add(pop,'exact_uniform',int(c['exact_uniform']))
        self.add(pop,'internal_gradient',min(31,c['max_internal_neighbor_difference']//8))
        self.add(pop,'elongation',min(63,int(math.log2(max(1,c['elongation']))*4)))
        self.add(pop,'hole_count',min(31,c['hole_count']) if c['hole_count'] is not None else -1,evaluated=c['hole_count'] is not None)
        self.add(pop,'geometric_significance',unit_bin(c['geometric_significance']/math.log1p(model['width']*model['height'])))
        for metric,field in [('canonical_shape','canonical_id'),('fixed_shape','fixed_id')]:
            self.add(pop,metric,'{}:{}'.format(c['area'],c[field]) if c.get(field) else '',evaluated=bool(c.get(field)))
        self.add(pop,'canonical_area',c['area'],evaluated=bool(c.get('canonical_id')))
        self.add(pop,'bbox_joint','{}:{}'.format(size_bin(c['box'][2]),size_bin(c['box'][3])))
        symmetry=c.get('symmetry')
        self.add(pop,'joint_area_range_symmetry','{}:{}:{}'.format(size_bin(c['area']),c['max_rgb_range']//16,
                 unit_bin(symmetry)//4 if symmetry is not None else 'unmeasured'))
        for category in c['categories']:self.hist[(pop,'category',category)]+=1
        # A category observation is multi-label. Its denominator is eligible components, not summed labels.
        self.coverage[(pop,'category','eligible')]+=1
        self.coverage[(pop,'category','evaluated')]+=1

    def merge(self,other):
        self.hist.update(other.hist);self.coverage.update(other.coverage);self.models.update(other.models)
        self.records.extend(other.records);self.art.extend(other.art);self.frames+=other.frames;self.overflow_passes+=other.overflow_passes


class Store(LegacyStore):
    def __init__(self,root,readonly=False,identity_cap=4096):
        super().__init__(root,readonly);self.identity_cap=identity_cap;self.known={}
        if readonly:return
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS p3_runs(id TEXT PRIMARY KEY,settings TEXT,seed TEXT,next_frame INTEGER,inflight INTEGER,
          confirmed INTEGER DEFAULT 0,skipped INTEGER DEFAULT 0,runtime REAL DEFAULT 0,state TEXT,updated REAL);
        CREATE TABLE IF NOT EXISTS p3_populations(id TEXT PRIMARY KEY,model TEXT);
        CREATE TABLE IF NOT EXISTS p3_hist(pop TEXT,metric TEXT,bin TEXT,count INTEGER,PRIMARY KEY(pop,metric,bin));
        CREATE TABLE IF NOT EXISTS p3_coverage(pop TEXT,metric TEXT,eligible INTEGER,evaluated INTEGER,PRIMARY KEY(pop,metric));
        CREATE TABLE IF NOT EXISTS p3_records(id TEXT PRIMARY KEY,run TEXT,pop TEXT,family TEXT,rank TEXT,frame INTEGER,
          created REAL,metadata TEXT,confirmed INTEGER DEFAULT 1);
        CREATE TABLE IF NOT EXISTS p3_leaders(family TEXT PRIMARY KEY,rank TEXT,record_id TEXT);
        CREATE TABLE IF NOT EXISTS p3_art(hash TEXT PRIMARY KEY,path TEXT,score REAL,protected INTEGER,metadata TEXT,
          created REAL,bytes INTEGER,status TEXT DEFAULT 'present');
        CREATE TABLE IF NOT EXISTS p3_intents(hash TEXT PRIMARY KEY,metadata TEXT);
        CREATE TABLE IF NOT EXISTS p3_benchmarks(id INTEGER PRIMARY KEY,created REAL,metadata TEXT);
        CREATE TABLE IF NOT EXISTS p3_calibrations(id TEXT PRIMARY KEY,created REAL,metadata TEXT);
        ''');self.db.commit()
        self.leaders={name:(tuple(json.loads(rank)),rid) for name,rank,rid in self.db.execute('SELECT family,rank,record_id FROM p3_leaders')}
        self.ordinal_cache={pop:count for pop,count in self.db.execute("SELECT pop,evaluated FROM p3_coverage WHERE metric='observed_frames'")}
        self.leader_ordinals={family:json.loads(metadata).get('population_frame_ordinal') for family,metadata in self.db.execute('SELECT l.family,r.metadata FROM p3_leaders l JOIN p3_records r ON l.record_id=r.id')}

    def bounded_bin(self,pop,metric,value):
        if metric not in ('canonical_shape','fixed_shape','bbox_joint','joint_area_range_symmetry'):return value
        if metric in ('canonical_shape','fixed_shape') and int(value.split(':')[0])<=8:return value
        key=(pop,metric)
        if key not in self.known:
            self.known[key]={row[0] for row in self.db.execute('SELECT bin FROM p3_hist WHERE pop=? AND metric=?',(pop,metric))
                             if metric not in ('canonical_shape','fixed_shape') or row[0]=='__other__' or int(row[0].split(':')[0])>8}
        known=self.known[key]
        if value in known:return value
        if len(known)>=self.identity_cap:return '__other__'
        known.add(value);return value

    def start3(self,settings,resume=False,new=False):
        pending=self.db.execute("SELECT id,settings,seed,next_frame,inflight FROM p3_runs WHERE state IN ('running','interrupted','error') ORDER BY updated DESC LIMIT 1").fetchone()
        if resume and pending is None:pending=self.db.execute('SELECT id,settings,seed,next_frame,inflight FROM p3_runs ORDER BY updated DESC LIMIT 1').fetchone()
        if pending and not new:
            saved=json.loads(pending[1])
            if saved['fingerprint']['source_sha256']!=settings['fingerprint']['source_sha256']:raise ValueError('Implementation changed; use --new-run. Historical image exports remain supported.')
            self.run,self.settings,self.seed,self.next=pending[0],saved,int(pending[2]),pending[3]
            with self.db:self.db.execute("UPDATE p3_runs SET skipped=skipped+inflight,inflight=0,state='running',updated=? WHERE id=?",(time.time(),self.run))
        else:
            if resume:raise ValueError('No Phase 3 run available')
            self.run=uuid.uuid4().hex;self.settings=settings;self.seed=int(settings['seed']);self.next=0
            with self.db:self.db.execute('INSERT INTO p3_runs(id,settings,seed,next_frame,inflight,state,updated) VALUES(?,?,?,?,?,?,?)',
                (self.run,json.dumps(settings),str(self.seed),0,0,'running',time.time()))
        return self.settings

    def reserve3(self,count):
        first=self.next
        with self.db:self.db.execute('UPDATE p3_runs SET next_frame=?,inflight=?,updated=? WHERE id=?',(first+count,count,time.time(),self.run))
        self.next+=count;return first

    def promote(self,family,rank):
        previous=self.leaders.get(family)
        return previous is None or tuple(rank)>previous[0]

    def stage_record(self,batch,pop,family,rank,metadata):
        if not self.promote(family,rank):return None
        record_id='p3:'+uuid.uuid4().hex;metadata=dict(metadata,id=record_id,objective=family,rank=list(rank))
        prior=self.leader_ordinals.get(family)
        if prior is not None and metadata.get('population_frame_ordinal') is not None:
            batch.add(pop,'record_interval_confirmed_frames_plus_one',size_bin(max(0,metadata['population_frame_ordinal']-prior)+1))
        self.leaders[family]=(tuple(rank),record_id)
        self.leader_ordinals[family]=metadata.get('population_frame_ordinal')
        batch.records.append((record_id,self.run,pop,family,json.dumps(rank),metadata['frame'],time.time(),json.dumps(metadata),1))
        return record_id

    def commit3(self,batch,seconds,unused=0):
        with self.db:
            for pop,model in batch.models.items():self.db.execute('INSERT OR IGNORE INTO p3_populations VALUES(?,?)',(pop,json.dumps(model,sort_keys=True)))
            for (pop,metric,bin_value),count in batch.hist.items():
                self.db.execute('INSERT INTO p3_hist VALUES(?,?,?,?) ON CONFLICT(pop,metric,bin) DO UPDATE SET count=count+excluded.count',(pop,metric,bin_value,int(count)))
            for pop,metric in {(p,m) for p,m,k in batch.coverage}:
                self.db.execute('INSERT INTO p3_coverage VALUES(?,?,?,?) ON CONFLICT(pop,metric) DO UPDATE SET eligible=eligible+excluded.eligible,evaluated=evaluated+excluded.evaluated',
                    (pop,metric,batch.coverage[(pop,metric,'eligible')],batch.coverage[(pop,metric,'evaluated')]))
            for row in batch.records:
                self.db.execute('INSERT INTO p3_records VALUES(?,?,?,?,?,?,?,?,?)',row)
                self.db.execute('INSERT INTO p3_leaders VALUES(?,?,?) ON CONFLICT(family) DO UPDATE SET rank=excluded.rank,record_id=excluded.record_id',(row[3],row[4],row[0]))
            for art in batch.art:
                self.db.execute('INSERT INTO p3_art(hash,path,score,protected,metadata,created,bytes,status) VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(hash) DO UPDATE SET protected=max(protected,excluded.protected),score=max(score,excluded.score),status=excluded.status',
                    (art['hash'],art['path'],art['score'],int(art['protected']),json.dumps(art),art['created'],art['bytes'],'present'))
                self.db.execute('DELETE FROM p3_intents WHERE hash=?',(art['hash'],))
            self.db.execute('UPDATE p3_runs SET confirmed=confirmed+?,skipped=skipped+?,inflight=0,runtime=runtime+?,updated=? WHERE id=?',
                (batch.frames,unused,seconds,time.time(),self.run))
        for (pop,metric,kind),count in batch.coverage.items():
            if metric=='observed_frames' and kind=='evaluated':self.ordinal_cache[pop]=self.ordinal_cache.get(pop,0)+count

    def benchmark3(self,data):
        with self.db:
            self.db.execute('INSERT INTO p3_benchmarks(created,metadata) VALUES(?,?)',(time.time(),json.dumps(data)))
            self.db.execute('DELETE FROM p3_benchmarks WHERE id NOT IN (SELECT id FROM p3_benchmarks ORDER BY id DESC LIMIT 100)')

    def finish3(self,state):
        with self.db:self.db.execute('UPDATE p3_runs SET state=?,updated=? WHERE id=?',(state,time.time(),self.run))
        self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')

    def freeze(self,label):
        pops={}
        for pop,model in self.db.execute('SELECT id,model FROM p3_populations'):
            m=json.loads(model)
            if m['population']!='calibration' or m['label']!=label:continue
            if m['fingerprint']!=self.settings['fingerprint']['source_sha256']:continue
            if any(m.get(k)!=self.settings.get(k) for k in ('width','height','min_area','max_points','canonical_limit','bbox_limit','identity_cap')):continue
            pops[str(m['tolerance'])]=dict(model=m,hist=list(self.db.execute('SELECT metric,bin,count FROM p3_hist WHERE pop=?',(pop,))),
                coverage=list(self.db.execute('SELECT metric,eligible,evaluated FROM p3_coverage WHERE pop=?',(pop,))))
        if not pops:raise ValueError('No calibration populations')
        identifier='cal:'+uuid.uuid4().hex
        seeds=[seed for seed,settings in self.db.execute('SELECT seed,settings FROM p3_runs')
               if json.loads(settings).get('population')=='calibration' and json.loads(settings).get('label')==label]
        data=dict(id=identifier,populations=pops,seeds=seeds,method='frozen component frequencies; overlapping components/frames not independent p-values')
        with self.db:self.db.execute('INSERT INTO p3_calibrations VALUES(?,?,?)',(identifier,time.time(),json.dumps(data)))
        return identifier


def report(store):
    populations=[]
    for pop,model in store.db.execute('SELECT id,model FROM p3_populations'):
        distributions={}
        for metric,eligible,evaluated in store.db.execute('SELECT metric,eligible,evaluated FROM p3_coverage WHERE pop=?',(pop,)):
            bins=list(store.db.execute('SELECT bin,count FROM p3_hist WHERE pop=? AND metric=? ORDER BY count DESC',(pop,metric)))
            entry=dict(eligible=eligible,evaluated=evaluated,not_evaluated=eligible-evaluated,
                       bins=bins,coverage_complete=eligible==evaluated,policy='See population limits; no random sampling; __other__ aggregates bounded identity overflow')
            entry['observation_population']=('all maximal components' if metric=='all_component_area' else
                'all distinct horizontal/vertical neighbor pairs' if metric=='neighbor_match' else
                'all maximal '+metric[-1]+' line runs' if metric.startswith('line_length_') else
                'promoted-record intervals, confirmed-frame delta plus one' if metric.startswith('record_interval') else
                'completed frame/tolerance observations' if metric in ('observed_frames','buffer_overflow') else
                'eligible maximal components; category bins are multi-label' if metric=='category' else 'eligible maximal components')
            if metric in ('canonical_shape','fixed_shape'):
                area_counts=dict(store.db.execute("SELECT bin,count FROM p3_hist WHERE pop=? AND metric='canonical_area'",(pop,)))
                entry['frequencies']=[dict(identity=b,count=n,frequency=n/evaluated if evaluated else None,
                    frequency_given_area=n/area_counts[b.split(':')[0]] if b!='__other__' and area_counts.get(b.split(':')[0]) else None) for b,n in bins]
                entry['rarest_tracked']=[dict(identity=b,count=n) for b,n in sorted(bins,key=lambda x:x[1]) if b!='__other__'][:20]
            if metric in ('linearity','circularity','rectangularity','symmetry','radial_consistency','colour_range') and evaluated:
                ordered=sorted((int(b),n) for b,n in bins if b!='__other__');cdf=0;quantiles={}
                for b,n in ordered:
                    cdf+=n
                    for q in (.5,.9,.95,.99):
                        if str(q) not in quantiles and cdf>=q*evaluated:quantiles[str(q)]=b
                entry['percentile_bin_lower_indices']=quantiles
            distributions[metric]=entry
        populations.append(dict(id=pop,model=json.loads(model),distributions=distributions))
    return dict(statistics_version=VERSION,populations=populations,
        runs=[dict(zip(('id','seed','next_frame','confirmed','skipped','runtime','state'),row)) for row in store.db.execute('SELECT id,seed,next_frame,confirmed,skipped,runtime,state FROM p3_runs')],
        leaders=[dict(family=f,rank=json.loads(r),discovery=i) for f,r,i in store.db.execute('SELECT family,rank,record_id FROM p3_leaders')],
        records=[dict(id=i,created=t,metadata=json.loads(m)) for i,t,m in store.db.execute('SELECT id,created,metadata FROM p3_records ORDER BY created DESC LIMIT 100')],
        art=[dict(id='art:'+h,hash=h,path=p,score=s,protected=bool(k),status=t) for h,p,s,k,t in store.db.execute('SELECT hash,path,score,protected,status FROM p3_art')])
