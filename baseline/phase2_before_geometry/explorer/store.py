"""SQLite checkpoints, bounded aggregates, content-addressed protected archive."""
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid
import zlib
import secrets
import numpy as np
from PIL import Image,ImageDraw,ImageFilter


class Store:
    def __init__(self,root,readonly=False):
        self.root=Path(root)
        if readonly:
            self.lock=None
            uri=(self.root/'discoveries.sqlite').resolve().as_uri()+'?mode=ro'
            self.db=sqlite3.connect(uri,uri=True,timeout=10)
            self.db.execute('BEGIN')
            return
        self.root.mkdir(parents=True,exist_ok=True)
        self.lock=(self.root/'writer.lock').open('a+b');self.lock.seek(0)
        if os.name=='nt':
            import msvcrt
            if self.lock.read(1)==b'': self.lock.write(b'0');self.lock.flush()
            self.lock.seek(0);msvcrt.locking(self.lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.db=sqlite3.connect(str(self.root/'discoveries.sqlite'),timeout=10)
        self.db.execute('PRAGMA journal_mode=WAL');self.db.execute('PRAGMA synchronous=FULL')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, settings TEXT, seed TEXT, next_image INTEGER,
          inflight INTEGER DEFAULT 0, images INTEGER DEFAULT 0, skipped INTEGER DEFAULT 0,
          runtime REAL DEFAULT 0, state TEXT, updated REAL);
        CREATE TABLE IF NOT EXISTS totals(key TEXT PRIMARY KEY,value NUMERIC);
        CREATE TABLE IF NOT EXISTS histogram(key TEXT,bin INTEGER,count INTEGER,PRIMARY KEY(key,bin));
        CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY, family TEXT,size INTEGER,
          seed TEXT,frame INTEGER,created REAL,metadata TEXT,archive TEXT,protected INTEGER DEFAULT 1);
        CREATE TABLE IF NOT EXISTS leaders(family TEXT PRIMARY KEY,size INTEGER,record INTEGER);
        CREATE TABLE IF NOT EXISTS benchmarks(id INTEGER PRIMARY KEY,created REAL,metadata TEXT);
        ''')
        self.db.commit()
        self.record_breaks=0

    def start(self,settings,resume=False):
        row=self.db.execute("SELECT id,settings,seed,next_image,inflight FROM runs WHERE state IN ('running','interrupted','error') ORDER BY updated DESC LIMIT 1").fetchone()
        if resume:
            if row is None:
                row=self.db.execute('SELECT id,settings,seed,next_image,inflight FROM runs ORDER BY updated DESC LIMIT 1').fetchone()
            if row is None: raise ValueError('No interrupted run to resume')
            saved=json.loads(row[1])
            for key in ('algorithm',):
                if saved[key]!=settings[key]: raise ValueError('Resume settings differ: '+key)
            if saved.get('kernel_sha256') and saved['kernel_sha256']!=settings.get('kernel_sha256'):
                raise ValueError('Kernel source changed; use --new-run to keep checkpoints scientifically separate')
            self.run,self.seed,self.next=row[0],int(row[2]),row[3]
            with self.db:
                self.db.execute("UPDATE runs SET skipped=skipped+inflight,inflight=0,state='running',updated=? WHERE id=?",(time.time(),self.run))
            return saved
        if settings.get('seed_source')=='os':
            while self.db.execute('SELECT 1 FROM runs WHERE seed=?',(str(settings['seed']),)).fetchone():
                settings['seed']=secrets.randbits(64)
        self.run=uuid.uuid4().hex;self.seed=settings['seed'];self.next=0
        with self.db:
            self.db.execute('INSERT INTO runs(id,settings,seed,next_image,state,updated) VALUES(?,?,?,?,?,?)',
                            (self.run,json.dumps(settings),str(self.seed),0,'running',time.time()))
        return settings

    def reserve(self,count):
        first=self.next
        # Persist the high-water mark BEFORE generation; crash recovery skips in-flight work.
        with self.db:
            self.db.execute('UPDATE runs SET next_image=?,inflight=?,updated=? WHERE id=?',
                            (first+count,count,time.time(),self.run))
        self.next+=count
        return first

    def checkpoint(self,count,pixels,edges,seconds,histograms):
        with self.db:
            self.db.execute('UPDATE runs SET images=images+?,runtime=runtime+?,inflight=0,updated=? WHERE id=?',
                            (count,seconds,time.time(),self.run))
            structures=sum(sum(int(v) for v in values) for key,values in histograms.items() if ':components:' in key)
            for key,value in dict(images=count,pixels=pixels,edge_tests=edges,components=structures,runtime=seconds).items():
                self.db.execute('INSERT INTO totals VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=value+excluded.value',(key,value))
            for key,counts in histograms.items():
                for b,value in enumerate(counts):
                    if value:
                        self.db.execute('INSERT INTO histogram VALUES(?,?,?) ON CONFLICT(key,bin) DO UPDATE SET count=count+excluded.count',(key,b,int(value)))

    def is_record(self,family,size):
        row=self.db.execute('SELECT size FROM leaders WHERE family=?',(family,)).fetchone()
        return row is None or size>row[0]

    def archive(self,record,crop,mask,meta,full=None):
        def png(array):
            stream=io.BytesIO();Image.fromarray(array).save(stream,format='PNG');return stream.getvalue()
        image_bytes=png(crop)
        full_bytes=png(full) if full is not None else None
        full_hash=hashlib.sha256(full_bytes).hexdigest() if full_bytes is not None else None
        digest=hashlib.sha256(image_bytes+mask.tobytes()+(full_hash.encode() if full_hash else b'')).hexdigest()
        folder=self.root/'archive'/digest[:2]/digest
        folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'context.png').exists():self.atomic(folder/'context.png',image_bytes)
        if not (folder/'shape.bin.z').exists():self.atomic(folder/'shape.bin.z',zlib.compress(mask.tobytes()))
        if full_bytes is not None and not (folder/'original.png').exists():
            original=self.root/'originals'/full_hash[:2]/(full_hash+'.png')
            original.parent.mkdir(parents=True,exist_ok=True)
            if not original.exists():self.atomic(original,full_bytes)
            try:os.link(str(original),str(folder/'original.png'))
            except OSError:self.atomic(folder/'original.png',full_bytes)
        meta.update(record)
        meta['archive_format']='original RGB context PNG plus packed membership mask; no overlays'
        meta['full_original']=full is not None
        meta['full_sha256']=full_hash
        if not (folder/'metadata.json').exists():self.atomic(folder/'metadata.json',json.dumps(meta,indent=2).encode())
        return str(folder.relative_to(self.root))

    @staticmethod
    def atomic(path,data):
        temporary=path.with_suffix(path.suffix+'.tmp')
        with temporary.open('wb') as file:
            file.write(data);file.flush();os.fsync(file.fileno())
        os.replace(str(temporary),str(path))

    def record(self,family,record,path,promote=True,protected=True):
        with self.db:
            cursor=self.db.execute('INSERT INTO records(family,size,seed,frame,created,metadata,archive,protected) VALUES(?,?,?,?,?,?,?,?)',
                 (family,record.get('rank',record['size']),str(self.seed),record['frame'],time.time(),json.dumps(record),path,int(protected)))
            if promote:
                self.db.execute('INSERT INTO leaders VALUES(?,?,?) ON CONFLICT(family) DO UPDATE SET size=excluded.size,record=excluded.record',
                                (family,record.get('rank',record['size']),cursor.lastrowid))
        self.record_breaks+=int(promote)

    def add_runtime(self,seconds):
        with self.db:
            self.db.execute('UPDATE runs SET runtime=runtime+? WHERE id=?',(seconds,self.run))
            self.db.execute("INSERT INTO totals VALUES('runtime',?) ON CONFLICT(key) DO UPDATE SET value=value+excluded.value",(seconds,))

    def totals(self):
        return dict(self.db.execute('SELECT key,value FROM totals'))

    def empirical(self):
        from .rarity import edge_probability
        result={}
        keys=[row[0] for row in self.db.execute("SELECT DISTINCT key FROM histogram WHERE key LIKE '%:observations:t%'")]
        for key in keys:
            tolerance=int(key.rsplit('t',1)[1]);counts=dict(self.db.execute('SELECT bin,count FROM histogram WHERE key=?',(key,)))
            edges=counts.get(1,0);matches=counts.get(2,0)
            component_key=key.replace(':observations:',':components:')
            component_counts=dict(self.db.execute('SELECT bin,count FROM histogram WHERE key=?',(component_key,)))
            result[key]=dict(frames=counts.get(0,0),neighbor_pairs_tested=edges,matching_pairs=matches,
                empirical_pair_probability=matches/edges if edges else None,
                exact_pair_probability=edge_probability(tolerance),
                exact_component_size_counts_1_to_64={str(b+1):value for b,value in component_counts.items() if b<64},
                large_component_log2_bins={str(b):value for b,value in component_counts.items() if b>=64})
        return result

    def benchmark(self,data):
        with self.db:
            self.db.execute('INSERT INTO benchmarks(created,metadata) VALUES(?,?)',(time.time(),json.dumps(data)))
            self.db.execute('DELETE FROM benchmarks WHERE id NOT IN (SELECT id FROM benchmarks ORDER BY id DESC LIMIT 100)')

    def storage(self):
        return sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())

    def preview(self):
        rows=self.db.execute('SELECT r.family,r.metadata,r.archive FROM leaders l JOIN records r ON r.id=l.record ORDER BY r.created DESC LIMIT 10').fetchall()
        if not rows: return
        sheet=Image.new('RGB',(1280,660),'#171c24');draw=ImageDraw.Draw(sheet)
        draw.text((12,8),'Persistent global records | latest ten category leaders | preview only: archive pixels unchanged',fill='white')
        for i,(name,metadata,archive) in enumerate(rows):
            record=json.loads(metadata);path=self.root/archive/'context.png'
            if not path.exists(): continue
            x,y=(i%5)*256,40+(i//5)*310
            with Image.open(path) as im:
                region=im.convert('RGB');region.thumbnail((224,224),Image.Resampling.NEAREST)
                if max(region.size)<224:
                    scale=max(1,min(224//region.width,224//region.height))
                    region=region.resize((region.width*scale,region.height*scale),Image.Resampling.NEAREST)
                mask_path=self.root/archive/'shape.bin.z'
                if mask_path.exists() and record.get('mask_shape'):
                    mh,mw=record['mask_shape']
                    bits=np.unpackbits(np.frombuffer(zlib.decompress(mask_path.read_bytes()),np.uint8))[:mh*mw].reshape(mh,mw)
                    mask_image=Image.fromarray((bits*255).astype(np.uint8)).resize(region.size,Image.Resampling.NEAREST)
                    region=Image.composite(Image.new('RGB',region.size,'#00ff88'),region,mask_image.filter(ImageFilter.FIND_EDGES))
                sheet.paste(region,(x+12,y))
            detail='score {:.5f}'.format(record['score']) if record['category']=='spatial' else 'size '+str(record['size'])
            draw.text((x+12,y+230),record['category']+' | '+detail,fill='white')
            draw.text((x+12,y+246),'tolerance '+str(record.get('tolerance','--'))+' | frame '+str(record['frame']),fill='#b4c5d5')
            estimate=record['rarity'].get('log10_per_image_familywise_probability_upper')
            draw.text((x+12,y+262),'log10 probability upper: '+('{:.2f}'.format(estimate) if estimate is not None else 'uncalibrated'),fill='#00ff88')
        stream=io.BytesIO();sheet.save(stream,format='PNG');self.atomic(self.root/'leaders.png',stream.getvalue())

    def cleanup(self,budget=None):
        # Only incomplete temporary files are disposable. All record-breaker archives are protected.
        for path in self.root.rglob('*.tmp'): path.unlink()
        disposable=self.db.execute('SELECT id,archive FROM records WHERE protected=0 ORDER BY created DESC').fetchall()
        excess={row[0] for row in disposable[500:]}
        if budget is not None and self.storage()>budget:
            excess.update(row[0] for row in disposable)
        for record_id,archive in disposable:
            if record_id not in excess: continue
            with self.db: self.db.execute('DELETE FROM records WHERE id=? AND protected=0',(record_id,))
            if not self.db.execute('SELECT 1 FROM records WHERE archive=?',(archive,)).fetchone():
                folder=(self.root/archive).resolve();base=(self.root/'archive').resolve()
                if base not in folder.parents or folder.is_symlink(): raise ValueError('Unsafe archive cleanup path')
                for name in ('context.png','shape.bin.z','metadata.json','original.png'):
                    file=folder/name
                    if file.exists(): file.unlink()
                if folder.exists(): folder.rmdir()
        with self.db:
            self.db.execute("DELETE FROM runs WHERE state='complete' AND id NOT IN (SELECT id FROM runs ORDER BY updated DESC LIMIT 1000)")
        self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')

    def finish(self,state):
        with self.db:
            self.db.execute('UPDATE runs SET state=?,updated=? WHERE id=?',(state,time.time(),self.run))

    def close(self):
        self.db.close()
        if self.lock:self.lock.close()
