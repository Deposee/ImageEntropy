"""Metadata-first discoveries, curated clean originals, and on-demand derived views."""
import io
import json
from pathlib import Path
import time
from PIL import Image,ImageDraw
import numpy as np
from .provenance3 import raw_hash,reconstruct,component_mask


def png_bytes(image):
    out=io.BytesIO();Image.fromarray(image).save(out,format='PNG',compress_level=1);return out.getvalue()


class Archive:
    def __init__(self,store,budget_bytes=512*1024**2,max_images=256):
        self.store=store;self.root=store.root;self.budget=int(budget_bytes);self.maximum=max_images

    def want(self,score,protected=False):
        if protected:return True
        rows=self.store.db.execute("SELECT score FROM p3_art WHERE status='present' AND protected=0").fetchall()
        return len(rows)<self.maximum or score>min(r[0] for r in rows)

    def prepare(self,image,metadata,score,protected,records):
        if metadata.get('population') not in ('search','evaluation') or metadata.get('data_origin')!='generated':
            raise ValueError('Synthetic/calibration observations cannot enter the artistic archive')
        digest=raw_hash(image)
        present=self.store.db.execute('SELECT status,protected FROM p3_art WHERE hash=?',(digest,)).fetchone()
        path=Path('phase3_art')/digest[:2]/(digest+'.png')
        payload=dict(hash=digest,path=str(path),score=float(score),protected=bool(protected),created=time.time(),
                     source=metadata,linked_discoveries=[r[0] for r in records],records=records)
        if present and present[0]=='present':
            payload['protected']=payload['protected'] or bool(present[1]);payload['bytes']=(self.root/path).stat().st_size
            return payload
        self.store.atomic(self.root/'phase3_art_metadata'/(digest+'.json'),json.dumps(payload,indent=2).encode()) if (self.root/'phase3_art_metadata').exists() else self._sidecar(digest,payload)
        with self.store.db:self.store.db.execute('INSERT INTO p3_intents VALUES(?,?) ON CONFLICT(hash) DO UPDATE SET metadata=excluded.metadata',(digest,json.dumps(payload)))
        target=self.root/path;target.parent.mkdir(parents=True,exist_ok=True)
        encoded=png_bytes(image);self.store.atomic(target,encoded);payload['bytes']=len(encoded)
        return payload

    def _sidecar(self,digest,payload):
        folder=self.root/'phase3_art_metadata';folder.mkdir(exist_ok=True)
        self.store.atomic(folder/(digest+'.json'),json.dumps(payload,indent=2).encode())

    def reconcile(self,guard=None):
        recovered=0
        # Sidecars also recover the narrow crash window before the SQLite intent commit.
        candidates={h:json.loads(m) for h,m in self.store.db.execute('SELECT hash,metadata FROM p3_intents')}
        sidecars=self.root/'phase3_art_metadata'
        if sidecars.exists():
            for file in sidecars.glob('*.json'):
                if not self.store.db.execute('SELECT 1 FROM p3_art WHERE hash=?',(file.stem,)).fetchone():candidates.setdefault(file.stem,json.loads(file.read_text()))
        for digest,payload in candidates.items():
            target=self.root/payload['path']
            if not target.exists() and payload['protected']:
                if guard:guard()
                image,actual=reconstruct(payload['source'])
                if actual!=digest:raise ValueError('Recovery provenance mismatch')
                target.parent.mkdir(parents=True,exist_ok=True);self.store.atomic(target,png_bytes(image))
            if target.exists():
                with Image.open(target) as im:actual=raw_hash(np.asarray(im.convert('RGB')))
                if actual!=digest:raise ValueError('Corrupt archived original: '+str(target))
                payload.update(bytes=target.stat().st_size,recovery='unconfirmed artifact; excluded from observation histograms')
                with self.store.db:
                    self.store.db.execute('INSERT OR IGNORE INTO p3_art(hash,path,score,protected,metadata,created,bytes,status) VALUES(?,?,?,?,?,?,?,?)',
                        (digest,payload['path'],payload['score'],int(payload['protected']),json.dumps(payload),payload['created'],payload['bytes'],'present'))
                    for row in payload.get('records',[]):
                        row=list(row);row[-1]=0
                        self.store.db.execute('INSERT OR IGNORE INTO p3_records VALUES(?,?,?,?,?,?,?,?,?)',row)
                    self.store.db.execute('DELETE FROM p3_intents WHERE hash=?',(digest,))
                recovered+=1
            elif not payload['protected']:
                with self.store.db:self.store.db.execute('DELETE FROM p3_intents WHERE hash=?',(digest,))
        # A committed row also needs checking: a crash or external file loss can
        # happen after its intent was cleared. Never treat a missing protected
        # original as a successful reconciliation.
        for digest,path,protected,metadata in list(self.store.db.execute("SELECT hash,path,protected,metadata FROM p3_art WHERE status='present'")):
            if digest in candidates:continue
            if guard:guard()
            target=self.root/path
            if not target.exists():
                if not protected:
                    with self.store.db:self.store.db.execute("UPDATE p3_art SET status='evicted' WHERE hash=?",(digest,))
                    continue
                image,actual=reconstruct(json.loads(metadata)['source'])
                if actual!=digest:raise ValueError('Committed recovery provenance mismatch')
                target.parent.mkdir(parents=True,exist_ok=True);self.store.atomic(target,png_bytes(image));recovered+=1
                with self.store.db:self.store.db.execute('UPDATE p3_art SET bytes=? WHERE hash=?',(target.stat().st_size,digest))
            with Image.open(target) as im:actual=raw_hash(np.asarray(im.convert('RGB')))
            if actual!=digest:raise ValueError('Corrupt committed original: '+str(target))
        # Unknown files are reported and preserved, never assumed disposable.
        known={row[0] for row in self.store.db.execute('SELECT hash FROM p3_art')}
        unknown=[str(p.relative_to(self.root)) for p in (self.root/'phase3_art').rglob('*.png') if p.stem not in known] if (self.root/'phase3_art').exists() else []
        return dict(recovered=recovered,unknown_originals_preserved=unknown)

    def cleanup(self):
        # Legacy archive/records are never touched by Phase 3 migration or retention.
        rows=list(self.store.db.execute("SELECT hash,path,bytes,protected,score FROM p3_art WHERE status='present' ORDER BY score ASC,created ASC"))
        total=sum(r[2] for r in rows);ordinary=sum(not r[3] for r in rows)
        for digest,path,size,protected,score in rows:
            if total<=self.budget and ordinary<=self.maximum:break
            if protected:continue
            target=(self.root/path).resolve();base=(self.root/'phase3_art').resolve()
            if base not in target.parents:raise ValueError('Unsafe artwork cleanup path')
            if target.exists():target.unlink()
            with self.store.db:self.store.db.execute("UPDATE p3_art SET status='evicted' WHERE hash=?",(digest,))
            total-=size;ordinary-=1
        return dict(present_bytes=total,protected_budget_exceeded=total>self.budget,
                    ordinary_images=ordinary,protected_images=sum(bool(r[3]) for r in rows))


def load_discovery(store,identifier):
    if identifier.startswith('art:'):
        row=store.db.execute('SELECT metadata FROM p3_art WHERE hash=?',(identifier.split(':',1)[1],)).fetchone()
        if not row:raise KeyError(identifier)
        return json.loads(row[0])['source']
    if identifier.startswith('legacy:'):
        row=store.db.execute('SELECT metadata,seed,frame FROM records WHERE id=?',(int(identifier.split(':')[1]),)).fetchone()
        if not row:raise KeyError(identifier)
        record=json.loads(row[0]);record.setdefault('seed',row[1]);record.setdefault('frame',row[2])
        if 'image_dimensions' not in record:
            candidates=[json.loads(r[0]) for r in store.db.execute('SELECT settings FROM runs WHERE seed=?',(str(record['seed']),))]
            if not candidates:raise ValueError('Historical dimensions unavailable; original archive remains intact')
            record['image_dimensions']=[candidates[0]['width'],candidates[0]['height']]
        if record.get('category','').startswith('line'):
            record['legacy_line']=True
        return record
    row=store.db.execute('SELECT metadata FROM p3_records WHERE id=?',(identifier,)).fetchone()
    if not row:raise KeyError(identifier)
    return json.loads(row[0])


def export(store,identifier,kind,target=None,scale=16,context=4):
    record=load_discovery(store,identifier);image,digest=reconstruct(record)
    result=dict(discovery=identifier,image_sha256=digest,verification='full raw RGB hash verified' if record.get('image_sha256') else 'historical full hash unavailable; deterministic regeneration only')
    if kind=='verify':return result
    if target is None:raise ValueError('Output path required')
    if kind=='original':view=image
    else:
        x,y,w,h=record['box'];left,top=max(0,x-context),max(0,y-context)
        right,bottom=min(image.shape[1],x+w+context),min(image.shape[0],y+h+context)
        view=image[top:bottom,left:right].copy()
        if kind=='scientific':
            if record.get('legacy_line'):
                mask=np.zeros(image.shape[:2],bool)
                if record['category']=='line:h':mask[y,x:x+w]=True
                else:mask[y:y+h,x]=True
            elif record.get('category')=='spatial':
                mask=np.zeros(image.shape[:2],bool);mask[y:y+h,x:x+w]=True
            else:mask=component_mask(image,record)
            from PIL import ImageFilter
            m=Image.fromarray((mask[top:bottom,left:right]*255).astype(np.uint8));edges=m.filter(ImageFilter.FIND_EDGES)
            view=np.asarray(Image.composite(Image.new('RGB',m.size,'#00ff88'),Image.fromarray(view),edges))
        if kind in ('pixels','scientific'):
            view=np.asarray(Image.fromarray(view).resize((view.shape[1]*scale,view.shape[0]*scale),Image.Resampling.NEAREST))
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError('Refusing to overwrite an existing export: '+str(target))
    if store.root.resolve() in target.resolve().parents:
        if 'phase3_art' in target.parts or 'archive' in target.parts:raise ValueError('Export cannot overwrite managed archive paths')
    LegacyStoreAtomic=store.atomic
    LegacyStoreAtomic(target,png_bytes(view));result.update(output=str(target),width=view.shape[1],height=view.shape[0])
    return result
