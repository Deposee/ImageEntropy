"""Synthetic/reference validation is isolated from all production populations and artwork."""
from collections import Counter
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from explorer.gpu import reference_components
from explorer.observer3 import Observer
from explorer.rarity import fixed_shapes,edge_probability
from explorer.rarity3 import tail,whole_range_log10
from explorer.stats3 import Store,Batch,report
from explorer.archive3 import Archive,export
from explorer.provenance3 import fingerprint,GENERATOR,MODEL,raw_hash
from explorer.selection3 import objectives


def reference(image,labels,root):
    ys,xs=np.where(labels==root);xy=np.column_stack((xs,ys));n=len(xs)
    x0,x1,y0,y1=int(xs.min()),int(xs.max()),int(ys.min()),int(ys.max())
    mask=labels[y0:y1+1,x0:x1+1]==root
    adjacency=int((mask[:,1:]&mask[:,:-1]).sum()+(mask[1:]&mask[:-1]).sum())
    squares=int((mask[:-1,:-1]&mask[1:,:-1]&mask[:-1,1:]&mask[1:,1:]).sum())
    eroded=mask.copy();pad=np.pad(mask,1)
    for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):eroded&=pad[1+dy:1+dy+mask.shape[0],1+dx:1+dx+mask.shape[1]]
    rgb=image[ys,xs].astype(float);centered=xy-xy.mean(axis=0)
    return dict(area=n,box=[x0,y0,x1-x0+1,y1-y0+1],centroid=xy.mean(axis=0),perimeter=4*n-2*adjacency,
        boundary_pixels=int(mask.sum()-eroded.sum()),holes=1-(n-adjacency+squares),
        covariance=(centered.T@centered)/n,rgb_min=rgb.min(axis=0),rgb_max=rgb.max(axis=0),rgb_variance=rgb.var(axis=0))


def picture(points,w=32,h=32):
    image=np.full((h,w,3),[230,160,91],np.uint8)
    for x,y in points:image[y,x]=[11,22,33]
    return image


def disk(radius,inner=0):
    return {(x+radius+2,y+radius+2) for x in range(-radius,radius+1) for y in range(-radius,radius+1)
            if inner*inner<=x*x+y*y<=radius*radius}


def main():
    results={};observer=Observer(32,32,[0],min_area=4,capacity=1024,max_points=256);device=None
    fixtures=[];fixed_ids=[];canonical_ids=[]
    for i,shape in enumerate(fixed_shapes(4)):
        fixtures.append(('tetromino_'+str(i),{(x+3,y+3) for y,x in shape},None))
    for size in (5,6,7,8):
        for i,shape in enumerate(fixed_shapes(size) if size==5 else fixed_shapes(size)[:8]):fixtures.append(('poly{}_{}'.format(size,i),{(x+3,y+3) for y,x in shape},None))
    for radius in (2,3,4,5):fixtures.append(('disk'+str(radius),disk(radius),'disk'))
    fixtures.extend([('thin_ring',disk(5,3.7),'ring'),('thick_ring',disk(6,3),'ring'),
        ('square',{(x,y) for x in range(3,8) for y in range(3,8)},'square'),
        ('rectangle',{(x,y) for x in range(3,11) for y in range(3,7)},'rectangle'),
        ('staircase_line',{(i+3,i+3) for i in range(8)}|{(i+4,i+3) for i in range(7)},'line'),
        ('cross',{(x,7) for x in range(3,12)}|{(7,y) for y in range(3,12)},'cross'),
        ('reflection_T',{(x,4) for x in range(3,10)}|{(6,y) for y in range(4,10)},'symmetric'),
        ('comb',{(x,8) for x in range(3,14)}|{(x,y) for x in range(3,14,2) for y in (6,7)},'regular'),
        ('edge',{(x,0) for x in range(8)}|{(0,y) for y in range(8)},None)])
    asymmetric=disk(4);asymmetric.remove((9,8));fixtures.append(('almost_symmetric',asymmetric,None))
    try:
        for name,points,category in fixtures:
            image=picture(points);labels,sizes=reference_components(image,0)
            root=min(y*32+x for x,y in points)
            if sizes[root]!=len(points):
                # Thin digital contours that are not four-connected must never be treated as one ring.
                assert name=='thin_ring';results[name]=dict(disconnected_four_neighbour=True,components=len(set(labels[y,x] for x,y in points)));continue
            expected=reference(image,labels,root);device=observer.cp.asarray(image)
            rows=[c for t,s,items in observer.observe(device) for c in items];actual=next(c for c in rows if c['origin']==root)
            assert actual['area']==expected['area'] and actual['box']==expected['box'] and actual['perimeter']==expected['perimeter'],name
            assert actual['boundary_pixels']==expected['boundary_pixels'] and actual['hole_count']==expected['holes'],(name,actual,expected)
            np.testing.assert_allclose(actual['centroid'],expected['centroid'],atol=1e-10)
            np.testing.assert_allclose([actual['covariance'][0],actual['covariance'][1],actual['covariance'][2]],
                [expected['covariance'][0,0],expected['covariance'][1,1],expected['covariance'][0,1]],atol=1e-10)
            for field in ('rgb_min','rgb_max','rgb_variance'):np.testing.assert_allclose(actual[field],expected[field],atol=1e-10)
            if category:assert category in actual['categories'],(name,actual['categories'],actual.get('disk_template_iou'),actual.get('ring_template_iou'))
            if name=='almost_symmetric':assert 'symmetric' not in actual['categories'] and actual['symmetry']<1
            if name.startswith('tetromino'):
                fixed_ids.append(actual['fixed_id']);canonical_ids.append(actual['canonical_id'])
            results[name]=dict(area=actual['area'],perimeter=actual['perimeter'],holes=actual['hole_count'],categories=actual['categories'])
        assert len(set(fixed_ids))==19 and sorted(Counter(canonical_ids).values())==[1,2,4,4,8]
        image=picture({(i,i) for i in range(3,10)});device=observer.cp.asarray(image)
        rows=[c for t,s,items in observer.observe(device) for c in items]
        assert not any(c['area']==7 for c in rows),'Disconnected diagonal was merged'
        image=picture({(x,y) for x in (2,3) for y in (2,3)}|{(15,15),(15,16),(15,17),(16,17)})
        device=observer.cp.asarray(image);rows=[c for t,s,items in observer.observe(device) for c in items if c['area']==4]
        assert len(rows)==2 and len({c['canonical_id'] for c in rows})==2
        results['same_bucket']=dict(eligible_area_four=2,measured_area_four=2,independent_shapes=2)
        points=disk(5,4.75);image=picture(points);device=observer.cp.asarray(image)
        rows=[c for t,s,items in observer.observe(device) for c in items]
        assert not any(c['area']==len(points) and 'ring' in c['categories'] for c in rows)
        results['disconnected_thin_circle']=dict(not_grouped_as_one_component=True,eight_neighbour_model_not_used=True)
    finally:device=None;observer.close()
    overflow=Observer(16,16,[0],capacity=2,max_points=32)
    try:
        image=np.repeat((((np.indices((8,8)).sum(axis=0)%2)*255).astype(np.uint8))[:,:,None],3,axis=2)
        image=np.repeat(np.repeat(image,2,axis=0),2,axis=1);device=overflow.cp.asarray(image)
        for t,summary,items in overflow.observe(device):
            rows=list(items);assert summary['overflow'] and summary['eligible']==64 and len(rows)==64
            assert summary['component_hist'][3]==64 and len({c['origin'] for c in rows})==64
        results['overflow']=dict(eligible=64,evaluated=len(rows),duplicate_roots=False,complete=True)
        dense_rows=rows;dense_summary=summary
    finally:device=None;overflow.close()
    large=Observer(64,64,[0],capacity=4,max_points=32)
    try:
        large.gpu.images.fill(17)
        rows=[c for t,s,items in large.observe(large.gpu.images[0]) for c in items]
        assert len(rows)==1 and rows[0]['area']==4096 and rows[0]['exact_uniform'] and not rows[0]['advanced_complete']
        assert rows[0]['rgb_variance']==[0,0,0]
        results['large_uniform']=dict(area=4096,cheap_complete=True,advanced_explicitly_missing=True)
    finally:large.close()
    drift=Observer(32,32,[7],capacity=32)
    try:
        image=np.full((32,32,3),255,np.uint8)
        for i in range(8):image[3,i+3]=[7*(i%2),40,80];image[6,i+3]=[7*i,40,80]
        device=drift.cp.asarray(image);rows=[c for t,s,items in drift.observe(device) for c in items if c['area']==8]
        assert sorted(c['max_rgb_range'] for c in rows)==[7,49]
        assert all(c['max_internal_neighbor_difference']==7 for c in rows)
        results['colour_drift']=dict(edge_tolerance=7,whole_ranges=[7,49])
    finally:device=None;drift.close()
    # Natural photograph, independent noise and blank controls use only isolated GPU
    # observation. They never enter a production database or curated archive.
    controls=Observer(32,32,[0,24,64],capacity=1024)
    try:
        rng=np.random.default_rng(20261211)
        inputs={'noise':rng.integers(0,256,(32,32,3),dtype=np.uint8),'blank':np.zeros((32,32,3),np.uint8)}
        photograph=Path('validation/city.png')
        if not photograph.exists():photograph=Path('Z:/EntropyProj/validation/city.png')
        if photograph.exists():
            with Image.open(photograph) as im:inputs['photograph']=np.asarray(im.convert('RGB').resize((32,32)))
        assert 'photograph' in inputs,'Natural-image fixture is missing'
        checked=0
        for name,image in inputs.items():
            device=controls.cp.asarray(image)
            for tolerance,summary,items in controls.observe(device):
                labels,sizes=reference_components(image,tolerance);rows=list(items)
                assert {c['origin'] for c in rows}=={root for root,n in sizes.items() if n>=4}
                for actual in rows:
                    expected=reference(image,labels,actual['origin'])
                    for field in ('area','box','perimeter','boundary_pixels'):assert actual[field]==expected[field],(name,field)
                    for field in ('centroid','rgb_min','rgb_max','rgb_variance'):np.testing.assert_allclose(actual[field],expected[field],atol=1e-10)
                    if actual['hole_count'] is not None:assert actual['hole_count']==expected['holes']
                    checked+=1
                assert summary['complete']
        results['normal_image_controls']=dict(inputs=list(inputs),tolerances=[0,24,64],components_checked=checked,cpu_reference_agrees=True)
    finally:device=None;controls.close()
    for t in (0,8,16,24,64,255):
        values=[tail(k,t,1920,1080,136)['log10_per_image_probability_upper'] for k in range(4,65)]
        assert all(a>=b-1e-10 for a,b in zip(values,values[1:]))
        np.testing.assert_allclose(10**whole_range_log10(2,t),edge_probability(t),rtol=1e-10)
    with TemporaryDirectory(dir='.') as tmp:
        store=Store(tmp,identity_cap=2);settings=dict(seed=123,fingerprint=fingerprint(),population='search',label='test')
        store.start3(settings);store.reserve3(1);batch=Batch(store)
        model=dict(width=16,height=16,tolerance=0,population='fixture',data_origin='synthetic',statistics_version='test')
        pop=batch.population(model,dense_summary)
        for c in dense_rows:batch.component(pop,c,model)
        batch.frames=1;store.commit3(batch,.1)
        archive=Archive(store,1,1)
        try:archive.prepare(np.zeros((16,16,3),np.uint8),dict(population='fixture',data_origin='synthetic'),1,True,[])
        except ValueError:pass
        else:raise AssertionError('Synthetic artwork contamination')
        legacy=Path(tmp)/'archive'/'historical.png';legacy.parent.mkdir();legacy.write_bytes(b'protected historical bytes')
        archive.cleanup();assert legacy.read_bytes()==b'protected historical bytes'
        assert store.db.execute('SELECT count(*) FROM p3_art').fetchone()[0]==0
        assert store.db.execute("SELECT evaluated FROM p3_coverage WHERE pop=? AND metric='canonical_shape'",(pop,)).fetchone()[0]==64
        assert store.db.execute("SELECT sum(count) FROM p3_hist WHERE pop=? AND metric='canonical_shape'",(pop,)).fetchone()[0]==64
        store.finish3('complete');store.close()
    results['summary']=dict(fixtures=len(fixtures),fixed_tetrominoes=19,free_tetrominoes=5,
        probability_bounds_monotone=True,synthetic_archive_blocked=True,historical_files_preserved=True)
    Path('validation').mkdir(exist_ok=True);Path('validation/phase3_geometry.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
