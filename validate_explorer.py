"""Independent correctness and persistence checks for the persistent engine."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from explorer import VERSION
from explorer.gpu import GPU,philox_words,reference_components
from explorer.rarity import rarity,fixed_shapes,edge_probability
from explorer.store import Store


def main():
    report={};rng=np.random.RandomState(923);g=GPU(32,32,4);cp=g.cp
    images=image=device=None
    try:
        assert philox_words(0,0)==(0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8)
        images=cp.asnumpy(g.generate(0,0,4))
        expected=np.array(philox_words(0,0),dtype='<u4').view(np.uint8)
        np.testing.assert_array_equal(images.ravel()[:16],expected)
        single=cp.asnumpy(g.generate(2,0,1))[0]
        np.testing.assert_array_equal(single,images[2])
        assert not np.array_equal(images[0],images[1])
        for _ in range(12):
            seed=int.from_bytes(rng.bytes(8),'little');frame=int.from_bytes(rng.bytes(8),'little')%(2**36)
            actual_bytes=cp.asnumpy(g.generate(frame,seed,1)).ravel()[:16]
            expected_bytes=np.array(philox_words(frame*192,seed),dtype='<u4').view(np.uint8)
            np.testing.assert_array_equal(actual_bytes,expected_bytes)
        cases=[]
        for size in (5,6,7,8,12,24):
            a=rng.randint(0,256,(32,32,3)).astype(np.uint8)
            # A contiguous boundary line; this is validation only, never production generation.
            a[31,:size]=[17,91,203];cases.append(('size'+str(size),a,0))
        a=rng.randint(0,256,(32,32,3)).astype(np.uint8)
        for x in range(12): a[0,x]=[x*7,0,0]
        cases.append(('transitive_growth',a,7))
        a=np.full((32,32,3),255,np.uint8);cases.append(('white',a,0))
        cases.append(('black',np.zeros((32,32,3),np.uint8),0))
        cases.append(('all_edges',images[0],255))
        checker=np.repeat(((np.indices((32,32)).sum(axis=0)%2)*255).astype(np.uint8)[:,:,None],3,axis=2)
        cases.append(('unsigned_difference_extremes',checker,254))
        letter=Image.new('RGB',(20,20),'white')
        ImageDraw.Draw(letter).text((2,-3),'A',fill='black',font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',23))
        embedded=images[0].copy();embedded[9:29,5:25]=np.asarray(letter)
        cases.append(('letter_in_noise',embedded,0))
        for t in (0,8,24,64): cases.append(('noise'+str(t),images[1],t))
        reference = Path('test.jpg') if Path('test.jpg').exists() else Path('validation/city.png')
        with Image.open(reference) as im:
            photo=np.asarray(im.convert('RGB').resize((32,32)))
        cases.append(('photo',photo,24))
        shuffled=photo.reshape(-1,3).copy();rng.shuffle(shuffled)
        cases.append(('shuffled_photo',shuffled.reshape(photo.shape),24))
        for name,a,t in cases:
            expected_labels,sizes=reference_components(a,t)
            device=cp.asarray(a);found,hist=g.detect(device,t)
            actual=cp.asnumpy(g.labels).reshape(32,32)
            rgb=a.astype(np.int16)
            matches=int((np.max(np.abs(rgb[:,1:]-rgb[:,:-1]),axis=2)<=t).sum()+(np.max(np.abs(rgb[1:]-rgb[:-1]),axis=2)<=t).sum())
            assert matches==g.last_edge_count,(name,matches,g.last_edge_count)
            np.testing.assert_array_equal(actual,expected_labels,err_msg=name)
            assert sum(hist)==len(sizes),(name,hist,len(sizes))
            longest={}
            for category,axis in [('line:h',1),('line:v',0)]:
                lines=np.moveaxis(rgb,axis,1)
                maximum=1
                for line in lines:
                    run=1
                    for j in range(1,len(line)):
                        run=run+1 if np.max(np.abs(line[j]-line[j-1]))<=t else 1
                        maximum=max(maximum,run)
                longest[category]=maximum
            for category,maximum in longest.items():
                found_line=[r for r in found if r['category']==category]
                assert (found_line[0]['size'] if found_line else 1)==(maximum if maximum>=4 else 1),(name,category,maximum,found_line)
            for r in found:
                if r['category'].startswith('component'):
                    assert sizes[r['origin']]==r['size']
                    crop,mask,meta=g.specimen(device,r)
                    chosen=np.unpackbits(mask)[:crop.shape[0]*crop.shape[1]].reshape(crop.shape[:2]).astype(bool)
                    assert int(chosen.sum())==r['size']
            report[name]=dict(maximum_component=max(sizes.values()),components=len(sizes))
        sample=cp.asnumpy(g.generate(19,123,4))
        for _ in range(30):
            sample=np.concatenate((sample,cp.asnumpy(g.generate(100+_*4,123,4))))
        flat=sample.ravel().astype(float)
        assert abs(float(flat.mean())-127.5)<0.4
        assert abs(float(np.corrcoef(flat[:-1],flat[1:])[0,1]))<0.01
        report['rng_smoke']=dict(mean=float(flat.mean()),adjacent_correlation=float(np.corrcoef(flat[:-1],flat[1:])[0,1]),
                                 note='Smoke test only, not a proof of independence or a full RNG test suite')
        images=image=device=None
    finally: g.close()
    assert cp.get_default_memory_pool().total_bytes()==0
    with TemporaryDirectory(dir='.') as tmp:
        s=Store(tmp)
        settings=dict(width=32,height=32,tolerances=[0,24],algorithm=VERSION,seed=123,spatial_every=0)
        s.start(settings);assert s.reserve(4)==0
        s.checkpoint(4,4096,100,0.5,{'test':[1,2,3]})
        assert s.reserve(4)==4
        s.finish('interrupted');s.close()
        s=Store(tmp);s.start(settings,resume=True)
        assert s.next==8
        assert s.db.execute('SELECT skipped FROM runs WHERE id=?',(s.run,)).fetchone()[0]==4
        assert s.totals()['images']==4
        assert s.reserve(2)==8
        s.checkpoint(2,2048,50,0.2,{'test':[2,0,0]})
        assert s.totals()['images']==6
        record=dict(size=8,frame=9,category='component:4',tolerance=0)
        crop=np.full((4,4,3),91,np.uint8);mask=np.packbits(np.ones(16,np.uint8))
        metadata=dict(mask_shape=[4,4])
        path=s.archive(record,crop,mask,metadata,full=crop)
        s.record('test',record,path)
        assert not s.is_record('test',8) and s.is_record('test',9)
        assert s.archive(record,crop,mask,metadata,full=crop)==path
        s.cleanup()
        assert (Path(tmp)/path/'original.png').exists()
        with Image.open(Path(tmp)/path/'original.png') as im: np.testing.assert_array_equal(np.asarray(im),crop)
        assert s.db.execute('SELECT count(*) FROM records').fetchone()[0]==1
        full_a=np.zeros((8,8,3),np.uint8);full_b=np.full((8,8,3),255,np.uint8)
        full_a[:4,:4]=crop;full_b[:4,:4]=crop
        a_path=s.archive(record,crop,mask,dict(metadata),full_a)
        b_path=s.archive(record,crop,mask,dict(metadata),full_b)
        assert a_path!=b_path
        with Image.open(Path(tmp)/a_path/'original.png') as im:np.testing.assert_array_equal(np.asarray(im),full_a)
        with Image.open(Path(tmp)/b_path/'original.png') as im:np.testing.assert_array_equal(np.asarray(im),full_b)
        disposable=np.full((4,4,3),92,np.uint8)
        path2=s.archive(record,disposable,mask,dict(metadata))
        s.record('disposable',record,path2,promote=False,protected=False)
        s.record('shared',record,path,promote=False,protected=False)
        s.cleanup(budget=1)
        assert not (Path(tmp)/path2).exists()
        assert (Path(tmp)/path/'original.png').exists()
        assert s.db.execute('SELECT count(*) FROM records').fetchone()[0]==1
        reader=Store(tmp,readonly=True)
        assert reader.totals()['images']==6
        s.checkpoint(1,1024,10,0.1,{'test':[1]})
        assert reader.totals()['images']==6
        reader.close()
        reader=Store(tmp,readonly=True)
        assert reader.totals()['images']==7
        reader.close()
        s.finish('complete');s.close()
    exact=rarity(dict(size=4,tolerance=0,category='component:0'),16,16,1)
    assert abs(exact['fixed_spanning_tree_log10_probability_upper']+9*np.log10(256))<1e-10
    uniform=rarity(dict(size=256,tolerance=0,category='component:10'),16,16,1)
    assert uniform['method'].startswith('exact probability')
    assert [len(fixed_shapes(k)) for k in range(4,9)]==[19,63,216,760,2725]
    assert edge_probability(0)==256**-3 and edge_probability(255)==1
    report['persistence']='Reservation recovery, skipped-frame accounting, checkpoint totals, record protection and lossless dedup passed'
    Path('validation').mkdir(exist_ok=True)
    Path('validation/explorer_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
