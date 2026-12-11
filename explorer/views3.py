"""On-demand file views only; no web service or permanent debug crop collection."""
from html import escape
import json
from pathlib import Path
from PIL import Image,ImageDraw
from .archive3 import load_discovery
from .provenance3 import reconstruct


def gallery(store,output,mode='science',limit=10):
    if mode=='science':
        ids=[r[0] for r in store.db.execute('SELECT r.id FROM p3_leaders l JOIN p3_records r ON l.record_id=r.id ORDER BY r.created DESC LIMIT ?',(limit,))]
        records=[load_discovery(store,i) for i in ids]
    else:
        records=[json.loads(r[0])['source'] for r in store.db.execute("SELECT metadata FROM p3_art WHERE status='present' ORDER BY score DESC LIMIT ?",(limit,))]
    rows=max(1,(len(records)+4)//5);sheet=Image.new('RGB',(1280,40+rows*300),'#171c24');draw=ImageDraw.Draw(sheet)
    draw.text((12,8),mode+' collection | on-demand nearest-neighbour contexts | originals untouched',fill='white')
    cache={}
    for i,record in enumerate(records):
        key=(record['seed'],record['frame'],tuple(record['image_dimensions']))
        if key not in cache:cache[key]=reconstruct(record)[0]
        image=cache[key];x,y,w,h=record['box'];left,top=max(0,x-4),max(0,y-4)
        view=Image.fromarray(image[top:min(image.shape[0],y+h+4),left:min(image.shape[1],x+w+4)])
        factor=min(224/view.width,224/view.height)
        view=view.resize((max(1,int(view.width*factor)),max(1,int(view.height*factor))),Image.Resampling.NEAREST)
        px,py=(i%5)*256,40+(i//5)*300;sheet.paste(view,(px+12,py))
        draw.text((px+12,py+230),'area {} | {}'.format(record['area'],','.join(record['categories'])[:24]),fill='white')
        draw.text((px+12,py+246),'range {} | edge tolerance {}'.format(record['max_rgb_range'],record['tolerance']),fill='#b4c5d5')
        draw.text((px+12,py+262),'frame '+str(record['frame']),fill='#b4c5d5')
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True);sheet.save(output)
    print(json.dumps(dict(output=str(output),items=len(records),mode=mode)))


def chart(result,output):
    if not result['populations']:raise ValueError('No observations to chart')
    pop=max(result['populations'],key=lambda x:x['distributions'].get('area',{}).get('evaluated',0))
    metrics=[('area','Area: bins 0..63 = 1..64, then log2'),('colour_range','Maximum RGB range: exact byte values'),
             ('circularity','4*pi*A/P^2: 32 bins on [0,1]'),('symmetry','Symmetry overlap: 32 bins on [0,1]'),
             ('linearity','Linearity: 32 bins on [0,1]'),('hole_count','Holes: 0..30, then >=31')]
    model=pop['model'];parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="790" viewBox="0 0 1200 790">',
        '<rect width="1200" height="790" fill="#fafafa"/>',
        '<text x="24" y="28" font-family="sans-serif" font-size="18">Eligible-component distributions: {}x{}, tolerance {}, {}</text>'.format(model['width'],model['height'],model['tolerance'],escape(model['population']))]
    for i,(metric,title) in enumerate(metrics):
        x,y=30+(i%2)*590,70+(i//2)*235;data=pop['distributions'].get(metric,{});bins=sorted((int(b),int(n)) for b,n in data.get('bins',[]) if b!='__other__')
        parts.append('<text x="{}" y="{}" font-family="sans-serif" font-size="14">{}</text>'.format(x,y,escape(title)))
        maximum=max([n for b,n in bins]+[1]);last=max([b for b,n in bins]+[31]);width=510/(last+1)
        for b,n in bins:
            height=135*n/maximum
            parts.append('<rect x="{:.2f}" y="{:.2f}" width="{:.2f}" height="{:.2f}" fill="#337eae"/>'.format(x+b*width,y+160-height,max(.5,width-.5),height))
        for fraction in (0,.5,1):
            parts.append('<text x="{}" y="{}" font-family="sans-serif" font-size="10">{}</text>'.format(x+515,y+160-135*fraction,int(maximum*fraction)))
        parts.append('<text x="{}" y="{}" font-family="sans-serif" font-size="11">bin 0 to {} | eligible {} | evaluated {} | missing {}</text>'.format(x,y+180,last,data.get('eligible',0),data.get('evaluated',0),data.get('not_evaluated',0)))
    parts.append('<text x="24" y="775" font-family="sans-serif" font-size="11">Counts, not probabilities. Model {}. Shape/geometry tails are not calibrated familywise p-values.</text></svg>'.format(escape(pop['id'][:16])))
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text('\n'.join(parts),encoding='utf-8')
