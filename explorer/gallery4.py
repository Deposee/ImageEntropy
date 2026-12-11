"""Static serial-bearing sheets; no automatic thumbnail files."""
import json
import math
from PIL import Image,ImageDraw
import numpy as np
from .catalog4 import listing,detail,serial
from .frames4 import FrameCache,view,atomic_png


def export_gallery(db,path,limit=10,sort='recent',mode='unique',padding=4,clean=False):
    if not 1<=limit<=100 or not 0<=padding<=256:raise ValueError('Invalid gallery limits')
    if mode=='raw':
        items=[detail(db,serial(row[0])) for row in db.execute('SELECT l.discovery FROM p3_leaders x JOIN p4_links l ON l.record=x.record_id LIMIT ?',(limit,))]
    else:items=listing(db,limit,0,sort,{'artwork':1} if mode=='art' else {},'frames' if mode=='frames' else 'unique')
    sheet=Image.new('RGB',(1280,48+max(1,math.ceil(len(items)/5))*300),'#111318');draw=ImageDraw.Draw(sheet);draw.text((16,14),'ImgReborn / '+mode+' discoveries / original pixels, nearest-neighbour scaling',fill='#dbdfeb');cache=FrameCache()
    for i,item in enumerate(items):
        px,py=(i%5)*256+12,48+(i//5)*300;r=item['metadata']
        try:
            crop=Image.fromarray(view(r,cache.get(r),'context',padding));crop.thumbnail((232,216),Image.Resampling.NEAREST);sheet.paste(crop,(px,py))
        except Exception as exc:draw.text((px,py+20),'Provenance unavailable',fill='#e8a88a')
        draw.text((px,py+224),item['serial']+' | frame '+str(item['frame']),fill='white')
        if not clean:
            draw.text((px,py+240),'area {} | {}'.format(item['area'],','.join(r.get('categories',[]))[:24]),fill='#cbd3df')
            draw.text((px,py+256),'range {} | t {}'.format(item['colour_range'],','.join(map(str,item['tolerances']))),fill='#a8b4c6')
        if item['title']:draw.text((px,py+272),item['title'][:30],fill='#73dca7')
    atomic_png(np.asarray(sheet),path);return dict(output=str(path),items=len(items),mode=mode)
