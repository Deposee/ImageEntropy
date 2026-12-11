"""Summarize exact per-image maxima and build a top-ten inspection sheet."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def inspect(path):
    path = Path(path)
    run = json.loads((path/'results.json').read_text())
    with (path/'scores.csv').open() as source:
        scores = np.array([float(row['score']) for row in csv.DictReader(source)])
    tiny = run['settings']['scoring']=='tiny'
    levels = (0.90,0.92,0.94,0.96,1.0) if tiny else (0.12,0.13,0.14,0.15,0.45)
    summary = dict(scoring=run['settings']['scoring'], resolution=[run['settings']['width'],run['settings']['height']],
                   count=len(scores), seed=run['settings']['seed'], mean=float(scores.mean()),
                   std=float(scores.std()), min=float(scores.min()), max=float(scores.max()),
                   quantiles={str(p):float(np.quantile(scores,p)) for p in (0.5,0.9,0.95,0.99,0.999)},
                   exceedances={str(t):int((scores>=t).sum()) for t in levels})
    if tiny:
        ranges = np.rint((1-scores)*255).astype(int)
        summary['winning_channel_range_counts'] = {str(r):int((ranges==r).sum()) for r in np.unique(ranges)}
    render_sheet(path, run)
    (path/'calibration_summary.json').write_text(json.dumps(summary,indent=2))
    print(str(path))
    print(json.dumps(summary,indent=2))


def render_sheet(path, run):
    path = Path(path)
    tiny = run['settings']['scoring']=='tiny'
    records = run['candidates'][:10]
    rows = max(1,(len(records)+4)//5)
    sheet = Image.new('RGB',(1280,40+rows*300),'#171c24')
    draw = ImageDraw.Draw(sheet)
    settings = run['settings']
    draw.text((12,8), '{} | {} frames {}x{} | seed {} | {} passes | best {} regardless of threshold'.format(
        settings['scoring'],run['images_checked'],settings['width'],settings['height'],settings['seed'],run['passes'],len(records)),fill='white')
    for i, record in enumerate(records):
        x,y = (i%5)*256,40+(i//5)*300
        detection = record.get('detection') or {}
        with Image.open(path/record['file']) as image:
            bx,by,bw,bh = detection.get('box') or [0,0,image.width,image.height]
            if tiny:
                left,top = max(0,bx-6),max(0,by-6)
                right,bottom = min(image.width,bx+bw+6),min(image.height,by+bh+6)
                region = image.crop((left,top,right,bottom))
                scale = min(224//region.width,224//region.height)
                region = region.resize((region.width*scale,region.height*scale),Image.Resampling.NEAREST)
                outline = ImageDraw.Draw(region)
                for px,py in detection['pixels']:
                    outline.rectangle(((px-left)*scale,(py-top)*scale,(px-left+1)*scale-1,(py-top+1)*scale-1),outline='#00ff88',width=1)
            else:
                region = image.crop((bx,by,bx+bw,by+bh)).resize((224,224),Image.Resampling.NEAREST)
            sheet.paste(region,(x+12,y))
        draw.text((x+12,y+230),'#{} score {:.5f} | image {}'.format(i+1,record['score'],record['index']),fill='white')
        draw.text((x+12,y+247),'at {},{} | {}x{}'.format(bx,by,bw,bh),fill='#b4c5d5')
        if tiny:
            draw.text((x+12,y+264),'4 pixels outlined | RGB range '+str(detection['channel_range']),fill='#00ff88')
        passed = record.get('passed',record['score'] >= settings['threshold'])
        draw.text((x+12,y+280),'PASS' if passed else 'Below threshold',fill='#00ff88' if passed else '#e4b46a')
    sheet.save(path/'top_ten.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    inspect(parser.parse_args().run)
