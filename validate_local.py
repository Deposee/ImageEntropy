"""Full-resolution tiny-anomaly and noise controls; no image downsampling."""
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reborn import Engine


def main():
    out = Path('validation/local')
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(871)
    letter = Image.new('RGB', (20, 20), 'white')
    ImageDraw.Draw(letter).text((2, -3), 'A', fill='black', font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 23))
    letter.save(out/'letter_20.png')
    cpu, gpu = Engine('cpu'), Engine('gpu')
    report = {}
    try:
        # Compare local CPU/GPU arithmetic independently of their random generators.
        small = rng.randint(0,256,(1,128,128,3)).astype(np.uint8)
        small[:,43:63,51:71] = np.asarray(letter)
        c, g = cpu.local(small)[0], gpu.local(small)[0]
        np.testing.assert_allclose(c['score'], g['score'], atol=1e-8)
        assert c['box'] == g['box']
        for i, (x, y) in enumerate([(731,419), (0,0), (1900,1060), (958,538)]):
            image = rng.randint(0,256,(1080,1920,3)).astype(np.uint8)
            image[y:y+20,x:x+20] = np.asarray(letter)
            start = time.perf_counter()
            result = gpu.local(image[None])[0]
            result['seconds'] = time.perf_counter()-start
            assert result['score'] > 0.45, result
            bx, by, bw, bh = result['box']
            assert bx < x+20 and bx+bw > x and by < y+20 and by+bh > y, result
            report['letter_'+str(i)] = result
            if i == 0:
                Image.fromarray(image).save(out/'letter_in_full_hd.png')
                Image.fromarray(image[by:by+bh,bx:bx+bw]).resize((320,320),Image.Resampling.NEAREST).save(out/'detected_crop.png')
                report['letter_global_score'] = float(gpu.score(image[None])[0])
        maxima = []
        for _ in range(12):
            image = rng.randint(0,256,(1080,1920,3)).astype(np.uint8)
            maxima.append(gpu.local(image[None])[0]['score'])
        assert max(maxima) < 0.45, maxima
        report['full_hd_noise_maxima'] = maxima
        for name, value in [('black',0),('gray',128),('white',255)]:
            image = np.full((1,1080,1920,3), value, np.uint8)
            result = gpu.local(image)[0]
            assert result['score'] > 0.99 and result['kind'] == 'uniformity', result
            assert float(gpu.score(image)[0]) > 0.99
            report[name] = result
        image = rng.randint(0,256,(1,1080,1920,3)).astype(np.uint8)
        image[:,419:439,731:751] = 128
        result = gpu.local(image)[0]
        assert result['score'] > 0.99 and result['kind'] == 'uniformity'
        report['local_flat_patch'] = result
        image = None
        print(json.dumps(report,indent=2))
        (out/'report.json').write_text(json.dumps(report,indent=2))
    finally:
        cpu.close()
        gpu.close()
    assert gpu.xp.get_default_memory_pool().total_bytes() == 0


if __name__ == '__main__':
    main()
