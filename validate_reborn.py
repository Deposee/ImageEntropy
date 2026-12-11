"""Deterministic behavioral validation; writes inspectable controls and report."""
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reborn import Engine, load_image


def main():
    out = Path('validation')
    out.mkdir(exist_ok=True)
    rng = np.random.RandomState(123)
    reference = Path('test.jpg') if Path('test.jpg').exists() else Path('validation/city.png')
    photo = load_image(reference)
    shuffled = photo.reshape(-1, 3).copy()
    rng.shuffle(shuffled)
    letter = Image.new('RGB', (128, 128), 'white')
    draw = ImageDraw.Draw(letter)
    draw.text((20, 0), 'A', fill='black', font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 110))
    controls = {'city': photo, 'shuffled_city': shuffled.reshape(photo.shape),
                'letter': np.asarray(letter), 'blank': np.zeros((128,128,3), np.uint8),
                'noise': rng.randint(0,256,(128,128,3)).astype(np.uint8)}
    data = Path(r'C:\Users\DeposeE\AppData\Local\Programs\Python\Python38\Lib\site-packages\skimage\data')
    for name in ['astronaut.png', 'camera.png', 'coffee.png']:
        if (data/name).exists():
            controls[Path(name).stem] = load_image(data/name)
    engines = [Engine('cpu',42), Engine('gpu',42)]
    report = {}
    try:
        for name, image in controls.items():
            Image.fromarray(image).save(out/(name+'.png'))
            scores = [float(e.score(image[None])[0]) for e in engines]
            np.testing.assert_allclose(scores[0], scores[1], atol=2e-5)
            report[name] = scores[1]
        for name in controls:
            if name not in ['noise','shuffled_city']:
                assert report[name] > 0.15, (name, report[name])
        assert max(report[n] for n in ['noise','shuffled_city']) < 0.15
        noise = engines[1].generate(256,128,128,'independent')
        scores = engines[1].score(noise)
        assert float(scores.max()) < 0.15
        report['noise_256_max'] = float(scores.max())
        noise = None
        for e in engines:
            sample = e.generate(32,128,128,'independent')
            e.score(sample)  # Warm up compilation before timing.
            start = time.perf_counter()
            for _ in range(10):
                sample = e.generate(32,128,128,'independent')
                e.score(sample)
            report['gpu_images_per_second' if e.cuda else 'cpu_images_per_second'] = 320/(time.perf_counter()-start)
            sample = None
        print(json.dumps(report, indent=2))
        (out/'report.json').write_text(json.dumps(report,indent=2))
    finally:
        for e in engines:
            e.close()
    assert engines[1].xp.get_default_memory_pool().total_bytes() == 0


if __name__ == '__main__':
    main()
