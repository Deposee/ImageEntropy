"""Batched noise search. Scores spatial structure, not semantic recognition."""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps
from live_stats import LiveStats
from run_support import fresh_seed, reserve_run, ScoreDistribution
from inspect_run import render_sheet


class Engine:
    def __init__(self, backend='auto', seed=None):
        self.seed = fresh_seed() if seed is None else seed
        self.xp = np
        self.cuda = False
        if backend != 'cpu':
            try:
                # This machine has CUDA 11.3; allow an explicitly configured toolkit.
                toolkit = os.environ.get('IMGREBORN_CUDA_PATH', r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.3')
                os.environ['CUDA_PATH'] = toolkit
                os.environ.setdefault('CUPY_CACHE_DIR', str(Path(__file__).parent / '.cupy_cache'))
                self.dll = os.add_dll_directory(str(Path(toolkit) / 'bin')) if os.name == 'nt' and Path(toolkit).exists() else None
                import cupy as cp
                cp.zeros(1).sum().item()  # Check runtime AND kernel compilation.
                self.xp, self.cuda = cp, True
            except Exception as exc:
                if backend == 'gpu':
                    raise RuntimeError('GPU initialization failed: ' + str(exc)) from exc
                print('GPU unavailable; using CPU:', exc)
        self.rng = self.xp.random.RandomState(self.seed)

    def host(self, value):
        return self.xp.asnumpy(value) if self.cuda else value

    def close(self):
        self.rng = None
        gc.collect()
        if self.cuda:
            self.xp.cuda.get_current_stream().synchronize()
            self.xp.get_default_memory_pool().free_all_blocks()
            self.xp.get_default_pinned_memory_pool().free_all_blocks()
            print('GPU pool after cleanup: {} bytes in use, {} bytes reserved'.format(
                self.xp.get_default_memory_pool().used_bytes(),
                self.xp.get_default_memory_pool().total_bytes()))

    def generate(self, count, height, width, mode):
        xp = self.xp
        if mode == 'independent':
            return self.rng.randint(0, 256, (count, height, width, 3)).astype(xp.uint8)
        # Explicitly biased alternative: random coarse color fields, not independent pixels.
        coarse = self.rng.randint(0, 256, (count, (height+7)//8, (width+7)//8, 3)).astype(xp.uint8)
        return xp.repeat(xp.repeat(coarse, 8, axis=1), 8, axis=2)[:, :height, :width].copy()

    def score(self, images):
        xp = self.xp
        a = xp.asarray(images, dtype=xp.float32) / 255.0
        if a.ndim != 4 or a.shape[-1] != 3 or min(a.shape[1:3]) < 16:
            raise ValueError('Expected a batch of RGB images at least 16 by 16')
        variance = a.var(axis=(1, 2)).mean(axis=1)
        contrast = xp.clip(variance / 0.0025, 0, 1)
        correlations = []
        for _ in range(3):
            var = a.var(axis=(1, 2)).mean(axis=1)
            dx = ((a[:, :, 1:] - a[:, :, :-1]) ** 2).mean(axis=(1, 2, 3))
            dy = ((a[:, 1:] - a[:, :-1]) ** 2).mean(axis=(1, 2, 3))
            correlations.append(xp.clip(1 - (dx + dy) / (4 * var + 1e-8), 0, 1))
            h, w = a.shape[1:3]
            a = a[:, :h//2*2, :w//2*2].reshape(a.shape[0], h//2, 2, w//2, 2, 3).mean(axis=(2, 4))
        score = xp.maximum(1-contrast, contrast * (0.5*correlations[0] + 0.3*correlations[1] + 0.2*correlations[2]))
        return self.host(score)

    def local(self, images, sizes=(16, 24, 40, 64), stride=4):
        """Find strongest original-resolution window, processing one frame at a time.

        Integral images avoid materializing thousands of overlapping RGB patches.
        Scores measure local correlation, not letter identity or significance.
        """
        xp = self.xp
        results = []
        for image in images:
            a = xp.asarray(image, dtype=xp.float64) / 255.0
            h, w = a.shape[:2]
            if a.ndim != 3 or a.shape[-1] != 3 or min(h, w) < 16:
                raise ValueError('Local search requires RGB images at least 16 by 16')

            def integral(v):
                padding = ((1, 0), (1, 0)) + ((0, 0),) * (v.ndim-2)
                return xp.pad(v.cumsum(axis=0).cumsum(axis=1), padding)

            means = integral(a)
            squares = integral((a*a).sum(axis=2))
            dx = integral(((a[:, 1:] - a[:, :-1])**2).sum(axis=2))
            dy = integral(((a[1:] - a[:-1])**2).sum(axis=2))
            best = dict(score=0.0, box=None, windows_tested=0)
            for size in sizes:
                if size > min(h, w):
                    continue
                ys = xp.unique(xp.append(xp.arange(0, h-size+1, stride), h-size)).astype(xp.int64)
                xs = xp.unique(xp.append(xp.arange(0, w-size+1, stride), w-size)).astype(xp.int64)
                y, x = ys[:, None], xs[None, :]

                def boxes(table, bh, bw):
                    return table[y+bh, x+bw] - table[y, x+bw] - table[y+bh, x] + table[y, x]

                mean = boxes(means, size, size) / (size*size)
                variance = xp.maximum(boxes(squares, size, size)/(size*size) - (mean*mean).sum(axis=2), 0)
                differences = (boxes(dx, size, size-1) + boxes(dy, size-1, size)) / (2*size*(size-1))
                contrast = xp.clip(variance/0.0075, 0, 1)
                correlation = xp.clip(1 - differences/(2*variance+1e-12), 0, 1) * contrast
                uniformity = 1-contrast
                scores = xp.maximum(correlation, uniformity)
                best['windows_tested'] += int(scores.size)
                index = int(scores.argmax().item())
                value = float(scores.ravel()[index].item())
                if value > best['score']:
                    row, col = divmod(index, len(xs))
                    kind = 'uniformity' if float(uniformity[row,col].item()) >= float(correlation[row,col].item()) else 'correlation'
                    best.update(score=value, kind=kind, box=[int(xs[col].item()), int(ys[row].item()), size, size])
            results.append(best)
        return results

    def tiny(self, images):
        """All 19 fixed tetrominoes: four 4-connected pixels, every valid origin.

        Score = 1 - largest per-channel range / 255. No surrounding pixels
        enter the score. This is color coherence, not semantic recognition.
        """
        xp = self.xp
        shapes = {((0, 0),)}
        for _ in range(3):
            grown = set()
            for shape in shapes:
                for y, x in shape:
                    for dy, dx in ((0,1),(0,-1),(1,0),(-1,0)):
                        points = set(shape) | {(y+dy,x+dx)}
                        if len(points) != len(shape)+1:
                            continue
                        top = min(p[0] for p in points)
                        left = min(p[1] for p in points)
                        grown.add(tuple(sorted((py-top,px-left) for py,px in points)))
            shapes = grown
        results = []
        for image in images:
            a = xp.asarray(image, dtype=xp.int16)
            h,w = a.shape[:2]
            if self.cuda:
                ordered = sorted(shapes)
                if not hasattr(self, '_tiny_kernel'):
                    ys = ','.join(str(y) for shape in ordered for y,x in shape)
                    xs = ','.join(str(x) for shape in ordered for y,x in shape)
                    source = r'''
                    extern "C" __global__ void tiny(const short* image, int h, int w,
                                                    unsigned short* ranges, unsigned char* kinds) {
                        int k = blockDim.x*blockIdx.x+threadIdx.x;
                        if (k >= h*w) return;
                        const int ys[76] = {YS};
                        const int xs[76] = {XS};
                        int y=k/w, x=k%w, best=256, kind=0;
                        for (int s=0; s<19; ++s) {
                            int span=0; bool valid=true;
                            for (int c=0; c<3; ++c) {
                                int lo=255, hi=0;
                                for (int p=0; p<4; ++p) {
                                    int yy=y+ys[s*4+p], xx=x+xs[s*4+p];
                                    if (yy>=h || xx>=w) {valid=false; break;}
                                    int v=image[(yy*w+xx)*3+c];
                                    lo=lo<v?lo:v; hi=hi>v?hi:v;
                                }
                                if (!valid) break;
                                span=span>hi-lo?span:hi-lo;
                            }
                            if (valid && span<best) {best=span; kind=s;}
                        }
                        ranges[k]=best; kinds[k]=kind;
                    }
                    '''.replace('YS',ys).replace('XS',xs)
                    self._tiny_kernel = xp.RawKernel(source, 'tiny')
                ranges = xp.empty(h*w, dtype=xp.uint16)
                kinds = xp.empty(h*w, dtype=xp.uint8)
                self._tiny_kernel(((h*w+255)//256,), (256,), (a,h,w,ranges,kinds))
                index = int(ranges.argmin().item())
                span = int(ranges[index].item())
                y,x = divmod(index,w)
                shape = ordered[int(kinds[index].item())]
                sh,sw = 1+max(p[0] for p in shape), 1+max(p[1] for p in shape)
                tested = sum(max(0,h-max(p[0] for p in s))*max(0,w-max(p[1] for p in s)) for s in ordered)
                results.append(dict(score=1-span/255, kind='tiny_cluster', box=[x,y,sw,sh],
                                    pixels=[[x+px,y+py] for py,px in shape], channel_range=span,
                                    clusters_tested=tested))
                continue
            best_range, best = 256, None
            tested = 0
            for shape in sorted(shapes):
                sh,sw = 1+max(p[0] for p in shape), 1+max(p[1] for p in shape)
                nh,nw = h-sh+1,w-sw+1
                if min(nh,nw) <= 0:
                    continue
                lo = a[shape[0][0]:shape[0][0]+nh,shape[0][1]:shape[0][1]+nw].copy()
                hi = lo.copy()
                for y,x in shape[1:]:
                    part = a[y:y+nh,x:x+nw]
                    xp.minimum(lo,part,out=lo)
                    xp.maximum(hi,part,out=hi)
                ranges = (hi-lo).max(axis=2)
                index = int(ranges.argmin().item())
                span = int(ranges.ravel()[index].item())
                tested += nh*nw
                if span < best_range:
                    y,x = divmod(index,nw)
                    best_range = span
                    best = dict(score=1-span/255, kind='tiny_cluster', box=[x,y,sw,sh],
                                pixels=[[x+px,y+py] for py,px in shape], channel_range=span)
            if best is None:
                raise ValueError('Image too small for a four-pixel connected cluster')
            best['clusters_tested'] = tested
            results.append(best)
        return results


def load_image(path, full_resolution=False):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        # Bound checking cost while preserving aspect ratio. Avoid upsampling noise.
        if not full_resolution:
            im.thumbnail((512, 512), Image.Resampling.LANCZOS)
        if min(im.size) < 16:
            raise ValueError('Image must be at least 16 pixels on each side')
        return np.asarray(im).copy()


def search(engine, args):
    output = reserve_run(args)
    args.output = str(output)
    print('Run:', output.resolve(), '| seed:', engine.seed)
    (output / 'settings.json').write_text(json.dumps(vars(args), indent=2))
    score_file = (output / 'scores.csv').open('w', newline='')
    writer = csv.writer(score_file)
    writer.writerow(['image_index','score','kind','x','y','width','height'])
    distribution = ScoreDistribution()
    records, best = [], []
    images = None
    started = time.perf_counter()
    done = passes = 0
    peak_score = None
    status = LiveStats(args.count, engine.cuda, not getattr(args, 'no_stats', False)).start()
    phase = 'interrupted/error'
    try:
        for start in range(0, args.count, args.batch):
            images = engine.generate(min(args.batch, args.count-start), args.height, args.width, args.mode)
            detections = getattr(engine, args.scoring)(images) if args.scoring in ('local','tiny') else None
            scores = np.array([d['score'] for d in detections]) if detections is not None else engine.score(images)
            done += len(scores)
            distribution.update(scores)
            for idx, value in enumerate(scores):
                detection = detections[idx] if detections is not None else {}
                writer.writerow([start+idx,float(value),detection.get('kind','global'),*(detection.get('box') or ['', '', '', ''])])
            score_file.flush()
            passes += int(np.count_nonzero(scores >= args.threshold))
            peak_score = max(peak_score if peak_score is not None else 0, float(scores.max()))
            # Keep only top K in CPU memory, regardless of pass/fail. No intermediate files.
            for idx in np.argsort(scores)[-args.keep:]:
                value = float(scores[idx])
                if len(best) < args.keep or value > best[-1][0]:
                    best.append((value, start+int(idx), engine.host(images[idx]).copy(), detections[idx] if detections is not None else None))
                    best.sort(key=lambda row: row[0], reverse=True)
                    best = best[:args.keep]
            images = None
            pool = engine.xp.get_default_memory_pool() if engine.cuda else None
            status.update(done, passes, len(best), peak_score,
                          (pool.used_bytes()/1024**2, pool.total_bytes()/1024**2) if pool else (0, 0))
        phase = 'complete'
    finally:
        status.close(phase)
        score_file.close()
        images = None
        for rank, (score, index, image, detection) in enumerate(best):
            name = 'candidate_{:03d}_{:08d}.png'.format(rank, index)
            Image.fromarray(image).save(output / name)
            record = dict(file=name, index=index, score=score, detection=detection,
                          passed=score >= args.threshold)
            if detection and detection['box']:
                x, y, w, h = detection['box']
                crop_name = name.replace('.png', '_crop.png')
                Image.fromarray(image[y:y+h, x:x+w]).save(output / crop_name)
                record['crop'] = crop_name
                if detection.get('kind') == 'tiny_cluster':
                    left, top = max(0,x-8),max(0,y-8)
                    right, bottom = min(image.shape[1],x+w+8),min(image.shape[0],y+h+8)
                    context_name = name.replace('.png', '_context.png')
                    Image.fromarray(image[top:bottom,left:right]).save(output / context_name)
                    record.update(context=context_name, context_box=[left,top,right-left,bottom-top])
            records.append(record)
        elapsed = time.perf_counter()-started
        run = dict(
            settings=vars(args), backend='gpu' if engine.cuda else 'cpu',
            elapsed_seconds=elapsed, images_checked=done, passes=passes,
            images_per_second=done/max(elapsed, 1e-9), score_distribution=distribution.summary(),
            status=phase, candidates=records, preview='top_ten.png' if records else None)
        (output / 'results.json').write_text(json.dumps(run, indent=2))
        best.clear()
        if records:
            render_sheet(output, run)
            print('Preview:', (output / 'top_ten.png').resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['auto', 'cpu', 'gpu'], default='auto')
    parser.add_argument('--seed', type=int, default=None, help='Random by default; set for repeatable runs')
    sub = parser.add_subparsers(dest='command', required=True)
    check = sub.add_parser('check')
    check.add_argument('images', nargs='+')
    check.add_argument('--scoring', choices=['local', 'tiny', 'global'], default='local')
    gen = sub.add_parser('generate')
    gen.add_argument('--count', type=int, default=1000)
    gen.add_argument('--batch', type=int, default=32)
    gen.add_argument('--width', type=int, default=128)
    gen.add_argument('--height', type=int, default=128)
    gen.add_argument('--keep', type=int, default=10, help='Retain top K regardless of threshold (default 10)')
    gen.add_argument('--threshold', type=float, default=None)
    gen.add_argument('--scoring', choices=['local', 'tiny', 'global'], default='local')
    gen.add_argument('--mode', choices=['independent', 'correlated'], default='independent')
    gen.add_argument('--output', default=None, help='Optional new directory; otherwise auto-organized under runs/')
    gen.add_argument('--no-stats', action='store_true', help='Disable live telemetry display')
    args = parser.parse_args()
    if args.seed is None:
        args.seed = fresh_seed()
    if not 0 <= args.seed < 2**32:
        parser.error('Seed must be between 0 and 4294967295')
    if args.command == 'generate':
        if args.threshold is None:
            args.threshold = {'local':0.45, 'tiny':1.0, 'global':0.15}[args.scoring]
        if min(args.width, args.height) < 16 or min(args.count, args.batch, args.keep) < 1:
            parser.error('Dimensions must be >=16; count, batch, keep must be positive')
        if not 0 <= args.threshold <= 1:
            parser.error('Threshold must be between 0 and 1')
        # Conservative bound including random integer buffers and scoring temporaries.
        if args.batch * args.width * args.height * 128 > 512 * 1024**2:
            parser.error('Batch exceeds the conservative 512 MiB working budget; lower --batch')
    engine = Engine(args.backend, args.seed)
    try:
        print('Backend:', 'GPU' if engine.cuda else 'CPU')
        if args.command == 'check':
            for path in args.images:
                image = load_image(path, full_resolution=args.scoring != 'global')
                result = getattr(engine,args.scoring)(image[None])[0] if args.scoring != 'global' else dict(score=float(engine.score(image[None])[0]))
                print(json.dumps(dict(file=path, scoring=args.scoring, **result)))
        else:
            search(engine, args)
    finally:
        engine.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped; retained candidates saved and GPU memory released.')
