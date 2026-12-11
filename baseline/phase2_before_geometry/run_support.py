"""Automatic run reservation and bounded-memory score distribution summaries."""
from datetime import datetime
from pathlib import Path
import secrets
import numpy as np


def fresh_seed():
    return secrets.randbits(32)


def reserve_run(args):
    if args.output:
        path = Path(args.output)
        path.mkdir(parents=True, exist_ok=False)
        return path
    root = Path('runs')
    root.mkdir(exist_ok=True)
    name = '{}_{}_{}_s{}'.format(datetime.now().strftime('%Y%m%d_%H%M%S_%f'),
                                args.mode, args.scoring, args.seed)
    for suffix in range(1000):
        path = root / (name if suffix == 0 else name+'_'+str(suffix))
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError('Cannot reserve a unique run directory')


class ScoreDistribution:
    def __init__(self):
        self.histogram = np.zeros(1000, dtype=np.int64)
        self.count = 0
        self.total = self.squares = 0.0
        self.minimum, self.maximum = float('inf'), float('-inf')

    def update(self, scores):
        self.histogram += np.histogram(scores, bins=1000, range=(0, 1))[0]
        self.count += len(scores)
        self.total += float(np.sum(scores))
        self.squares += float(np.sum(scores*scores))
        self.minimum = min(self.minimum, float(np.min(scores)))
        self.maximum = max(self.maximum, float(np.max(scores)))

    def summary(self):
        if not self.count:
            return dict(count=0)
        mean = self.total/self.count
        cdf = self.histogram.cumsum()
        quantiles = {str(p): min(int(np.searchsorted(cdf, max(1, np.ceil(p*self.count)))), 999)/1000
                     for p in (0.5, 0.9, 0.95, 0.99, 0.999)}
        return dict(count=self.count, mean=mean, std=float(np.sqrt(max(0,self.squares/self.count-mean*mean))),
                    min=self.minimum, max=self.maximum, quantile_bin_lower_bounds=quantiles,
                    bin_width=0.001, histogram=self.histogram.tolist())
