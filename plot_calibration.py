"""Plot paired calibration CSVs; requires matplotlib (installed in system Python here)."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('local_run')
    parser.add_argument('tiny_run')
    args = parser.parse_args()
    paths = [Path(args.local_run),Path(args.tiny_run)]
    fig,axes = plt.subplots(1,2,figsize=(11,4.2))
    for ax,path in zip(axes,paths):
        run = json.loads((path/'results.json').read_text())
        with (path/'scores.csv').open() as source:
            scores = np.array([float(row['score']) for row in csv.DictReader(source)])
        tiny = run['settings']['scoring']=='tiny'
        bins = np.arange(0.88,0.971,1/255) if tiny else 25
        ax.hist(scores,bins=bins,color='#4084be',edgecolor='white')
        ax.axvline(np.median(scores),color='#da7724',label='Median {:.4f}'.format(np.median(scores)))
        ax.axvline(scores.max(),color='#a12d40',linestyle='--',label='Maximum {:.4f}'.format(scores.max()))
        ax.set(title='Four-pixel clusters' if tiny else 'Local spatial correlation',
               xlabel='Best score in each Full HD image',ylabel='Images')
        ax.legend(frameon=False,fontsize=9)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Noise calibration: 1,000 frames per detector, threshold 0, same seeded frames')
    fig.tight_layout()
    target=paths[0]/'paired_distribution.png'
    fig.savefig(target,dpi=160)
    plt.close(fig)
    print(target)


if __name__ == '__main__':
    main()
