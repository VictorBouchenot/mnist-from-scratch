"""Tracer les résultats et l'exemple sélectionné par l'expérience."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from data_mnist import load
from src.shift import shift

INK, TEAL, GRID = '#251f21', '#36786a', '#eae9ea'


def main():
    out = Path('figures'); out.mkdir(exist_ok=True)
    with Path('results/decalages.csv').open() as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(4.4,2.75), layout='constrained')
    for model,label,color in [('lineaire','Linéaire','#867c80'),('standard','Réseau standard',INK),
                              ('augmente','Entraîné avec décalages',TEAL)]:
        data = np.array([[100*int(r['corrects'])/int(r['total']) for r in rows
                          if r['modele'] == model and int(r['dx']) == dx and int(r['dy']) == 0]
                         for dx in range(-4,5)])
        ax.fill_between(range(-4,5),data.min(axis=1),data.max(axis=1),color=color,alpha=.13)
        ax.plot(range(-4,5), data.mean(axis=1), '-o', ms=3, lw=1.8,label=label,color=color)
    ax.set(xticks=range(-4,5), yticks=range(0,101,25), ylim=(0,104),
           xlabel='Déplacement horizontal (px)', ylabel='Bonnes réponses (%)')
    ax.grid(axis='y',color=GRID); ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,fontsize=8,loc='lower center')
    fig.savefig(out/'decalages.png',dpi=200)
    plt.close(fig)
    e = json.loads(Path('results/exemple.json').read_text())
    test, _ = load(Path('data'), 't10k', 10000)
    x = test[e['index']]
    fig, axes = plt.subplots(1,2, figsize=(4.4,1.8), layout='constrained')
    for ax,im,title in zip(axes, (x,shift(x,4)), (f"Original · prédit {e['avant']}", f"+4 px · prédit {e['apres']}")):
        ax.imshow(im,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        ax.set_title(title,fontsize=10); ax.axis('off')
    fig.savefig(out/'exemple.png',dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
