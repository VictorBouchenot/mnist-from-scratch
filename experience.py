"""Comparer un modèle linéaire et deux réseaux denses, sur le test officiel MNIST."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from data_mnist import load
from src.model import Dense
from src.shift import random_shift, shift

SEEDS = (2026, 2027, 2028)
WIDTHS = (784, 128, 64, 10)
EPOCHS, BATCH = 12, 128


def flatten(x):
    return x.reshape(len(x), 784).astype(np.float32) / np.float32(255)


def train(net, x, y, val_x, val_y, seed, augment=False):
    order_rng, shift_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    logs = []
    velocities = [(np.zeros_like(w), np.zeros_like(b)) for w,b in zip(net.weights, net.biases)]
    for epoch in range(EPOCHS):
        lr = .045 * (.86 ** epoch)
        order = order_rng.permutation(len(y))
        total_loss = 0.
        for i in range(0, len(y), BATCH):
            ids = order[i:i+BATCH]
            images = random_shift(x[ids], shift_rng) if augment else x[ids]
            loss, grads = net.loss_grad(flatten(images), y[ids])
            total_loss += len(ids)*loss
            for w,b,(vw,vb),(dw,db) in zip(net.weights, net.biases, velocities, grads):
                vw *= .85
                vw -= lr*dw
                vb *= .85
                vb -= lr*db
                w += vw
                b += vb
        logs.append((epoch+1, total_loss/len(y), int(np.sum(net.predict(val_x) == val_y)), len(val_y)))
    return logs


def correct(m, x, y):
    return int(np.sum(m.predict(flatten(x)) == y))


def run(data, out):
    out.mkdir(exist_ok=True, parents=True)
    x, y = load(data, 'train', 60000)
    order = np.random.default_rng(511).permutation(len(y))
    ix, iv = order[5000:], order[:5000]
    vx = flatten(x[iv])
    trained = {}
    with (out/'entrainement.csv').open('w', newline='') as f:
        rows = csv.writer(f)
        rows.writerow(('seed', 'modele', 'epoque', 'perte', 'validation_corrects', 'validation_total'))
        for seed in SEEDS:
            for name in ('lineaire', 'standard', 'augmente'):
                m = Dense((784,10) if name == 'lineaire' else WIDTHS, seed)
                rows.writerows((seed, name, ep, f'{loss:.8f}', c, n) for ep,loss,c,n in
                               train(m, x[ix], y[ix], vx, y[iv], seed, name == 'augmente'))
                trained[(seed,name)] = m
                print(f'{seed} {name} terminé', flush=True)
    del x, y, vx
    test, labels = load(data, 't10k', 10000)
    right = shift(test, 4)
    crop = test.copy()
    crop[..., -4:] = 0
    keep = np.all(test[..., -4:] == 0, axis=(1,2))
    control = {}
    with (out/'decalages.csv').open('w', newline='') as f:
        rows = csv.writer(f)
        rows.writerow(('seed', 'modele', 'dx', 'dy', 'corrects', 'total'))
        for (seed,name),m in trained.items():
            for dx,dy in [(d,0) for d in range(-4,5)] + [(0,d) for d in range(-4,5) if d]:
                rows.writerow((seed,name,dx,dy,correct(m,shift(test,dx,dy),labels),len(labels)))
            control.setdefault(name, []).append(dict(seed=seed,
                original=correct(m,test,labels), rognage=correct(m,crop,labels), decalage=correct(m,right,labels),
                sans_perte_original=correct(m,test[keep],labels[keep]),
                sans_perte_decalage=correct(m,right[keep],labels[keep])))
    summary = dict(total=len(labels), sans_perte=int(keep.sum()), modeles=control)
    (out/'rognage.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    # Illustration reproductible : premier exemple admissible bien classé avant, mal classé après.
    plain = trained[(SEEDS[0], 'standard')]
    before = plain.predict(flatten(test))
    after = plain.predict(flatten(right))
    i = int(np.flatnonzero(keep & (before == labels) & (after != labels))[0])
    (out/'exemple.json').write_text(json.dumps(dict(index=i, vrai=int(labels[i]), avant=int(before[i]),
                                                  apres=int(after[i])), indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, default=Path('results'))
    args = p.parse_args()
    run(args.data, args.out)
