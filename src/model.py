"""Réseau dense et rétropropagation en NumPy, sans différentiation automatique."""
import numpy as np


class Dense:
    def __init__(self, widths, seed, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.weights = [(rng.standard_normal((a, b)) * np.sqrt((2 if i < len(widths)-2 else 1) / a)).astype(dtype)
                        for i, (a, b) in enumerate(zip(widths, widths[1:]))]
        self.biases = [np.zeros(w.shape[1], dtype=dtype) for w in self.weights]

    def forward(self, x):
        a = [x]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = a[-1] @ w + b
            a.append(np.maximum(z, 0) if i < len(self.weights)-1 else z)
        return a

    def loss_grad(self, x, labels):
        a = self.forward(x)
        z = a[-1] - a[-1].max(axis=1, keepdims=True)
        exp = np.exp(z)
        sums = exp.sum(axis=1, keepdims=True)
        idx = np.arange(len(labels))
        loss = np.mean(np.log(sums[:, 0]) - z[idx, labels])
        dz = exp / sums
        dz[idx, labels] -= 1
        dz /= len(labels)
        grads = []
        for i in range(len(self.weights)-1, -1, -1):
            grads.append((a[i].T @ dz, dz.sum(axis=0)))
            if i:
                dz = (dz @ self.weights[i].T) * (a[i] > 0)
        return float(loss), grads[::-1]

    def predict(self, x):
        return self.forward(x)[-1].argmax(axis=1)
