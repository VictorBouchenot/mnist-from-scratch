"""Téléchargement vérifié et lecture des quatre fichiers IDX de MNIST."""
import gzip
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
from urllib.request import urlopen
import numpy as np

BASE = 'https://ossci-datasets.s3.amazonaws.com/mnist/'
CHECKS = {
    'train-images-idx3-ubyte.gz': '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    'train-labels-idx1-ubyte.gz': '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
    't10k-images-idx3-ubyte.gz': '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1-ubyte.gz': 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6',
}


def load(data, split, n):
    arrays = []
    for kind, magic, fmt in [('images-idx3', 2051, '>4I'), ('labels-idx1', 2049, '>2I')]:
        name = f'{split}-{kind}-ubyte.gz'
        data.mkdir(exist_ok=True, parents=True)
        path = data / name
        if path.exists():
            raw = path.read_bytes()
        else:
            with urlopen(BASE + name, timeout=25) as reply:
                raw = reply.read()
        if sha256(raw).hexdigest() != CHECKS[name]:
            raise ValueError(f'SHA-256 inattendu : {name}')
        if not path.exists():
            path.write_bytes(raw)
        payload = gzip.decompress(raw)
        dims = (n, 28, 28) if magic == 2051 else (n,)
        start = 16 if magic == 2051 else 8
        if len(payload) != start + int(np.prod(dims)) or unpack_from(fmt, payload) != (magic, *dims):
            raise ValueError(f'En-tête IDX ou taille invalide : {name}')
        arrays.append(np.frombuffer(payload, dtype=np.uint8, offset=start).reshape(dims))
    return tuple(arrays)
