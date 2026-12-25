"""Load the four RQ2 datasets using the authors' image and label conventions."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATASETS = {
    'mnist': {'classes': 10, 'train': 60000, 'test': 10000},
    'fmnist': {'classes': 10, 'train': 60000, 'test': 10000},
    'kmnist': {'classes': 10, 'train': 60000, 'test': 10000},
    'emnist': {'classes': 26, 'train': 124800, 'test': 20800},
}


def load_data(dataset):
    spec = DATASETS[dataset]
    path = ROOT / 'data' / (dataset + '.npz')
    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in ('x_train', 'y_train', 'x_test', 'y_test')}
    for split in ('train', 'test'):
        x = data['x_' + split]
        y = data['y_' + split].reshape(-1)
        if x.shape != (spec[split], 28, 28) or y.shape != (spec[split],):
            raise ValueError('Unexpected dataset shapes for ' + dataset + '/' + split)
        if x.dtype != np.uint8 or y.min() != 0 or y.max() != spec['classes'] - 1:
            raise ValueError('Unexpected pixel type or label range for ' + dataset)
        data['y_' + split] = y
    return data
