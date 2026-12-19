"""Legacy pool ordering and last-batch padding, including evaluation reordering."""

import random
import numpy as np
from torch.utils.data import Sampler


class HierarchicalSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=True, seed=42):
        self.dataset, self.batch_size, self.shuffle, self.seed = dataset, batch_size, shuffle, seed
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if seed is not None:
            # Deliberately preserve the source's global RNG side effects.
            random.seed(seed)
            np.random.seed(seed)
        labels = getattr(dataset, "sampler_labels", None)
        if labels is None:
            labels = dataset.labels
        self.label_indices = {label: [] for label in range(6)}
        for index, label in enumerate(labels):
            if label not in self.label_indices:
                raise ValueError("Hierarchical sampler requires proxy targets in 0..5")
            self.label_indices[label].append(index)
        self.total_samples = len(dataset)

    def __iter__(self):
        pools = {label: indices.copy() for label, indices in self.label_indices.items()}
        if self.shuffle:
            for indices in pools.values():
                random.shuffle(indices)
        batches = []
        while sum(map(len, pools.values())):
            count = min(self.batch_size, sum(map(len, pools.values())))
            selected = []
            for _ in range(count // 2):
                for label in range(6):
                    if pools[label]:
                        selected.append(pools[label].pop(0))
                        break
            current, attempts = 0, 0
            while len(selected) < count:
                if not any(pools.values()):
                    break
                label = 1 + current % 5
                if pools[label]:
                    selected.append(pools[label].pop(0))
                    attempts = 0
                else:
                    attempts += 1
                current += 1
                if attempts >= 5:
                    if pools[0]:
                        selected.append(pools[0].pop(0))
                        attempts = 0
                    else:
                        break
            batches.append(selected)
        if batches and len(batches[-1]) < self.batch_size:
            batches[-1].extend(random.choices(range(self.total_samples), k=self.batch_size - len(batches[-1])))
        if self.shuffle:
            for batch in batches:
                random.shuffle(batch)
        return iter([index for batch in batches for index in batch])

    def __len__(self):
        # Source intentionally reports the unpadded size. Trainer truncates
        # gathered eval arrays to this size; prediction uses sequential loaders.
        return self.total_samples
