import hashlib
import json

import numpy as np


class DirectionReplay:
    def __init__(self, sampler, indices):
        if len(set(indices)) != len(indices) or len(indices) < sampler.batch_size * sampler.world_size:
            raise ValueError('Direction replay needs distinct records for one global batch')
        self.sampler = sampler
        self.indices = tuple(sorted(indices))
        signature = json.dumps([sampler.definition_sha256, self.indices])
        self.definition_sha256 = hashlib.sha256(signature.encode()).hexdigest()

    def domain_for_update(self, update):
        return self.sampler.domain_for_update(update)

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        sampler = self.sampler
        for offset, batch in enumerate(sampler):
            if offset % sampler.accumulation:
                yield batch
                continue
            update = sampler.start_update + offset // sampler.accumulation
            rng = np.random.default_rng(np.random.SeedSequence([sampler.seed, update, 0xD1EC7]))
            global_batch = rng.choice(self.indices, size=sampler.world_size * sampler.batch_size, replace=False)
            left = sampler.rank * sampler.batch_size
            yield global_batch[left:left + sampler.batch_size].tolist()
