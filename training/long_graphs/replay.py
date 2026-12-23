import argparse
import json
from itertools import batched
from pathlib import Path

import torch

from training.long_graphs.finetune import images, reference_model, references
from training.long_graphs.train import digest
from utils.MolNexTR.model import MolnextrModel


@torch.no_grad()
def cache(args):
    args.output.mkdir(parents=True)
    teacher = reference_model(args.reference, torch.device('cuda'))
    batches = references(teacher, args.data, args.batch)
    del teacher
    model = MolnextrModel(args.model, torch.device('cuda'))
    files = []
    for index, shard in enumerate(batched(batches, 16)):
        samples = []
        for paths, *targets in shard:
            memory, layers = model.encoder(images(model, paths))
            samples.append((memory.cpu(), layers[1].bfloat16().cpu(), *targets))
        path = args.output / f'{index:04d}.pt'
        torch.save(samples, path)
        files.append(path.name)
        print(path.name, len(samples), flush=True)
    info = dict(model=digest(args.model), reference=digest(args.reference),
                data=digest(args.data), count=len(batches), files=files, reference_batch_invariant=True)
    (args.output / 'manifest.json').write_text(json.dumps(info, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('reference', 'model', 'data', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--batch', type=int, default=12)
    cache(parser.parse_args())
