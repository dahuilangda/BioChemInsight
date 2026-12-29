import argparse
import csv
import hashlib
import json
import random
from itertools import batched
from math import ceil
from pathlib import Path

import cv2
import numpy as np
import torch
from SmilesPE.pretokenizer import atomwise_tokenizer
from torch.nn.utils.rnn import pad_sequence

from utils.MolNexTR.image_pose import ImageAtomPose
from utils.MolNexTR.model import MolnextrModel
from training.long_graphs.pose_loss import PoseAccuracy, pose_loss
from utils.MolNexTR.tokenization import PAD_ID

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def mounts(items):
    pairs = []
    for item in items:
        prefix, _, root = item.partition('=')
        if not prefix or not root:
            raise ValueError(f'Expected PREFIX=ROOT, got {item}')
        pairs.append((prefix, root))
    return tuple(pairs)


def local(path, mapping):
    if Path(path).exists():
        return path
    for prefix, root in mapping:
        if path.startswith(prefix):
            return root + path[len(prefix):]
    return path


def load(sources, mapping=()):
    rows = []
    for path in sources:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                points = np.asarray(json.loads(row['node_coords']), dtype=np.float32).reshape(-1, 2)
                tokens = [t for t in atomwise_tokenizer(row['SMILES']) if t.isalpha() or t.startswith('[') or t == '*']
                if 0 < len(points) <= 400 and len(points) == len(tokens) and ((0 <= points) & (points <= 1)).all():
                    rows.append((local(row['file_path'], mapping), row.get('sha256'), row['SMILES'], points))
    return rows


def read(row, model):
    raw = Path(row[0]).read_bytes()
    if row[1] and hashlib.sha256(raw).hexdigest() != row[1]:
        raise ValueError(f"Image changed: {row[0]}")
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    scale = 512 / max(height, width)
    if scale > 1:
        image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LINEAR)
    data = model.transform(image=image, keypoints=(row[3] * (width, height)).tolist())
    return data['image'], np.asarray(data['keypoints'], dtype=np.float32) / model._args.input_size


def states(model, rows, device, *, frozen=True):
    with torch.set_grad_enabled(not frozen):
        return states_inner(model, rows, device)


def states_inner(model, rows, device):
    prepared = [read(row, model) for row in rows]
    memory, layers = model.encoder(torch.stack([image for image, _ in prepared]).to(device))
    labels, indices = zip(*(model.tokenizer['chartok_coords'].smiles_to_sequence(row[2], None) for row in rows), strict=True)
    labels = pad_sequence([torch.tensor(x) for x in labels], batch_first=True, padding_value=PAD_ID).to(device)
    positions = pad_sequence([torch.tensor(x) for x in indices], batch_first=True).to(device)
    _, _, hidden = model.decoder.decoder['chartok_coords'](memory, labels, None, local_features=layers[1].float())
    atoms = hidden.gather(1, positions.unsqueeze(-1).expand(-1, -1, hidden.size(-1)))
    target = pad_sequence([torch.from_numpy(points) for _, points in prepared], batch_first=True).to(device)
    lengths = torch.tensor([len(x) for x in indices], device=device)
    return atoms, ImageAtomPose.image_grid(layers[1]).float(), ImageAtomPose.image_grid(layers[0]).float(), target, lengths


def predict(pose, atoms, coarse, fine, lengths):
    image = pose.image_features(coarse, fine if pose.fine_projection is not None else None)
    batch, height, width, channels = image.shape
    grid = torch.stack(torch.meshgrid(((torch.arange(height, device=image.device) + .5) / height,
                                       (torch.arange(width, device=image.device) + .5) / width), indexing='ij'), -1)
    keys = pose.key(torch.cat((image.reshape(batch, -1, channels), grid.flatten(0, 1).float().expand(batch, -1, -1)), -1))
    queries = pose.query(atoms)
    scores = (queries @ keys.transpose(1, 2) / (96 ** .5)).unflatten(-1, (height, width))
    padding = torch.arange(atoms.size(1), device=atoms.device)[None, :, None, None] >= lengths[:, None, None, None]
    scores = scores.masked_fill(padding, -torch.inf)
    cells = scores.flatten(-2).argmax(-1)
    if pose.offset is None:
        return scores, cells, None
    offset = pose.offset(torch.cat((queries, keys.gather(1, cells.unsqueeze(-1).expand(-1, -1, 96))), -1))
    return scores, cells, offset


def evaluate(pose, model, rows, device, side, batch):
    metric = PoseAccuracy(side)
    pose.eval()
    with torch.inference_mode():
        for part in batched(rows, batch):
            atoms, coarse, fine, target, lengths = states(model, part, device)
            _, cells, offset = predict(pose, atoms, coarse, fine, lengths)
            valid = torch.arange(atoms.size(1), device=device)[None] < lengths[:, None]
            rows_, columns = valid.nonzero(as_tuple=True)
            metric.update(target[rows_, columns], cells[rows_, columns], offset[rows_, columns] if offset is not None else None)
    return metric.compute()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('data', type=Path, nargs='+')
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--fine', action='store_true')
    parser.add_argument('--unfreeze', action='store_true')
    parser.add_argument('--encoder-lr', type=float, default=2e-5)
    parser.add_argument('--seed', type=int, default=97)
    parser.add_argument('--mount', action='append', default=[])
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.lr) <= 0:
        raise ValueError('Invalid pose training settings')
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    cv2.setNumThreads(0)
    device = torch.device('cuda')
    model = MolnextrModel(args.model, device, repair_graph=False)
    model.encoder.train(args.unfreeze).requires_grad_(args.unfreeze)
    model.decoder.eval().requires_grad_(False)
    args_width = model._args
    pose = ImageAtomPose(args_width.dec_hidden_size, args_width.encoder_dim // 4, refine=True,
                         fine_width=args_width.encoder_dim // 8 if args.fine else 0).to(device)
    side = args_width.input_size // 4 if args.fine else args_width.input_size // 8
    rows = load(args.data, mounts(args.mount))
    random.Random(args.seed).shuffle(rows)
    held, training = rows[::20][:1000], [row for index, row in enumerate(rows) if index % 20]
    args.output.mkdir(parents=True)
    (args.output / 'config.json').write_text(json.dumps(
        {'arguments': vars(args), 'model': digest(args.model), 'training': len(training), 'validation': len(held),
         'side': side}, indent=2, default=str))
    print(json.dumps({'training': len(training), 'validation': len(held), 'side': side}), flush=True)
    steps = ceil(len(training) / args.batch)
    groups = [{'params': pose.parameters(), 'lr': args.lr}]
    if args.unfreeze:
        groups.append({'params': model.encoder.parameters(), 'lr': args.encoder_lr})
    optimizer = torch.optim.AdamW(groups, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [g['lr'] for g in groups], epochs=args.epochs,
                                                   steps_per_epoch=steps, pct_start=.1)
    for epoch in range(1, args.epochs + 1):
        random.shuffle(training)
        pose.train()
        totals = torch.zeros(3, device=device, dtype=torch.float64)
        for part in batched(training, args.batch):
            atoms, coarse, fine, target, lengths = states(model, part, device, frozen=not args.unfreeze)
            scores, _, offset = predict(pose, atoms, coarse, fine, lengths)
            total, cell, regression = pose_loss(scores, offset, target, side)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_([*pose.parameters(), *(model.encoder.parameters() if args.unfreeze else [])], 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            totals += torch.stack((total, cell, regression)).detach()
        print(json.dumps({'epoch': epoch, 'loss': (totals / steps).tolist(), 'held': evaluate(
            pose, model, held, device, side, args.batch)}), flush=True)
        torch.save({'pose': pose.state_dict(), 'encoder': model.encoder.state_dict() if args.unfreeze else None,
                    'epoch': epoch, 'fine': args.fine}, args.output / f'epoch-{epoch}.pt')


if __name__ == '__main__':
    main()
