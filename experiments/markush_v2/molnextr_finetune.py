"""MolNexTR end-to-end finetuning (final version): USPTO 54k real pages.

Pipeline: image → Swin encoder → 6-layer Transformer decoder → autoregressive
atom token sequence.
Token format: SOS [atom_char x_bin y_bin] [atom_char x_bin y_bin] ... EOS
Each atom is followed by its x/y coordinate bins. At inference, atom elements
and coordinates are parsed from the sequence, followed by all-pair bond-order
prediction.
"""
import hashlib
import io, os, sys, time, json, glob, random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/data/BioChemInsight/experiments/markush_v2')
sys.path.insert(0, '/data/BioChemInsight')

from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
from PIL import Image
import pyarrow.parquet as pq

from molnextr_model import MolNexTR, load_pretrained

ROOT = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
SNAP = str(Path('/home/dahuilangda/.cache/huggingface/hub/'
                'datasets--docling-project--MarkushGrapher-2-Datasets/'
                'snapshots/e90868cdd3b62f1fe175d9ede9e0c65485c4a96c'))
SUB = os.path.join(SNAP, 'uspto-mol-m-54k')
DEVICE = 'cuda:0'
UPDATES = int(os.environ.get('E2E_UPDATES', 20000))
LR = 1e-4
SEED = 47
INPUT_SIZE = 384
MAX_TOKENS = 256
VOCAB_SIZE = 229
PAD_ID = 0
SOS_ID = 1
EOS_ID = 2
UNK_ID = 3
X_BIN_START = 101
Y_BIN_START = 165
COORD_BINS = 64


def load_vocab():
    vocab_path = ('/data/BioChemInsight/experiments/raster_to_coords/'
                  'MolScribe/molscribe/vocab/vocab_chars.json')
    with open(vocab_path) as f:
        vocab_list = json.load(f)
    return {tok: i for i, tok in enumerate(vocab_list)}, \
           {i: tok for i, tok in enumerate(vocab_list)}


def smiles_to_tokens(smiles, coords_norm, vocab):
    """SMILES + normalized coordinates → token sequence (each atom character
    followed by x_bin, y_bin)."""
    tokens = [SOS_ID]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    atom_idx = 0
    for ch in smiles:
        tid = vocab.get(ch, UNK_ID)
        tokens.append(tid)
        if ch.isalpha() or ch == '[' or ch == '*':
            if atom_idx < len(coords_norm):
                x, y = coords_norm[atom_idx]
                x_bin = X_BIN_START + min(COORD_BINS - 1,
                                          int(x * (COORD_BINS - 1)))
                y_bin = Y_BIN_START + min(COORD_BINS - 1,
                                          int(y * (COORD_BINS - 1)))
                tokens.append(x_bin)
                tokens.append(y_bin)
            atom_idx += 1
        if len(tokens) >= MAX_TOKENS - 1:
            break
    tokens.append(EOS_ID)
    return tokens[:MAX_TOKENS], atom_idx


def get_norm_coords(mol):
    if mol.GetNumConformers() == 0:
        from rdkit.Chem import AllChem
        AllChem.Compute2DCoords(mol)
    if mol.GetNumConformers() == 0:
        return None
    conf = mol.GetConformer(0)
    coords = []
    for i in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        coords.append([pos.x, pos.y])
    mc = np.array(coords)
    mn, mx = mc.min(0), mc.max(0)
    span = np.maximum(mx - mn, 1e-6)
    return ((mc - mn) / span).tolist()


def build_dataset(vocab):
    files = sorted(glob.glob(os.path.join(SUB, '*.parquet')))
    pages = []
    for f in files:
        t = pq.read_table(f, columns=['page_image', 'cxsmiles_dataset'])
        for ri in range(t.num_rows):
            row = t.slice(ri, 1).to_pylist()[0]
            cx = row.get('cxsmiles_dataset', '')
            img_bytes = row.get('page_image', {}).get('bytes', b'')
            smi = cx.split(' |')[0] if ' |' in cx else cx
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() < 4:
                continue
            coords = get_norm_coords(mol)
            if coords is None:
                continue
            tokens, _ = smiles_to_tokens(smi, coords, vocab)
            if tokens is None:
                continue
            pages.append({'img_bytes': img_bytes, 'smiles': smi,
                          'tokens': tokens, 'coords': coords})
    print(f'dataset: {len(pages)} pages', flush=True)
    return pages


def main():
    torch.manual_seed(SEED)
    random.seed(SEED)
    vocab, itos = load_vocab()
    pages = build_dataset(vocab)

    # Build the model
    model = MolNexTR()
    model = load_pretrained(
        model, '/data/BioChemInsight/models/molnextr_best.pth')
    model = model.to(DEVICE)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=UPDATES, eta_min=1e-6)
    rng = random.Random(SEED)
    OUT = ROOT / 'm5_molnextr_e2e' / 'train'
    OUT.mkdir(parents=True, exist_ok=True)
    log = (OUT / 'updates.jsonl').open('w')
    meta = {'recipe': 'e2e autoregressive atom sequence CE',
            'base': 'molnextr_best.pth', 'lr': LR,
            'script_sha': hashlib.sha256(
                Path(__file__).read_bytes()).hexdigest()[:16]}
    log.write(json.dumps({'run_meta': meta}) + '\n')
    began = time.monotonic()
    skips = Counter()

    for update in range(1, UPDATES + 1):
        opt.zero_grad(set_to_none=True)
        losses = []
        for _ in range(1):
            page = pages[int(rng.random() * len(pages))]
            img = Image.open(io.BytesIO(page['img_bytes'])).convert('RGB')
            cropped_384 = img.resize((INPUT_SIZE, INPUT_SIZE), Image.LANCZOS)
            img_t = torch.tensor(
                np.array(cropped_384).transpose(2, 0, 1),
                dtype=torch.float32).unsqueeze(0).to(DEVICE) / 255.0
            img_t = (img_t - torch.tensor([0.485, 0.456, 0.406])
                     .view(1, 3, 1, 1).to(DEVICE)) / \
                    torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) \
                    .to(DEVICE)
            tokens_t = torch.tensor([page['tokens']], device=DEVICE)

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                memory = model.encoder(img_t)
                logits, _states = model.decoder(tokens_t[:, :-1], memory)
                tgt = tokens_t[:, 1:]
                loss = F.cross_entropy(
                    logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1),
                    ignore_index=PAD_ID, label_smoothing=0.1)
            if not torch.isfinite(loss):
                skips['nonfinite'] += 1
                continue
            loss.backward()
            losses.append(loss.detach())

        if not losses:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        scheduler.step()

        if update % 200 == 0:
            model.eval()
            avg = float(sum(losses) / len(losses))
            row = {'update': update, 'loss': round(avg, 4),
                   'skips': dict(skips),
                   'lr': round(scheduler.get_last_lr()[0], 6),
                   'seconds': round(time.monotonic() - began, 1)}
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(json.dumps(row), flush=True)
            model.train()
        if update % 5000 == 0:
            torch.save({'model': model.state_dict(), 'updates': update},
                       OUT / f'e2e_{update:06d}.pth')
    torch.save({'model': model.state_dict(), 'updates': UPDATES},
               OUT / 'e2e_final.pth')
    print('e2e train done', flush=True)


if __name__ == '__main__':
    main()
