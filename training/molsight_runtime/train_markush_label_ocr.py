from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


HEIGHT = 32
WIDTH = 128


def prepare_crop(glyph: Image.Image) -> np.ndarray:
    glyph = glyph.convert("L")
    glyph.thumbnail((WIDTH - 8, HEIGHT - 4), Image.Resampling.LANCZOS)
    scale = min((WIDTH - 8) / glyph.width, (HEIGHT - 4) / glyph.height)
    size = tuple(max(1, round(value * scale)) for value in glyph.size)
    glyph = glyph.resize(size, Image.Resampling.BILINEAR)
    canvas = Image.new("L", (WIDTH, HEIGHT), 255)
    canvas.paste(glyph, (4, (HEIGHT - glyph.height) // 2))
    return 1 - np.asarray(canvas, dtype=np.float32) / 255


def load(path: Path) -> tuple[torch.Tensor, list[str]]:
    samples = []
    labels = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            with Image.open(row["image_path"]) as image:
                box = tuple(round(value * size) for value, size in zip(row["bbox"], image.size * 2))
                samples.append(prepare_crop(image.crop(box)))
            labels.append(row["label"])
    return torch.tensor(np.stack(samples)).unsqueeze(1), labels


class LabelReader(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, WIDTH // 4)),
        )
        self.sequence = nn.GRU(192, 96, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(192, classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(images).flatten(1, 2).transpose(1, 2)
        sequence, _ = self.sequence(hidden)
        return self.classifier(sequence)


def decode(tokens: list[int], alphabet: str) -> str:
    result = []
    previous = 0
    for token in tokens:
        if token and token != previous:
            result.append(alphabet[token - 1])
        previous = token
    return "".join(result)


def train(split: Path, output: Path, epochs: int, device: str) -> None:
    torch.manual_seed(42)
    train_images, train_labels = load(split / "train.jsonl")
    validation_images, validation_labels = load(split / "validation.jsonl")
    alphabet = "".join(sorted(set("".join(train_labels))))
    indices = {char: index for index, char in enumerate(alphabet, 1)}
    lengths = torch.tensor([len(label) for label in train_labels])
    targets = torch.zeros((len(train_labels), int(lengths.max())), dtype=torch.long)
    for target, label in zip(targets, train_labels, strict=True):
        target[:len(label)] = torch.tensor([indices[char] for char in label])
    loader = DataLoader(TensorDataset(train_images, targets, lengths), batch_size=64, shuffle=True)
    model = LabelReader(len(alphabet) + 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    criterion = nn.CTCLoss(zero_infinity=False)
    for epoch in range(epochs):
        model.train()
        losses = []
        for images, target, length in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device)).log_softmax(-1).transpose(0, 1)
            input_lengths = torch.full((len(images),), logits.shape[0], dtype=torch.long)
            loss = criterion(logits, target.to(device), input_lengths, length)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        print(f"{epoch + 1} {torch.stack(losses).mean().item():.5f}", flush=True)
    model.eval()
    predictions = []
    with torch.inference_mode():
        for images in validation_images.split(64):
            tokens = model(images.to(device)).argmax(-1).tolist()
            predictions.extend(decode(row, alphabet) for row in tokens)
    seen = set(train_labels)
    totals = Counter()
    rows = []
    for gold, prediction in zip(validation_labels, predictions, strict=True):
        group = "seen" if gold in seen else "unseen"
        totals.update({group: 1, f"{group}_exact": int(gold == prediction)})
        rows.append({"gold": gold, "prediction": prediction, "group": group})
    output.mkdir()
    torch.save({"alphabet": alphabet, "model": model.state_dict()}, output / "model.pt")
    (output / "report.json").write_text(json.dumps({"totals": totals, "rows": rows}, indent=2) + "\n")
    print(json.dumps(totals))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args.split, args.output, args.epochs, args.device)


if __name__ == "__main__":
    main()
