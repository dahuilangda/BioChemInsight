import argparse
import json
import statistics
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from sparse_causal_loss import sparse_causal_loss


class OutputHead(nn.Linear):
    def forward(self, hidden, logits_to_keep):
        selected = hidden if logits_to_keep is None else hidden[:, logits_to_keep, :]
        return SimpleNamespace(logits=super().forward(selected))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--vocab", type=int, default=248320)
    parser.add_argument("--tokens", type=int, default=577)
    parser.add_argument("--supervised", type=int, default=150)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    if not 0 < args.supervised < args.tokens or args.iterations < 1:
        parser.error("Require 0 < supervised < tokens and at least one iteration")

    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    dtype = torch.bfloat16 if is_cuda else torch.float32
    torch.manual_seed(74)
    head = OutputHead(args.width, args.vocab, bias=False, device=device, dtype=dtype)
    head.requires_grad_(False)
    hidden = torch.randn(1, args.tokens, args.width, device=device, dtype=dtype, requires_grad=True)
    labels = torch.randint(args.vocab, (1, args.tokens), device=device)
    labels[:, :-args.supervised] = -100

    def dense():
        logits = head(hidden, logits_to_keep=None).logits.float()
        targets = F.pad(labels, (0, 1), value=-100)[:, 1:]
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())

    def sparse():
        return sparse_causal_loss(head, {"hidden": hidden, "labels": labels})

    def step(loss_function):
        loss = loss_function()
        gradient, = torch.autograd.grad(loss, (hidden,))
        return loss.detach(), gradient

    dense_loss, dense_gradient = step(dense)
    sparse_loss, sparse_gradient = step(sparse)
    torch.testing.assert_close(sparse_loss, dense_loss, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(sparse_gradient, dense_gradient, rtol=0.02, atol=1e-5)
    report = {"shape": vars(args), "measurements": {}}
    if is_cuda:
        stream = torch.cuda.current_stream(device)
        stream.synchronize()
        for name, fn in (("dense", dense), ("sparse", sparse)):
            times = []
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
            for _ in range(args.iterations):
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record(stream)
                step(fn)
                end.record(stream)
                end.synchronize()
                times.append(begin.elapsed_time(end))
            report["measurements"][name] = {
                "median_ms": statistics.median(times),
                "peak_increment_bytes": torch.cuda.max_memory_allocated(device) - baseline,
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
