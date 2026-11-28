import argparse
from hashlib import sha256
from pathlib import Path

import torch


HEAD_PREFIX = "decoder.edges."


def digest(path: Path) -> str:
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def tensors(checkpoint: dict, name: str) -> dict[str, torch.Tensor]:
    return {key.removeprefix("module."): value for key, value in checkpoint[name].items()}


def assert_unchanged(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> None:
    if before.keys() != after.keys():
        raise ValueError("Frozen checkpoint keys differ")
    for name, tensor in before.items():
        proposed = after[name]
        if tensor.dtype != proposed.dtype or not torch.equal(tensor, proposed):
            raise ValueError(f"Frozen tensor differs: {name}")


def pack(base_path: Path, trained_path: Path, output: Path) -> None:
    base = torch.load(base_path, map_location="cpu", weights_only=True)
    trained = torch.load(trained_path, map_location="cpu", weights_only=True)
    assert_unchanged(tensors(base, "encoder"), tensors(trained, "encoder"))
    base_decoder = tensors(base, "decoder")
    trained_decoder = tensors(trained, "decoder")
    assert_unchanged(
        {name: tensor for name, tensor in base_decoder.items() if not name.startswith(HEAD_PREFIX)},
        {name: tensor for name, tensor in trained_decoder.items() if not name.startswith(HEAD_PREFIX)},
    )
    original = {name for name in base_decoder if name.startswith(HEAD_PREFIX)}
    revised = {name for name in trained_decoder if name.startswith(HEAD_PREFIX)}
    if not original or original != revised or any(
        base_decoder[name].shape != trained_decoder[name].shape
        or base_decoder[name].dtype != trained_decoder[name].dtype for name in original
    ):
        raise ValueError("Edge head architecture differs")
    if not any(not torch.equal(base_decoder[name], trained_decoder[name]) for name in revised):
        raise ValueError("Edge head weights did not change")
    payload = {
        "base_checkpoint_sha256": digest(base_path),
        "trained_checkpoint_sha256": digest(trained_path),
        "state_dict": {name[len(HEAD_PREFIX):]: trained_decoder[name] for name in sorted(revised)},
    }
    with output.open("xb") as stream:
        torch.save(payload, stream)


def main() -> None:
    parser = argparse.ArgumentParser(description="Package a stereo head against its frozen checkpoint.")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pack(args.base, args.trained, args.out)


if __name__ == "__main__":
    main()
