"""Image-only decoding with optional aligned graph predictions."""

import torch
from torch.nn.utils.rnn import pad_sequence

from .decoding import BeamSearchDecoder, GreedyDecoder
from .direction import predict_bond_directions
from .model import get_edge_prediction
from .policy import frozen_forward, policy_mode, sample_completions
from .tokenizer import EOS_ID, PAD_ID


def predict_images(
    model, images, *, formats=("char",), direction_head=None, encode_individually=False,
):
    policy = getattr(model, "module", model)
    with policy_mode(policy, adapters=None), frozen_forward(images.device):
        image_features = None
        if encode_individually and len(images) > 1:
            image_features = torch.cat([policy.get_image_features(image) for image in images.split(1)])
        predictions, intermediate = sample_completions(
            policy,
            images,
            image_features,
            GreedyDecoder(temperature=0, eot=EOS_ID, return_token_logps=False),
            1,
        )
        predictions["terminated"] = (
            intermediate["raw_tokens"].eq(EOS_ID).any(dim=1).tolist()
        )
        predictions.update(edges=None, edge_scores=None, coords=None)
        if direction_head is not None:
            offset = policy.sample_begin - 1
            predictions["bond_directions"] = [
                predict_bond_directions(direction_head, hidden,
                                        [position + offset for position in indices], smiles)
                if ended else []
                for hidden, indices, smiles, ended in zip(
                    intermediate["hidden_states"], predictions["indices"],
                    predictions["smiles"], predictions["terminated"], strict=True
                )
            ]
        if not set(formats) & {"edges", "coords"}:
            return predictions
        lengths = [len(indices) for indices in predictions["indices"]]
        count = len(lengths)
        if not max(lengths, default=0):
            for name in ("edges", "edge_scores", "coords"):
                if name in formats or name == "edge_scores" and "edges" in formats:
                    predictions[name] = [[] for _ in range(count)]
            return predictions
        hidden = intermediate["hidden_states"]
        features = intermediate["image_features"]
        indices = (
            pad_sequence(
                [
                    torch.tensor(values, dtype=torch.long)
                    for values in predictions["indices"]
                ],
                batch_first=True,
                padding_value=PAD_ID,
            ).to(hidden.device)
            + policy.sample_begin
        )
        if "edges" in formats:
            if policy.decoder.edge_predictor is None:
                raise ValueError("The checkpoint has no edge predictor")
            logits = policy.decoder.edge_predictor(hidden, indices, inference=True)
            predictions["edges"], predictions["edge_scores"] = get_edge_prediction(
                logits.softmax(dim=-1),
                lengths,
            )
        if "coords" in formats:
            predictor = policy.decoder.loc_predictor
            if predictor is None:
                raise ValueError("The checkpoint has no coordinate predictor")
            positions = None
            if hasattr(policy.decoder, "embed_cos"):
                length = hidden.shape[1]
                positions = (
                    policy.decoder.embed_cos[:, :length].to(features.dtype),
                    policy.decoder.embed_sin[:, :length].to(features.dtype),
                )
            for block in getattr(predictor, "loc_blocks", ()):
                hidden = block(hidden, features, position_embeddings=positions)
            coordinates = predictor(hidden, indices)[0]
            predictions["coords"] = [
                coordinates[index, :length].tolist()
                for index, length in enumerate(lengths)
            ]
    return predictions


def predict_beam_candidates(model, images, *, beam_size=3):
    if type(beam_size) is not int or beam_size < 2:
        raise ValueError("Beam size must be an integer of at least two")
    policy = getattr(model, "module", model)
    strategy = BeamSearchDecoder(beam_size, EOS_ID)
    with policy_mode(policy, adapters=None), frozen_forward(images.device):
        features = policy.get_image_features(images).flatten(2).transpose(1, 2)
        features = features.repeat_interleave(beam_size, dim=0)
        tokens = torch.tensor([policy.initial_tokens], device=features.device).repeat(len(features), 1)
        scores = features.new_zeros(len(features), dtype=torch.float32)
        cache, hooks = policy.install_kv_cache_hooks()
        self_attention = tuple(
            projection
            for block in policy.decoder.blocks
            for projection in (block.attn.key, block.attn.value)
        )
        try:
            while tokens.shape[1] < policy.max_len:
                _, logits, _, _ = policy.decoder(tokens[:, -1:], features, kv_cache=cache)
                logits = logits[:, -1]
                for logit_filter in policy.logit_filters:
                    logit_filter.apply(logits, tokens)
                tokens, done = strategy.update(tokens, logits, scores)
                if done or tokens.shape[1] >= policy.max_len:
                    break
                for projection in self_attention:
                    cache[projection] = cache[projection].index_select(0, strategy.source_indices)
        finally:
            for hook in hooks:
                hook.remove()
    candidates = []
    for finished in strategy.finished_sequences or ({} for _ in images):
        group = []
        for sequence, score in finished.items():
            content = list(sequence[policy.sample_begin:-1])
            candidate = policy.tokenizer.sequence_to_smiles(content)
            candidate["avg_logprob"] = score / (len(content) + 1)
            group.append(candidate)
        candidates.append(sorted(group, key=lambda candidate: -candidate["avg_logprob"]))
    return candidates
