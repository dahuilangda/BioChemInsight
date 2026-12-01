"""Chemical edge supervision without invented drawing wedge labels."""
import torch
import torch.nn.functional as F


REVIEWED_PLAIN_SINGLE = 7


CHEMICAL_TYPES = {'SINGLE': 1, 'DOUBLE': 2, 'TRIPLE': 3, 'AROMATIC': 4}


def chemical_targets(annotation):
    count = len(annotation['atoms'])
    if [atom['atom_id'] for atom in annotation['atoms']] != list(range(count)):
        raise ValueError('Chemical atom identifiers are not contiguous')
    targets = torch.zeros(count, count, dtype=torch.long)
    targets.fill_diagonal_(-100)
    seen = set()
    for bond in annotation['bonds']:
        first, second = bond['begin'], bond['end']
        if not 0 <= first < count or not 0 <= second < count or first == second:
            raise ValueError('Invalid chemical bond endpoints')
        identity = tuple(sorted((first, second)))
        if identity in seen:
            raise ValueError('Repeated chemical bond')
        seen.add(identity)
        if bond['chemical_type'] not in CHEMICAL_TYPES:
            raise ValueError(f'Unsupported chemical bond type: {bond["chemical_type"]}')
        targets[first, second] = targets[second, first] = CHEMICAL_TYPES[bond['chemical_type']]
    return targets


def apply_reviewed_directions(targets, wedges, *, ordinary_singles=()):
    for start, end, kind in wedges:
        if (
            type(start) is not int or type(end) is not int or type(kind) is not int
            or not 0 <= start < len(targets) or not 0 <= end < len(targets)
            or kind not in (5, 6) or targets[start, end] != 1 or targets[end, start] != 1
        ):
            raise ValueError('Reviewed wedge must identify a distinct single bond')
        targets[start, end], targets[end, start] = kind, 11 - kind
    for first, second in ordinary_singles:
        if (
            type(first) is not int or type(second) is not int
            or not 0 <= first < len(targets) or not 0 <= second < len(targets)
            or targets[first, second] != 1 or targets[second, first] != 1
        ):
            raise ValueError('Reviewed plain mark must identify a distinct single bond')
        targets[first, second] = targets[second, first] = REVIEWED_PLAIN_SINGLE
    return targets


def chemical_edge_sums(logits, targets, *, positive_weight=0.5, reviewed_plain_weight=1.0):
    """Return a differentiable sum and valid-image denominator for DDP.

    MolSight's seven classes use 1,5,6 for ordinary/depicted stereo single
    bonds. Chemical-only labels cannot identify the depicted wedge direction,
    so marginalize those classes rather than supervising an invented wedge.
    Balance positive and negative pair means within each supervised image;
    the caller must globally reduce `images` before scaling backward.
    """
    if logits.ndim != 4 or logits.shape[-1] != 7 or logits.shape[:-1] != targets.shape:
        raise ValueError('Expected B x N x N x 7 logits and aligned targets')
    if logits.shape[1] != logits.shape[2]:
        raise ValueError('Edge matrices must be square')
    if not 0 < positive_weight < 1:
        raise ValueError('Positive weight must be between zero and one')
    if not 0 < reviewed_plain_weight <= 1:
        raise ValueError('Reviewed plain weight must be in (0, 1]')
    if targets.dtype != torch.long or ((targets != -100) & ((targets < 0) | (targets > REVIEWED_PLAIN_SINGLE))).any():
        raise ValueError('Edge labels must be 0..7 or -100')
    value = logits.float()
    grouped = torch.stack((value[..., 0], torch.logsumexp(value[..., [1, 5, 6]], dim=-1),
                           value[..., 2], value[..., 3], value[..., 4]), dim=-1)
    directional = targets.ge(5)
    topology = targets.masked_fill(directional, 1)
    losses = F.cross_entropy(grouped.reshape(-1, 5), topology.reshape(-1),
                             ignore_index=-100, reduction='none').reshape(targets.shape)
    direction_logits = value[directional]
    direction_targets = targets[directional]
    reviewed_plain = direction_targets.eq(REVIEWED_PLAIN_SINGLE)
    direction_targets = direction_targets.masked_fill(reviewed_plain, 1)
    direction_loss = direction_logits[:, [1, 5, 6]].logsumexp(-1) - direction_logits.gather(
        1, direction_targets.unsqueeze(-1)
    ).squeeze(-1)
    losses = losses.masked_scatter(directional, losses[directional] + torch.where(
        reviewed_plain, direction_loss * reviewed_plain_weight, direction_loss
    ))
    positive, negative = targets.gt(0), targets.eq(0)
    positive_counts = positive.sum((1, 2))
    negative_counts = negative.sum((1, 2))
    positive_mean = (losses * positive).sum((1, 2)) / positive_counts.clamp_min(1)
    negative_mean = (losses * negative).sum((1, 2)) / negative_counts.clamp_min(1)
    positive_scale = positive_counts.gt(0).float() * positive_weight
    negative_scale = negative_counts.gt(0).float() * (1 - positive_weight)
    scale = positive_scale + negative_scale
    per_image = (positive_scale * positive_mean + negative_scale * negative_mean) / scale.clamp_min(1e-12)
    return {'loss_sum': per_image.sum(), 'images': scale.gt(0).sum(),
            'positive_pairs': positive_counts.sum(), 'negative_pairs': negative_counts.sum()}
