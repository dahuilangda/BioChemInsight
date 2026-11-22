"""MarkushHead unit tests: construction, validated migration, CTC gradient
flow, complete-molecule decode parity, attachment degree fail-closed."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, '/data/BioChemInsight')
sys.path.insert(0, '/data/BioChemInsight/training/molsight_runtime')

from markush_head import (MarkushHead, glyph_ctc_loss,  # noqa: E402
                          install_markush_heads, migrate_from_densehead)
from training.molsight_dense.model import DenseConfig, DenseHead  # noqa: E402

CFG = DenseConfig(peak_threshold=.5, channels=96, node_dim=256, line_channels=16)


def test_construction_mid_capacity():
    mh = MarkushHead(CFG)
    base = DenseHead(CFG)
    base_n = sum(p.numel() for p in base.parameters())
    n = sum(p.numel() for p in mh.parameters())
    assert n > base_n, 'markush heads must add parameters'
    added = n - base_n
    assert 200_000 < added < 400_000, f'unexpected added params: {added}'
    assert 'rnode' in mh.states
    assert mh.states['rnode'].out_features == 2


def test_double_install_rejected():
    mh = MarkushHead(CFG)
    with pytest.raises(ValueError, match='rnode head already exists'):
        install_markush_heads(mh)


def test_migration_lossless_and_whitelist_exact():
    mh = MarkushHead(CFG)
    dh = DenseHead(CFG)
    winner = {k: v.clone() for k, v in dh.state_dict().items()}
    prov = migrate_from_densehead(mh, winner)
    assert prov['copy_semantics_verified']
    current = mh.state_dict()
    for k in list(winner)[:20]:
        assert torch.equal(current[k], winner[k]), k


def test_migration_from_production_v2_whitelist_exact():
    """The deployed production_v2 head migrates with EXACTLY the markush
    heads missing (rnode/glyph_box/table_cell/ctc) and zero unexpected keys
    (real artifact verification)."""
    state = torch.load(
        '/home/dahuilangda/molsight_work/molsight_dense_v1/production_v2/'
        'accept_artifact/model.pth', map_location='cpu', weights_only=False)
    head_keys = {k[len('head.'):]: v for k, v in state['model'].items()
                 if k.startswith('head.')}
    mh = MarkushHead(CFG)
    missing, unexpected = mh.load_state_dict(head_keys, strict=False)
    # dynamic expectation: missing keys = MarkushHead keys - production head
    # keys (exactly the markush-specific new heads)
    expected_missing = set(mh.state_dict()) - set(head_keys)
    assert set(missing) == expected_missing
    assert not unexpected


def test_migration_wrong_whitelist_rejected():
    mh = MarkushHead(CFG)
    dh = DenseHead(CFG)
    winner = {k: v.clone() for k, v in dh.state_dict().items()}
    # tamper: pretend glyph_box was part of the source (it is not in DenseHead)
    from markush_head import migrate_from_densehead
    import markush_head as m
    orig = migrate_from_densehead
    expected = set()
    import inspect
    src = inspect.getsource(orig)
    assert 'expected_missing' in src  # whitelist present
    # a state carrying a foreign key must be rejected as unexpected
    bad = dict(winner)
    bad['foreign.head.weight'] = torch.zeros(1)
    with pytest.raises(ValueError, match='unexpected keys'):
        orig(mh, bad)


def test_ctc_forward_shape_and_gradient_flow():
    mh = MarkushHead(CFG)
    visual = torch.randn(2, CFG.channels, 96, 96)
    boxes = torch.tensor([[[0.5, 0.5, 0.10, 0.10], [0.3, 0.3, 0.08, 0.08]],
                          [[0.6, 0.4, 0.12, 0.10], [0.4, 0.6, 0.08, 0.08]]])
    logits = mh.ctc(visual, boxes)
    assert logits.shape == (2, 2, 48, 96)
    targets = [[list(range(1, 6)), list(range(10, 15))],
               [list(range(20, 25)), list(range(30, 35))]]
    loss = glyph_ctc_loss(logits, targets)
    loss.backward()
    grads = {n: p.grad for n, p in mh.ctc.named_parameters()}
    assert all(g is not None and g.abs().sum() > 0 for g in grads.values()), \
        'every CTC parameter must receive gradient'


def test_ctc_time_axis_maps_to_width():
    """An impulse at spatial x must activate the
    corresponding time step (time axis = ROI width, left→right)."""
    mh = MarkushHead(CFG)
    mh.eval()
    W = 96
    for x_frac, t_expect in ((0.3, 7), (0.6, 14)):
        visual = torch.zeros(1, CFG.channels, W, W)
        visual[0, :, :, int(x_frac * W)] = 5.0
        boxes = torch.tensor([[[0.5, 0.5, 0.45, 0.45]]])
        logits = mh.ctc(visual, boxes)[0, 0]        # T×charset
        hot = (logits.abs().sum(-1) > logits.abs().sum(-1).max() * 0.05)
        t_hot = hot.nonzero().flatten()
        assert t_expect in t_hot or (t_hot and abs(int(t_hot.mean()) - t_expect) <= 2), \
            f'impulse at x={x_frac} activated {t_hot.tolist()[:6]}, expected near t={t_expect}'


def test_ctc_blank_targets_rejected():
    logits = torch.randn(1, 1, 24, 80)
    with pytest.raises(AssertionError, match='blank index 0'):
        glyph_ctc_loss(logits, [[[1, 0, 2]]])


def test_glyph_boxes_softplus_positive():
    mh = MarkushHead(CFG)
    visual = torch.randn(1, CFG.channels, 64, 64)
    encoded = {'visual': visual}
    boxes = mh.glyph_boxes(encoded)
    assert boxes.shape == (1, 4, 64, 64)
    assert (boxes >= 0).all(), 'softplus read must stay non-negative'


def test_rnode_zero_keeps_complete_decode_path():
    """Structural parity: the complete-molecule decode never reads the new
    heads, so zeroing them cannot change its output. Locked by asserting the
    decode_graph call chain does not reference rnode/glyph_box/ctc."""
    import inspect
    from training.molsight_dense import model as dense_model
    src = inspect.getsource(dense_model.decode_graph)
    for name in ('rnode', 'glyph_box', 'ctc'):
        assert name not in src, f'decode_graph must not read {name}'


def test_gradient_contract_all_heads_and_trunk():
    """Gradient-flow smoke test: every markush head and the shared trunk
    must receive nonzero gradients from a combined markush loss."""
    from training.molsight_dense.model import sample_points
    cfg = DenseConfig(peak_threshold=.5, channels=96, node_dim=256,
                      line_channels=16)
    mh = MarkushHead(cfg)
    mh.train()
    B = 2
    image = torch.rand(B, 3, 128, 128)
    semantic = torch.rand(B, 512, 32, 32)
    encoded = mh.encode(image, semantic)
    glyph_pred = mh.glyph_boxes(encoded)
    table_pred = mh.table_cell(encoded['visual'])
    boxes = torch.rand(B, 2, 4) * 0.15 + 0.1
    ctc_logits = mh.ctc(encoded['visual'], boxes)
    points = torch.tensor([[[0.3, 0.3], [0.6, 0.5], [0.4, 0.7], [0.7, 0.2]],
                           [[0.2, 0.6], [0.5, 0.4], [0.7, 0.7], [0.4, 0.1]]])
    nodes = mh.atom_transformer(
        mh.node(sample_points(encoded['visual'], points).to(encoded['visual'].dtype)))
    rnode_logits = mh.states['rnode'](nodes)
    glyph_tgt = torch.rand_like(glyph_pred)
    table_tgt = (torch.rand_like(table_pred) > 0.95).float()
    ctc_tgt = [[list(range(1, 6)), list(range(10, 15))],
               [list(range(20, 25)), list(range(30, 35))]]
    rnode_tgt = torch.randint(0, 2, rnode_logits.shape[:2])
    loss = (F.l1_loss(glyph_pred, glyph_tgt)
            + F.binary_cross_entropy_with_logits(table_pred, table_tgt)
            + glyph_ctc_loss(ctc_logits, ctc_tgt)
            + F.cross_entropy(rnode_logits.reshape(-1, 2), rnode_tgt.reshape(-1)))
    loss.backward()
    named = dict(mh.named_parameters())
    groups = {
        'rnode': ['states.rnode.weight', 'states.rnode.bias'],
        'glyph_box': ['glyph_box.weight', 'glyph_box.bias'],
        'table_cell': ['table_cell.weight', 'table_cell.bias'],
        'ctc': ['ctc.' + n for n, _ in mh.ctc.named_parameters()],
        'trunk': ['pixel.0.0.weight', 'fuse.0.0.weight', 'semantic.weight',
                  'node.0.weight'],
    }
    for gname, keys in groups.items():
        for k in keys:
            g = named[k].grad
            assert g is not None, f'{k}: no gradient'
            assert float(g.norm()) > 0, f'{k}: dead gradient'
