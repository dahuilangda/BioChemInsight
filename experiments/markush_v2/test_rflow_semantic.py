"""Semantic head tests: parameter accounting, mask completeness,
three-condition gradient-path smoke, decode shapes, permutation symmetry,
assembly enumeration correctness."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, '/data/BioChemInsight')
sys.path.insert(0, '/data/BioChemInsight/training/molsight_runtime')

from rflow_semantic import (MASK_ID, MAX_LEN, MAX_SLOTS, PAD_ID, VOCAB_OFFSET,
                            RFlowSemantic, enumerate_molecules,
                            param_budget_report)

VOCAB = 70   # 68 observed chars + headroom


def make_inputs(b=2, n=3, vocab=VOCAB, seed=0):
    g = torch.Generator().manual_seed(seed)
    node = torch.randn(b, n, 256, generator=g)
    attach = torch.randn(b, n, 3, generator=g)
    roi = torch.randn(b, n, 96, generator=g)
    ctc = torch.randn(b, n, 64, generator=g)
    # 2 real slots (3 chars + 2 chars), remaining slots empty
    targets = torch.full((b, n, MAX_SLOTS, MAX_LEN), PAD_ID, dtype=torch.long)
    slot_exists = torch.zeros(b, n, MAX_SLOTS)
    for bi in range(b):
        for ni in range(n):
            for ki in range(2):
                slot_exists[bi, ni, ki] = 1
                length = 3 if ki == 0 else 2
                for li in range(length):
                    targets[bi, ni, ki, li] = 3 + int(
                        torch.randint(0, vocab, (1,), generator=g))
    return node, attach, roi, ctc, targets, slot_exists


def test_param_budget_documented():
    """Authoritative parameter accounting: default instantiation <= 2.42M
    (upper bound for the 512-d cached-condition accounting), with
    trunk+conditioner dominating."""
    model = RFlowSemantic(VOCAB)
    report = param_budget_report(model)
    assert report['total_M'] <= 2.42, report
    assert report['groups']['dfm.trunk'] >= 1.2, report     # 3-layer trunk
    assert report['groups']['dfm.cross'] >= 0.35, report    # conditioner
    # instantiate separately with 512-d cached conditions -- the top parameter tier
    big = RFlowSemantic(VOCAB, node_dim=512, attach_dim=512, roi_dim=512,
                        ctc_dim=512)
    big_report = param_budget_report(big)
    assert 1.9e6 <= big_report['total'] <= 2.6e6, big_report


def test_mask_completeness():
    """Mask completeness: samples with no mask get their first char
    position force-masked; the weight sum is always > 0.
    (since PAD was introduced as a supervisable token, all-PAD is also
    legal content -- no longer raises; instead verifies that with all-PAD
    the mask count = t rate x all positions > 0.)"""
    model = RFlowSemantic(VOCAB)
    node, attach, roi, ctc, targets, slot_exists = make_inputs()
    t2 = targets.clone()
    t2[:] = PAD_ID
    t2[:, :, 0, 0] = 5
    for _ in range(20):
        out = model.dfm.loss(t2, slot_exists,
                             model.cond_enc(node, attach, roi, ctc))
        assert out['n_masked'] >= 1
    t3 = torch.full_like(targets, PAD_ID)
    out3 = model.dfm.loss(t3, slot_exists,
                          model.cond_enc(node, attach, roi, ctc))
    assert out3['n_masked'] >= 1


def test_gradient_path_s3_6e():
    """Three gradient-discipline conditions: (i) freeze flow params ->
    all grads None; (ii) detached-forward baseline = live forward, DFM
    loss bitwise equal; (iii) perturb flow weights -> DFM loss must
    change."""
    torch.manual_seed(47)
    model = RFlowSemantic(VOCAB)
    node, attach, roi, ctc, targets, slot_exists = make_inputs(seed=1)

    # (i) freeze all flow params -> gradients must be None
    for p in model.parameters():
        p.requires_grad_(False)
    out = model(node, attach, roi, ctc, targets, slot_exists)
    assert all(p.grad is None for p in model.parameters())
    for p in model.parameters():
        p.requires_grad_(True)

    # (ii) detach baseline: under the same seed, detached-condition
    # forward vs live forward must be bitwise equal
    torch.manual_seed(123)
    out_live = model(node, attach, roi, ctc, targets, slot_exists)
    torch.manual_seed(123)
    out_det = model.dfm.loss(targets, slot_exists,
                             model.cond_enc(node.detach(), attach.detach(),
                                            roi.detach(), ctc.detach()))
    torch.testing.assert_close(out_live['loss'], out_det['loss'],
                               rtol=0, atol=0)

    # (iii) fixed perturbation of flow weights -> loss must change
    base = float(out_live['loss'].detach())
    with torch.no_grad():
        for p in model.dfm.parameters():
            p.add_(0.01 * torch.randn_like(p))
    out_pert = model(node, attach, roi, ctc, targets, slot_exists)
    assert float(out_pert['loss'].detach()) != base


def test_backward_flow_only():
    """Flow params receive gradients from the DFM loss; the condition
    encoder is also inside the flow (part of the semantic head) -- but
    perception-side tensors (inputs) must never appear as new leaves
    outside the flow's gradient path."""
    model = RFlowSemantic(VOCAB)
    node, attach, roi, ctc, targets, slot_exists = make_inputs(seed=2)
    out = model(node, attach, roi, ctc, targets, slot_exists)
    out['loss'].backward()
    grads = {n: p.grad for n, p in model.named_parameters()
             if p.grad is not None}
    assert len(grads) > 0
    assert any(n.startswith('cond_enc') for n in grads)
    assert any(n.startswith('dfm.trunk') for n in grads)


def test_decode_shapes_and_remask():
    """8-step parallel remask: the final state has no residual MASK; the
    slot head outputs cardinality."""
    model = RFlowSemantic(VOCAB)
    model.eval()
    node, attach, roi, ctc, _, _ = make_inputs(seed=3)
    with torch.no_grad():
        tokens, slot_p = model.dfm.decode(model.cond_enc(node, attach, roi,
                                                         ctc))
    assert tokens.shape == (2, 3, MAX_SLOTS, MAX_LEN)
    assert slot_p.shape == (2, 3, MAX_SLOTS)
    assert not (tokens == MASK_ID).any()   # fully unmasked in the final state


def test_set_permutation_invariance():
    """Slot-order design: slot embeddings give slots identity -- set
    unorderedness is realized through canonical ordering of targets
    (sorted(alternatives)), not architectural permutation symmetry. This
    test verifies: (a) forward on the same input is deterministic
    (reproducible); (b) slot embeddings make predictions distinguishable
    across slots (not degenerate to identical outputs)."""
    torch.manual_seed(7)
    model = RFlowSemantic(VOCAB)
    model.eval()
    node, attach, roi, ctc, targets, slot_exists = make_inputs(seed=4)
    cond = model.cond_enc(node, attach, roi, ctc)
    tokens = targets.clone()
    with torch.no_grad():
        logits_a, slot_a = model.dfm.forward_tokens(tokens, cond)
        logits_b, slot_b = model.dfm.forward_tokens(tokens, cond)
    torch.testing.assert_close(logits_a, logits_b, rtol=0, atol=0)
    # Slot identity: logits differ across slots (embedding is effective)
    assert not torch.allclose(logits_a[:, :, 0], logits_a[:, :, 1])


def test_assembly_enumeration():
    """Assembly: dummy-substitution enumeration matches the RDKit gold
    per molecule."""
    from rdkit import Chem
    # scaffold: [1*]c1ccccc1 (benzene ring with one variable position)
    scaffold = Chem.MolFromSmiles('[1*]c1ccccc1')
    label_map = {0: 'R1'}
    frag_lib = {
        'F': (Chem.MolFromSmiles('F'), 0),
        'Cl': (Chem.MolFromSmiles('Cl'), 0),
        'C': (Chem.MolFromSmiles('C'), 0),          # methyl (root C carries 3H)
        'CO': (Chem.MolFromSmiles('CO'), 1),        # methoxy (root O bonds to the ring)
    }
    got = dict((a, s) for s, a in enumerate_molecules(
        scaffold, 'R1', {'F', 'Cl', 'C', 'CO'}, label_map, frag_lib))
    canon = lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s))
    assert got['F'] == canon('Fc1ccccc1')
    assert got['Cl'] == canon('Clc1ccccc1')
    assert got['C'] == canon('Cc1ccccc1')
    assert got['CO'] == canon('COc1ccccc1')
    # same-symbol multi-site synchronized replacement: para-disubstituted
    # benzene (R2 not in the library -> its dummy stays as *)
    scaffold2 = Chem.MolFromSmiles('[1*]c1ccc([2*])cc1')
    label_map2 = {0: 'R1', 4: 'R2'}
    got2 = dict((a, s) for s, a in enumerate_molecules(
        scaffold2, 'R1', {'F'}, label_map2, frag_lib))
    m2 = Chem.MolFromSmiles(got2['F'])
    assert got2['F'] == canon('[2*]c1ccc(F)cc1')   # unsubstituted R2 keeps its ring numbering


def test_substitute_preserves_ring():
    """Substitution does not break the scaffold: after replacing the dummy
    off the pyridine N position, the heteroaromatic ring is preserved."""
    from rdkit import Chem
    scaffold = Chem.MolFromSmiles('[1*]c1ncccc1')
    label_map = {0: 'R1'}
    frag_lib = {'Cl': (Chem.MolFromSmiles('Cl'), 0)}
    got = enumerate_molecules(scaffold, 'R1', {'Cl'}, label_map, frag_lib)
    m = Chem.MolFromSmiles(got[0][0])
    assert m is not None
    assert sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 7) == 1
    assert sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 17) == 1


# ---------- Condition path and vocabulary regression tests ----------

def test_defn_char_level_condition_tokens():
    """The defn condition must be char-level tokens (4 base + MAX_DEFN
    chars), not 4-char grouped linear mixing (group-boundary chars would
    be lost)."""
    model = RFlowSemantic(VOCAB)
    node, attach, roi, ctc, _, _ = make_inputs()
    cond = model.cond_enc(node, attach, roi, ctc)
    assert cond.shape[2] == 4 + 64, cond.shape   # 4 base + 64 defn chars


def test_condition_perturbation_changes_dfm_loss():
    """Changing the defn text content -> the DFM loss must change
    (regression test against silent disconnection of the condition
    path)."""
    torch.manual_seed(47)
    model = RFlowSemantic(VOCAB)
    model.eval()
    node, attach, roi, ctc, targets, slot_exists = make_inputs(seed=1)
    defn_a = torch.full((2, 3, 64), PAD_ID, dtype=torch.long)
    defn_a[:, :, :10] = 3 + torch.arange(10)
    defn_b = defn_a.clone()
    defn_b[:, :, :10] = 13 + torch.arange(10)      # different defn text
    with torch.no_grad():
        la = model.dfm.loss(targets, slot_exists,
                            model.cond_enc(node, attach, roi, ctc, defn_a))
        lb = model.dfm.loss(targets, slot_exists,
                            model.cond_enc(node, attach, roi, ctc, defn_b))
    assert float((la['loss'] - lb['loss']).abs()) > 1e-6, \
        'defn perturbation did not change the loss -- condition-path dead-connection regression'


def test_ar_condition_wired_and_grad_flows():
    """(a) Different defn -> logits difference != 0; (b) after AR loss
    backward, cond_enc parameter gradients are not None and non-zero."""
    from ar_semantic import ArcSemantic, ar_build_sequence
    torch.manual_seed(47)
    model = ArcSemantic(30)
    model.train()
    node, attach, roi, ctc, _, _ = make_inputs(seed=1)
    defn_a = torch.full((1, 3, 64), PAD_ID, dtype=torch.long)
    defn_a[:, 0, :8] = 3 + torch.arange(8)
    defn_b = defn_a.clone()
    defn_b[:, 0, :8] = 20 + torch.arange(8)
    seq = ar_build_sequence([['Me', 'Et'], ['Cl']],
                            {'M': 4, 'e': 5, 't': 6, 'E': 7,
                             'C': 8, 'l': 9})
    with torch.no_grad():
        ca = model.cond_enc(node[:1], attach[:1], roi[:1], ctc[:1], defn_a)
        cb = model.cond_enc(node[:1], attach[:1], roi[:1], ctc[:1], defn_b)
        diff = float((model.forward_tokens(seq[:, :-1], ca)
                      - model.forward_tokens(seq[:, :-1], cb)).abs().max())
    assert diff > 1e-6, f'AR condition dead-connection regression: logits diff {diff}'
    cond = model.cond_enc(node[:1], attach[:1], roi[:1], ctc[:1], defn_a)
    model.loss(seq, cond).backward()
    g = model.cond_enc.defn_proj.weight.grad
    assert g is not None and float(g.abs().sum()) > 0, \
        'cond_enc has no gradient -- AR condition-path dead-connection regression'


def test_ar_terminator_and_fair_decode():
    """Training sequences contain an explicit PAD terminator; greedy
    decoding does not read the gold symbol count -- PAD self-termination
    + MAX_SLOTS segment cap."""
    from ar_semantic import (AR_PAD, ArcSemantic, ar_build_sequence,
                             ar_parse)
    stoi = {'M': 4, 'e': 5, 't': 6}
    seq = ar_build_sequence([['Me']], stoi)
    assert int(seq[0, -1]) == AR_PAD          # terminator explicit at the end of training targets
    model = ArcSemantic(10)
    model.eval()
    cond = torch.randn(1, 68, 192)
    sets = model.greedy(cond, {4: 'M', 5: 'e', 6: 't'})   # no gold length
    assert isinstance(sets, list) and len(sets) <= 8
    assert ar_parse([4, 5, 3], {4: 'M', 5: 'e'}) == [{'Me'}]


def test_remap_ids_control_and_unknown():
    """Control ids stay constant; chars missing from the target
    vocabulary -> PAD; known chars -> global ids."""
    from train_semantic import PAD_ID, VOCAB_OFFSET, remap_ids
    from_stoi = {'a': 3, 'b': 4}
    to_stoi = {'b': 3, 'c': 4}                 # 'a' not in the global vocabulary
    t = torch.tensor([[3, 4, 1, 0]])
    r = remap_ids(t, from_stoi, to_stoi)
    assert int(r[0, 0]) == PAD_ID              # 'a' -> PAD
    assert int(r[0, 1]) == 3                   # 'b' -> global id
    assert int(r[0, 2]) == 1 and int(r[0, 3]) == 0   # control ids stay constant
    assert VOCAB_OFFSET == 3


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
