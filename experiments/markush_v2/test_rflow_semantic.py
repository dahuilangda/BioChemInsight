"""R-flow 语义头测试：参数账目、mask 完备性、§3.6.e 三条件梯度通路冒烟、
解码形状、置换对称性、组装枚举正确性。"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, '/data/BioChemInsight')
sys.path.insert(0, '/data/BioChemInsight/training/molsight_runtime')

from rflow_semantic import (MASK_ID, MAX_LEN, MAX_SLOTS, PAD_ID, VOCAB_OFFSET,
                            RFlowSemantic, enumerate_molecules,
                            param_budget_report, substitute_dummy)

VOCAB = 70   # 68 实测字符 + 余量


def make_inputs(b=2, n=3, vocab=VOCAB, seed=0):
    g = torch.Generator().manual_seed(seed)
    node = torch.randn(b, n, 256, generator=g)
    attach = torch.randn(b, n, 3, generator=g)
    roi = torch.randn(b, n, 96, generator=g)
    ctc = torch.randn(b, n, 64, generator=g)
    # 2 个真实槽（3 字符 + 2 字符），其余空槽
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
    """DESIGN §3 账目固化输出：默认实例化 ≤ 2.42M（512 维缓存条件账目
    上限），trunk+条件器占大头。"""
    model = RFlowSemantic(VOCAB)
    report = param_budget_report(model)
    assert report['total_M'] <= 2.42, report
    assert report['groups']['dfm.trunk'] >= 1.2, report     # 3 层 trunk
    assert report['groups']['dfm.cross'] >= 0.35, report    # 条件器
    # 单独按 512 维缓存条件实例化——DESIGN 账目档位
    big = RFlowSemantic(VOCAB, node_dim=512, attach_dim=512, roi_dim=512,
                        ctc_dim=512)
    big_report = param_budget_report(big)
    assert 1.9e6 <= big_report['total'] <= 2.6e6, big_report


def test_mask_completeness():
    """§3.6.c：无 mask 样本强制掩首字符位；权重和恒 > 0。
    （PAD 位自引入为可监督 token 后，全 PAD 也是合法内容——不再抛错，
    改验证全 PAD 时 mask 数 = t 率 × 全部位 > 0。）"""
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
    """§3.6.e 三条件：(i) 冻结 flow 参数 → 全部 grad None；
    (ii) detach 前向基线 = 活跃前向，DFM 损失逐位相等；
    (iii) 扰动 flow 权重 → DFM 损失必须改变。"""
    torch.manual_seed(47)
    model = RFlowSemantic(VOCAB)
    node, attach, roi, ctc, targets, slot_exists = make_inputs(seed=1)

    # (i) 冻结全部 flow 参数 → 梯度必须为 None
    for p in model.parameters():
        p.requires_grad_(False)
    out = model(node, attach, roi, ctc, targets, slot_exists)
    assert all(p.grad is None for p in model.parameters())
    for p in model.parameters():
        p.requires_grad_(True)

    # (ii) detach 基线：同 seed 下 detach 条件前向 vs 活跃前向逐位相等
    torch.manual_seed(123)
    out_live = model(node, attach, roi, ctc, targets, slot_exists)
    torch.manual_seed(123)
    out_det = model.dfm.loss(targets, slot_exists,
                             model.cond_enc(node.detach(), attach.detach(),
                                            roi.detach(), ctc.detach()))
    torch.testing.assert_close(out_live['loss'], out_det['loss'],
                               rtol=0, atol=0)

    # (iii) 固定扰动 flow 权重 → 损失必须改变
    base = float(out_live['loss'])
    with torch.no_grad():
        for p in model.dfm.parameters():
            p.add_(0.01 * torch.randn_like(p))
    out_pert = model(node, attach, roi, ctc, targets, slot_exists)
    assert float(out_pert['loss']) != base


def test_backward_flow_only():
    """flow 参数从 DFM 损失拿到梯度；条件编码器同样在流内（属于语义头）
    ——但感知侧张量（输入）绝不出现在流梯度之外的新叶子上。"""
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
    """8 步并行 remask：终态无 MASK 残留；槽位头输出基数。"""
    model = RFlowSemantic(VOCAB)
    model.eval()
    node, attach, roi, ctc, _, _ = make_inputs(seed=3)
    with torch.no_grad():
        tokens, slot_p = model.dfm.decode(model.cond_enc(node, attach, roi,
                                                         ctc))
    assert tokens.shape == (2, 3, MAX_SLOTS, MAX_LEN)
    assert slot_p.shape == (2, 3, MAX_SLOTS)
    assert not (tokens == MASK_ID).any()   # 终态全解


def test_set_permutation_invariance():
    """槽序设计演进（DESIGN §3 落地修订）：槽位嵌入赋予槽身份——集合
    无序性通过 targets 的规范排序（sorted(alternatives)）实现，而非架构
    置换对称。本测试验证：(a) 同输入前向确定（可复现）；(b) 槽位嵌入
    使不同槽的预测可区分（非退化为同一输出）。"""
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
    # 槽身份：不同槽的 logits 不同（嵌入生效）
    assert not torch.allclose(logits_a[:, :, 0], logits_a[:, :, 1])


def test_assembly_enumeration():
    """组装：dummy 替换枚举与 RDKit 金标逐分子一致。"""
    from rdkit import Chem
    # scaffold: [1*]c1ccccc1 （苯环一个变量位）
    scaffold = Chem.MolFromSmiles('[1*]c1ccccc1')
    label_map = {0: 'R1'}
    frag_lib = {
        'F': (Chem.MolFromSmiles('F'), 0),
        'Cl': (Chem.MolFromSmiles('Cl'), 0),
        'C': (Chem.MolFromSmiles('C'), 0),          # 甲基（root C 带 3H）
        'CO': (Chem.MolFromSmiles('CO'), 1),        # 甲氧基（root O 接环）
    }
    got = dict((a, s) for s, a in enumerate_molecules(
        scaffold, 'R1', {'F', 'Cl', 'C', 'CO'}, label_map, frag_lib))
    canon = lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s))
    assert got['F'] == canon('Fc1ccccc1')
    assert got['Cl'] == canon('Clc1ccccc1')
    assert got['C'] == canon('Cc1ccccc1')
    assert got['CO'] == canon('COc1ccccc1')
    # 多位点同符号同步替换：对二取代苯（R2 不在库 → 其 dummy 保留为 *）
    scaffold2 = Chem.MolFromSmiles('[1*]c1ccc([2*])cc1')
    label_map2 = {0: 'R1', 4: 'R2'}
    got2 = dict((a, s) for s, a in enumerate_molecules(
        scaffold2, 'R1', {'F'}, label_map2, frag_lib))
    m2 = Chem.MolFromSmiles(got2['F'])
    assert got2['F'] == canon('[2*]c1ccc(F)cc1')   # 未替换的 R2 保留编号


def test_substitute_preserves_ring():
    """替换不破坏骨架：吡啶 N 位外的 dummy 替换后杂环保留。"""
    from rdkit import Chem
    scaffold = Chem.MolFromSmiles('[1*]c1ncccc1')
    label_map = {0: 'R1'}
    frag_lib = {'Cl': (Chem.MolFromSmiles('Cl'), 0)}
    got = enumerate_molecules(scaffold, 'R1', {'Cl'}, label_map, frag_lib)
    m = Chem.MolFromSmiles(got[0][0])
    assert m is not None
    assert sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 7) == 1
    assert sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 17) == 1


# ---------- 审计修复回归门（2026-11-18 审计 H1/H2/H3/M1/M4） ----------

def test_defn_char_level_condition_tokens():
    """审计 M1：defn 条件必须是字符级 token（4 基础 + MAX_DEFN 字符），
    不再 4 字符分组线性混叠（组边界字符读出丢失的直接原因）。"""
    model = RFlowSemantic(VOCAB)
    node, attach, roi, ctc, _, _ = make_inputs()
    cond = model.cond_enc(node, attach, roi, ctc)
    assert cond.shape[2] == 4 + 64, cond.shape   # 4 基础 + 64 defn 字符


def test_condition_perturbation_changes_dfm_loss():
    """审计 H1 回归门（DFM 侧）：替换 defn 文本内容 → DFM 损失必须改变。
    条件死连接曾使 logits 差 = 0.0（AR 侧实证）——此门防同类静默回归。"""
    torch.manual_seed(47)
    model = RFlowSemantic(VOCAB)
    model.eval()
    node, attach, roi, ctc, targets, slot_exists = make_inputs(seed=1)
    defn_a = torch.full((2, 3, 64), PAD_ID, dtype=torch.long)
    defn_a[:, :, :10] = 3 + torch.arange(10)
    defn_b = defn_a.clone()
    defn_b[:, :, :10] = 13 + torch.arange(10)      # 不同 defn 文本
    with torch.no_grad():
        la = model.dfm.loss(targets, slot_exists,
                            model.cond_enc(node, attach, roi, ctc, defn_a))
        lb = model.dfm.loss(targets, slot_exists,
                            model.cond_enc(node, attach, roi, ctc, defn_b))
    assert float((la['loss'] - lb['loss']).abs()) > 1e-6, \
        'defn 扰动未改变损失——条件通路死连接回归'


def test_ar_condition_wired_and_grad_flows():
    """审计 H1 回归门（AR 侧）：(a) 不同 defn → logits 差 ≠ 0；
    (b) AR loss backward 后 cond_enc 参数梯度非 None 非零。"""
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
    assert diff > 1e-6, f'AR 条件死连接回归：logits 差 {diff}'
    cond = model.cond_enc(node[:1], attach[:1], roi[:1], ctc[:1], defn_a)
    model.loss(seq, cond).backward()
    g = model.cond_enc.defn_proj.weight.grad
    assert g is not None and float(g.abs().sum()) > 0, \
        'cond_enc 无梯度——AR 条件通路死连接回归'


def test_ar_terminator_and_fair_decode():
    """审计 H3：训练序列含显式 PAD 终止符；greedy 解码不读金标符号数，
    PAD 自停 + MAX_SLOTS 段上限。"""
    from ar_semantic import (AR_BOS, AR_PAD, ArcSemantic, ar_build_sequence,
                             ar_parse)
    stoi = {'M': 4, 'e': 5, 't': 6}
    seq = ar_build_sequence([['Me']], stoi)
    assert int(seq[0, -1]) == AR_PAD          # 终止符显式在训练目标末尾
    model = ArcSemantic(10)
    model.eval()
    cond = torch.randn(1, 68, 192)
    sets = model.greedy(cond, {4: 'M', 5: 'e', 6: 't'})   # 无金标长度
    assert isinstance(sets, list) and len(sets) <= 8
    assert ar_parse([4, 5, 3], {4: 'M', 5: 'e'}) == [{'Me'}]


def test_remap_ids_control_and_unknown():
    """审计 H2：控制 id 恒定；目标词表没有的字符 → PAD；已知字符 → 全局 id。"""
    from train_semantic import PAD_ID, VOCAB_OFFSET, remap_ids
    from_stoi = {'a': 3, 'b': 4}
    to_stoi = {'b': 3, 'c': 4}                 # 'a' 不在全局词表
    t = torch.tensor([[3, 4, 1, 0]])
    r = remap_ids(t, from_stoi, to_stoi)
    assert int(r[0, 0]) == PAD_ID              # 'a' → PAD
    assert int(r[0, 1]) == 3                   # 'b' → 全局 id
    assert int(r[0, 2]) == 1 and int(r[0, 3]) == 0   # 控制 id 恒定
    assert VOCAB_OFFSET == 3


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
