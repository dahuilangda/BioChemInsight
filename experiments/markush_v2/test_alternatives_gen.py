"""替代集生成器与语义语料管线测试：化学有效性、确定性、分布、
DFM 训练目标构造端到端（监督格式 → MaskedCoreDFM.loss 真实消费）。"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, '/data/BioChemInsight')
sys.path.insert(0, '/data/BioChemInsight/training/molsight_runtime')

from alternatives_gen import (FAMILIES, assign_alternatives,
                              attach_context, fragment_library)
from rdkit import Chem


def test_alternatives_chemically_valid():
    """每条替代经 RDKit 替换+清洗验证——软断言在这里，硬保证在生成器。"""
    rng = np.random.default_rng(0)
    alts = assign_alternatives('[1*]c1ccccc1', {'0': 'R1'}, rng)
    assert alts is not None and 'R1' in alts
    assert 2 <= len(alts['R1']) <= 5
    # 组装级复核：每条替代替换后可清洗
    mol = Chem.MolFromSmiles('[1*]c1ccccc1')
    lib = fragment_library(alts['R1'])
    from rflow_semantic import substitute_dummy
    for alt in alts['R1']:
        frag, attach = lib[alt]
        m = substitute_dummy(mol, 0, frag, attach).GetMol()
        Chem.SanitizeMol(m)   # 失败即抛


def test_attach_context_routing():
    """芳香 C / N / O 附着位路由到不同族。"""
    mol = Chem.MolFromSmiles('[1*]c1ccccc1')
    assert attach_context(mol, 0) == 'aromatic_C'
    mol_n = Chem.MolFromSmiles('CN[1*]') if Chem.MolFromSmiles('CN[1*]') else None
    if mol_n:
        # 找 dummy 索引
        di = [a.GetIdx() for a in mol_n.GetAtoms() if a.GetAtomicNum() == 0][0]
        assert attach_context(mol_n, di) == 'N'
    mol_o = Chem.MolFromSmiles('CO[1*]')
    di = [a.GetIdx() for a in mol_o.GetAtoms() if a.GetAtomicNum() == 0][0]
    assert attach_context(mol_o, di) == 'O'


def test_symbol_family_diversity():
    """同 scaffold 多符号 → 不同族（去重），同符号多位点共享一个集合。
    labels 键 = mol 实际 dummy 索引（多组分 mol 的索引不连续）。"""
    smiles = '[1*]c1ccccc1.[2*]c1ccccc1.[3*]c1ccccc1'
    mol = Chem.MolFromSmiles(smiles)
    dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    assert len(dummies) == 3
    labels = {str(i): f'R{k}' for k, i in enumerate(dummies)}
    rng = np.random.default_rng(1)
    alts = assign_alternatives(smiles, labels, rng)
    assert alts is not None and len(alts) == 3, alts
    fam_of = {}
    for sym, members in alts.items():
        for fname, members_f in FAMILIES.items():
            if set(members) <= set(members_f):
                assert fname not in fam_of.values(), \
                    f'族 {fname} 被两个符号共享: {fam_of}'
                fam_of[sym] = fname
                break


def test_determinism():
    """同 seed 同结果（语料可复现）。"""
    a = assign_alternatives('[1*]c1ccccc1', {'0': 'R1'},
                            np.random.default_rng(42))
    b = assign_alternatives('[1*]c1ccccc1', {'0': 'R1'},
                            np.random.default_rng(42))
    assert a == b


def test_dfm_target_construction():
    """监督格式 → DFM 训练步：token 化替代串 → 槽位目标 → loss 非零。"""
    from rflow_semantic import (MAX_LEN, MAX_SLOTS, PAD_ID, RFlowSemantic)
    rng = np.random.default_rng(3)
    alts = assign_alternatives('[1*]c1ccccc1', {'0': 'R1'}, rng)
    chars = sorted({ch for m in alts['R1'] for ch in m})
    stoi = {c: 3 + i for i, c in enumerate(chars)}
    # 单符号 batch=1：槽 = 替代串
    targets = torch.full((1, 1, MAX_SLOTS, MAX_LEN), PAD_ID, dtype=torch.long)
    slot_exists = torch.zeros(1, 1, MAX_SLOTS)
    for ki, alt in enumerate(sorted(alts['R1'])):
        slot_exists[0, 0, ki] = 1
        for li, ch in enumerate(alt):
            targets[0, 0, ki, li] = stoi[ch]
    model = RFlowSemantic(len(chars))
    node = torch.randn(1, 1, 256)
    attach = torch.randn(1, 1, 3)
    roi = torch.randn(1, 1, 96)
    ctc = torch.randn(1, 1, 64)
    out = model(node, attach, roi, ctc, targets, slot_exists)
    assert float(out['loss'].detach()) > 0
    assert out['n_masked'] >= 1
    out['loss'].backward()   # 梯度全通（监督格式真实可训练）


def test_semantic_corpus_records():
    """语料记录契约：alternatives 落盘 + table_cells + core_smiles + 渲染。"""
    root = Path('/home/dahuilangda/molsight_work/molsight_dense_v1')
    report = root / 'markush_render_v5' / 'generation_report.json'
    if not report.exists():
        pytest.skip('v5 语料尚未构建完成')
    recs = json.load(open(report))['records']
    assert len(recs) > 1000
    for rec in recs[:20]:
        assert rec['alternatives'], '缺失替代集'
        assert rec['table_cells'], '缺失定义表 cell'
        for sym, alts in rec['alternatives'].items():
            assert 2 <= len(alts) <= 5, f'{sym}: {alts}'
            assert sym in {c['symbol'] for c in rec['table_cells']}
        assert Chem.MolFromSmiles(rec['core_smiles']) is not None
        assert Path(rec['file_path']).exists()


import json  # noqa: E402


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
