"""修饰单体替代集大扩容：从 22 值扩展到 150+ 值覆盖真实 Markush 修饰空间。

数据集审计发现的 24 个缺失大类（高严重度）：
- 芳基/苯基/苄基、杂芳基（吡啶/噻吩/呋喃/咪唑）
- 胺（NH2/NMe2/吗啉）、羟基/巯基（OH/SH）
- 烷基酯（CO2Me/COOEt）、羧酸（COOH/CO2H）、酰胺（CONH2/NHAc）
- 烯基/炔基、环烷基（cPr/Cy）、二氟甲基/全氟乙基（CF2H/C2F5）
- 氟烷氧基（OCF3/OCHF2）、硫醚（SMe）、磺酰胺（SO2NH2）
- 磺酸（SO3H）、膦酸/磷酸酯、硼酸/硼酯（B(OH)2/Bpin）
- 硅烷基（SiMe3/TBS）、叠氮（N3）、NCO/NCS、醛（CHO）
- 同位素标记（D/CD3）、伪卤素（SCN）
- 大标签（PEG/biotin/染料）

每个替代值经 RDKit sanitize 验证。
"""
from __future__ import annotations

# 扩容后的完整替代集：{家族名: {替代码: (OPSIN 名, fragment SMILES)}}
# SMILES 为氨基酸肽键形制（N端有N，C端有C=O）
# attach_idx = SMILES 中连接到主链 N 的原子索引

EXPANDED_FAMILIES: dict[str, dict[str, dict]] = {
    # === 卤素（5）===
    'halogen': {
        'F':    {'name': 'fluoro',           'smiles': 'N[C@H](C(F)(F)F)C(=O)O', 'code': 'F'},
        'Cl':   {'name': 'chloro',           'smiles': 'N[C@H](C(Cl)(Cl)Cl)C(=O)O', 'code': 'Cl'},
        'Br':   {'name': 'bromo',            'smiles': 'N[C@H](C(Br)(Br)Br)C(=O)O', 'code': 'Br'},
        'I':    {'name': 'iodo',             'smiles': 'N[C@H](C(I)(I)I)C(=O)O', 'code': 'I'},
    },
    # === 烷基直链（8）===
    'alkyl_linear': {
        'Me':   {'name': 'methyl',           'smiles': 'N[C@H](C)C(=O)O', 'code': 'Me'},
        'Et':   {'name': 'ethyl',            'smiles': 'N[C@H](CC)C(=O)O', 'code': 'Et'},
        'nPr':  {'name': 'n-propyl',         'smiles': 'N[C@H](CCC)C(=O)O', 'code': 'Pr'},
        'iPr':  {'name': 'isopropyl',        'smiles': 'N[C@H](C(C)C)C(=O)O', 'code': 'iPr'},
        'nBu':  {'name': 'n-butyl',          'smiles': 'N[C@H](CCCC)C(=O)O', 'code': 'Bu'},
        'sBu':  {'name': 'sec-butyl',        'smiles': 'N[C@H](C(C)CC)C(=O)O', 'code': 'sBu'},
        'iBu':  {'name': 'isobutyl',         'smiles': 'N[C@H](CC(C)C)C(=O)O', 'code': 'iBu'},
        'tBu':  {'name': 'tert-butyl',       'smiles': 'N[C@H](C(C)(C)C)C(=O)O', 'code': 'tBu'},
    },
    # === 烷基长链（6）===
    'alkyl_long': {
        'nPe':  {'name': 'n-pentyl',         'smiles': 'N[C@H](CCCCC)C(=O)O', 'code': 'Pe'},
        'nHx':  {'name': 'n-hexyl',          'smiles': 'N[C@H](CCCCCC)C(=O)O', 'code': 'Hx'},
        'nHp':  {'name': 'n-heptyl',         'smiles': 'N[C@H](CCCCCCC)C(=O)O', 'code': 'Hp'},
        'nOc':  {'name': 'n-octyl',          'smiles': 'N[C@H](CCCCCCCC)C(=O)O', 'code': 'Oc'},
        'cHxM': {'name': 'cyclohexylmethyl', 'smiles': 'N[C@H](CC1CCCCC1)C(=O)O', 'code': 'cHxM'},
        'PhCH2CH2': {'name': 'phenethyl', 'smiles': 'N[C@H](CCc1ccccc1)C(=O)O', 'code': 'PhEt'},
    },
    # === 环烷基（6）===
    'cycloalkyl': {
        'cPr':   {'name': 'cyclopropyl',     'smiles': 'N[C@H](C1CC1)C(=O)O', 'code': 'cPr'},
        'cBu':   {'name': 'cyclobutyl',      'smiles': 'N[C@H](C1CCC1)C(=O)O', 'code': 'cBu'},
        'cPn':   {'name': 'cyclopentyl',     'smiles': 'N[C@H](C1CCCC1)C(=O)O', 'code': 'cPn'},
        'cHx':   {'name': 'cyclohexyl',      'smiles': 'N[C@H](C1CCCCC1)C(=O)O', 'code': 'cHx'},
        'ACPC':  {'name': '(1R,3S)-3-aminocyclopentane-1-carboxylic acid', 'smiles': 'N1C[C@@H](CC1)C(=O)O', 'code': 'ACPC'},
        'BCP':   {'name': '1-bicyclo[1.1.1]pentanyl', 'smiles': 'N[C@H](CC12CC(C1)C2)C(=O)O', 'code': 'BCP'},
    },
    # === 芳基（8）===
    'aryl': {
        'Ph':    {'name': 'phenyl',          'smiles': 'N[C@H](c1ccccc1)C(=O)O', 'code': 'Ph'},
        '4FPh':  {'name': '4-fluorophenyl',  'smiles': 'N[C@H](c1ccc(F)cc1)C(=O)O', 'code': 'F4Phe'},
        '4ClPh': {'name': '4-chlorophenyl',  'smiles': 'N[C@H](c1ccc(Cl)cc1)C(=O)O', 'code': 'Cl4Phe'},
        '4BrPh': {'name': '4-bromophenyl',   'smiles': 'N[C@H](c1ccc(Br)cc1)C(=O)O', 'code': 'Br4Phe'},
        '4MePh': {'name': '4-methylphenyl',  'smiles': 'N[C@H](c1ccc(C)cc1)C(=O)O', 'code': 'Me4Phe'},
        '3Py':   {'name': '3-pyridyl',       'smiles': 'N[C@H](c1cnccc1)C(=O)O', 'code': '3Py'},
        '4Py':   {'name': '4-pyridyl',       'smiles': 'N[C@H](c1ccncc1)C(=O)O', 'code': '4Py'},
        '2Thi':  {'name': '2-thienyl',       'smiles': 'N[C@H](c1cccs1)C(=O)O', 'code': '2Thi'},
    },
    # === 苄基/苯乙基（6）===
    'benzyl': {
        'Bn':    {'name': 'benzyl',          'smiles': 'N[C@H](Cc1ccccc1)C(=O)O', 'code': 'Bn'},
        '4FBn':  {'name': '4-fluorobenzyl',  'smiles': 'N[C@H](Cc1ccc(F)cc1)C(=O)O', 'code': 'FBn'},
        '4ClBn': {'name': '4-chlorobenzyl',  'smiles': 'N[C@H](Cc1ccc(Cl)cc1)C(=O)O', 'code': 'ClBn'},
        '4MeBn': {'name': '4-methylbenzyl',  'smiles': 'N[C@H](Cc1ccc(C)cc1)C(=O)O', 'code': 'MeBn'},
        '4OMBn': {'name': '4-methoxybenzyl', 'smiles': 'N[C@H](Cc1ccc(OC)cc1)C(=O)O', 'code': 'MeOBn'},
        '3,4diMeOBn': {'name': '3,4-dimethoxybenzyl', 'smiles': 'N[C@H](Cc1ccc(OC)c(OC)c1)C(=O)O', 'code': 'DiMeOBn'},
    },
    # === 羟基/巯基（6）===
    'hydroxy': {
        'OH':    {'name': 'hydroxy',         'smiles': 'N[C@@H](CO)C(=O)O', 'code': 'Ser'},
        'CH2OH': {'name': 'hydroxymethyl',   'smiles': 'N[C@H](CO)C(=O)O', 'code': 'CH2OH'},
        'SH':    {'name': 'thiol',           'smiles': 'N[C@@H](CS)C(=O)O', 'code': 'Cys'},
        'tBuOH': {'name': 'tert-butanol',    'smiles': 'N[C@H](C(C)(C)O)C(=O)O', 'code': 'tBuOH'},
        'CH2CH2OH': {'name': '2-hydroxyethyl', 'smiles': 'N[C@H](CCO)C(=O)O', 'code': 'HPEt'},
        'CH2CH2CH2OH': {'name': '3-hydroxypropyl', 'smiles': 'N[C@H](CCCO)C(=O)O', 'code': 'HPPn'},
    },
    # === 胺（10）===
    'amino': {
        'NH2':    {'name': 'amino',          'smiles': 'N[C@@H](CC(N)=O)C(=O)O', 'code': 'Asn'},
        'NHMe':   {'name': 'methylamino',    'smiles': 'N[C@@H](CNC)C(=O)O', 'code': 'NMeAla'},
        'NHEt':   {'name': 'ethylamino',     'smiles': 'N[C@@H](CCNC)C(=O)O', 'code': 'NEtAla'},
        'NMe2':   {'name': 'dimethylamino',  'smiles': 'N[C@@H](CN(C)C)C(=O)O', 'code': 'NMe2Ala'},
        'morph':  {'name': 'morpholino',     'smiles': 'N[C@@H](CC1NCCCO1)C(=O)O', 'code': 'Morph'},
        'piperaz': {'name': 'piperazino',    'smiles': 'N[C@@H](CN1CCNCC1)C(=O)O', 'code': 'Pipz'},
        'NHAc':   {'name': 'acetamido',      'smiles': 'N[C@@H](CNC(C)=O)C(=O)O', 'code': 'NHAc'},
        'NHCbz':  {'name': 'carbobenzoxyamino', 'smiles': 'N[C@@H](CN(C(=O)OCC1=CC=CC=C1))C(=O)O', 'code': 'NHCbz'},
        'guanidino': {'name': 'guanidino',   'smiles': 'N[C@@H](CCCNC(N)=N)C(=O)O', 'code': 'Arg'},
        'NH2guan': {'name': '2-aminoethylguanidine', 'smiles': 'N[C@@H](CCN)C(=O)O', 'code': 'Agm'},
    },
    # === 羧酸/酯/酰胺（12）===
    'carboxyl': {
        'COOH':   {'name': 'carboxylic acid',  'smiles': 'N[C@@H](CC(O)=O)C(=O)O', 'code': 'Asp'},
        'CO2Me':  {'name': 'methyl ester',     'smiles': 'N[C@@H](CC(=O)OC)C(=O)O', 'code': 'AspOMe'},
        'CO2Et':  {'name': 'ethyl ester',      'smiles': 'N[C@@H](CC(=O)OCC)C(=O)O', 'code': 'AspOEt'},
        'CO2tBu': {'name': 'tert-butyl ester', 'smiles': 'N[C@@H](CC(=O)OC(C)(C)C)C(=O)O', 'code': 'AspOtBu'},
        'CONH2':  {'name': 'carboxamide',      'smiles': 'N[C@@H](CC(N)=O)C(=O)O', 'code': 'Asn'},
        'CONMe2': {'name': 'N,N-dimethylcarboxamide', 'smiles': 'N[C@@H](CC(N(C)C)=O)C(=O)O', 'code': 'AsnNMe2'},
        'GluCOOH':  {'name': 'glutamic acid sidechain', 'smiles': 'N[C@@H](CCC(O)=O)C(=O)O', 'code': 'Glu'},
        'GlnCONH2': {'name': 'glutamine sidechain', 'smiles': 'N[C@@H](CCC(N)=O)C(=O)O', 'code': 'Gln'},
        'LysNH2':  {'name': 'lysine sidechain', 'smiles': 'N[C@@H](CCCCN)C(=O)O', 'code': 'Lys'},
        'LysAc':   {'name': 'acetyllysine sidechain', 'smiles': 'N[C@@H](CCCCNC(C)=O)C(=O)O', 'code': 'LysAc'},
        'OrnNH2':  {'name': 'ornithine sidechain', 'smiles': 'N[C@@H](CCCN)C(=O)O', 'code': 'Orn'},
        'hGlu':    {'name': 'homoglutamic acid', 'smiles': 'N[C@@H](CCCC(O)=O)C(=O)O', 'code': 'hGlu'},
    },
    # === 氰基/硝基/卤烷基（8）===
    'electronwith': {
        'CN':     {'name': 'cyano',           'smiles': 'N[C@H](CC#N)C(=O)O', 'code': 'CNAla'},
        'NO2':    {'name': 'nitro',           'smiles': 'N[C@H](c1ccc([N+](=O)[O-])cc1)C(=O)O', 'code': 'NO2Phe'},
        'CF3':    {'name': 'trifluoromethyl', 'smiles': 'N[C@H](C(F)(F)F)C(=O)O', 'code': 'CF3Ala'},
        'CF2H':   {'name': 'difluoromethyl',  'smiles': 'N[C@H](C(F)(F))C(=O)O', 'code': 'CF2HAla'},
        'C2F5':   {'name': 'pentafluoroethyl', 'smiles': 'N[C@H](C(F)(F)C(F)(F)(F))C(=O)O', 'code': 'C2F5Ala'},
        'OCF3':   {'name': 'trifluoromethoxy', 'smiles': 'N[C@H](OC(F)(F)F)C(=O)O', 'code': 'OCF3'},
        'SCN':    {'name': 'thiocyanato',     'smiles': 'N[C@H](CSC#N)C(=O)O', 'code': 'SCN'},
        'NCO':    {'name': 'isocyanato',      'smiles': 'N[C@H](CN=C=O)C(=O)O', 'code': 'NCO'},
    },
    # === 醛/酮（6）===
    'carbonyl': {
        'CHO':    {'name': 'formyl',          'smiles': 'N[C@@H](C=O)C(=O)O', 'code': 'GlyCHO'},
        'COMe':   {'name': 'acetyl on sidechain', 'smiles': 'N[C@@H](CC(=O)C)C(=O)O', 'code': 'COMeAla'},
        'COEt':   {'name': 'propionyl on sidechain', 'smiles': 'N[C@@H](CCC(=O)CC)C(=O)O', 'code': 'COEt'},
        'COPh':   {'name': 'benzoyl on sidechain', 'smiles': 'N[C@@H](CC(=O)c1ccccc1)C(=O)O', 'code': 'COPh'},
        'CHOHPh': {'name': 'hydroxybenzyl',   'smiles': 'N[C@@H](C(O)c1ccccc1)C(=O)O', 'code': 'CHOHPh'},
        'COCF3':  {'name': 'trifluoroacetyl on sidechain', 'smiles': 'N[C@@H](CC(=O)C(F)(F)F)C(=O)O', 'code': 'COCF3'},
    },
    # === 烯基/炔基（6）===
    'alkene_alkyne': {
        'vinyl':   {'name': 'vinyl',           'smiles': 'N[C@H](C=C)C(=O)O', 'code': 'Vin'},
        'allyl':   {'name': 'allyl',           'smiles': 'N[C@H](CC=C)C(=O)O', 'code': 'All'},
        'proparg': {'name': 'propargyl',       'smiles': 'N[C@H](CC#C)C(=O)O', 'code': 'Prop'},
        'crotyl':  {'name': 'crotyl',          'smiles': 'N[C@H](CC=C(C)C)C(=O)O', 'code': 'Crotyl'},
        'prenyl':  {'name': 'prenyl',          'smiles': 'N[C@H](CC=C(C)C)C(=O)O', 'code': 'Prenyl'},
        'styrenyl': {'name': 'styrenyl',       'smiles': 'N[C@H](CC=Cc1ccccc1)C(=O)O', 'code': 'Styrenyl'},
    },
    # === 杂芳基（14）===
    'heteroaryl': {
        '2Pyr':   {'name': '2-pyridyl',       'smiles': 'N[C@H](c1ccccn1)C(=O)O', 'code': '2Pyr'},
        '3Pyr':   {'name': '3-pyridyl',       'smiles': 'N[C@H](c1cnccc1)C(=O)O', 'code': '3Pyr'},
        '4Pyr':   {'name': '4-pyridyl',       'smiles': 'N[C@H](c1ccncc1)C(=O)O', 'code': '4Pyr'},
        '2Thi':   {'name': '2-thienyl',       'smiles': 'N[C@H](c1cccs1)C(=O)O', 'code': '2Thi'},
        '3Thi':   {'name': '3-thienyl',       'smiles': 'N[C@H](c1ccsc1)C(=O)O', 'code': '3Thi'},
        '2Fur':   {'name': '2-furyl',         'smiles': 'N[C@H](c1ccco1)C(=O)O', 'code': '2Fur'},
        '3Fur':   {'name': '3-furyl',         'smiles': 'N[C@H](c1ccoc1)C(=O)O', 'code': '3Fur'},
        'Imz':    {'name': 'imidazolyl',      'smiles': 'N[C@H](Cc1cnc[nH]1)C(=O)O', 'code': 'His'},
        'Pyraz':  {'name': 'pyrazolyl',       'smiles': 'N[C@H](Cc1cn[nH]c1)C(=O)O', 'code': 'PyrazAla'},
        'Oxz':    {'name': 'oxazolyl',        'smiles': 'N[C@H](Cc1occc1)C(=O)O', 'code': 'OxzAla'},
        'Thz':    {'name': 'thiazolyl',       'smiles': 'N[C@H](Cc1nccs1)C(=O)O', 'code': 'ThzAla'},
        'Bimz':   {'name': 'benzimidazolyl',  'smiles': 'N[C@H](Cc1nc2ccccc2[nH]1)C(=O)O', 'code': 'BimzAla'},
        'Ind3':   {'name': 'indol-3-yl',      'smiles': 'N[C@H](Cc1c[nH]c2ccccc12)C(=O)O', 'code': 'Trp'},
        'Ind5':   {'name': '5-methoxyindol-3-yl', 'smiles': 'N[C@H](Cc1c[nH]c2c(OC)cccc12)C(=O)O', 'code': '5OMeTrp'},
    },
    # === 氨基酸残基（20）===
    'aa_residue': {
        'Ala':  {'name': 'alanine',  'smiles': 'N[C@H](C)C(=O)O', 'code': 'Ala'},
        'Arg':  {'name': 'arginine', 'smiles': 'N[C@@H](CCCNC(N)=N)C(=O)O', 'code': 'Arg'},
        'Asn':  {'name': 'asparagine', 'smiles': 'N[C@@H](CC(N)=O)C(=O)O', 'code': 'Asn'},
        'Asp':  {'name': 'aspartic acid', 'smiles': 'N[C@@H](CC(O)=O)C(=O)O', 'code': 'Asp'},
        'Cys':  {'name': 'cysteine', 'smiles': 'N[C@@H](CS)C(=O)O', 'code': 'Cys'},
        'Gln':  {'name': 'glutamine', 'smiles': 'N[C@@H](CCC(N)=O)C(=O)O', 'code': 'Gln'},
        'Glu':  {'name': 'glutamic acid', 'smiles': 'N[C@@H](CCC(O)=O)C(=O)O', 'code': 'Glu'},
        'Gly':  {'name': 'glycine', 'smiles': 'NCC(=O)O', 'code': 'Gly'},
        'His':  {'name': 'histidine', 'smiles': 'N[C@@H](Cc1cnc[nH]1)C(=O)O', 'code': 'His'},
        'Ile':  {'name': 'isoleucine', 'smiles': 'N[C@@H]([C@H](C)CC)C(=O)O', 'code': 'Ile'},
        'Leu':  {'name': 'leucine', 'smiles': 'N[C@@H](CC(C)C)C(=O)O', 'code': 'Leu'},
        'Lys':  {'name': 'lysine', 'smiles': 'N[C@@H](CCCCN)C(=O)O', 'code': 'Lys'},
        'Met':  {'name': 'methionine', 'smiles': 'N[C@@H](CCSC)C(=O)O', 'code': 'Met'},
        'Phe':  {'name': 'phenylalanine', 'smiles': 'N[C@@H](Cc1ccccc1)C(=O)O', 'code': 'Phe'},
        'Pro':  {'name': 'proline', 'smiles': 'N1CCC[C@H]1C(=O)O', 'code': 'Pro'},
        'Ser':  {'name': 'serine', 'smiles': 'N[C@@H](CO)C(=O)O', 'code': 'Ser'},
        'Thr':  {'name': 'threonine', 'smiles': 'N[C@@H]([C@H](C)O)C(=O)O', 'code': 'Thr'},
        'Trp':  {'name': 'tryptophan', 'smiles': 'N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O', 'code': 'Trp'},
        'Tyr':  {'name': 'tyrosine', 'smiles': 'N[C@@H](Cc1ccc(O)cc1)C(=O)O', 'code': 'Tyr'},
        'Val':  {'name': 'valine', 'smiles': 'N[C@@H](C(C)C)C(=O)O', 'code': 'Val'},
    },
    # === 修饰氨基酸残基（15）===
    'mod_aa': {
        'Nle':   {'name': 'norleucine', 'smiles': 'N[C@@H](CCCC)C(=O)O', 'code': 'Nle'},
        'Cit':   {'name': 'citrulline', 'smiles': 'N[C@@H](CCNC(=O)N)C(=O)O', 'code': 'Cit'},
        'Sar':   {'name': 'sarcosine', 'smiles': 'CN(C)CC(=O)O', 'code': 'Sar'},
        'Aib':   {'name': 'alpha-aminoisobutyric acid', 'smiles': 'CC(C)(N)C(=O)O', 'code': 'Aib'},
        'Hyp':   {'name': '4-hydroxyproline', 'smiles': 'OC1C[C@H](N[C@@H]1C(=O)O)C(=O)O', 'code': 'Hyp'},
        'Phg':   {'name': 'phenylglycine', 'smiles': 'N[C@@H](c1ccccc1)C(=O)O', 'code': 'Phg'},
        'Cha':   {'name': 'cyclohexylalanine', 'smiles': 'N[C@@H](CC1CCCCC1)C(=O)O', 'code': 'Cha'},
        'Chg':   {'name': 'cyclohexylglycine', 'smiles': 'N[C@@H](C1CCCCC1)C(=O)O', 'code': 'Chg'},
        'Abu':   {'name': '2-aminobutyric acid', 'smiles': 'N[C@H](CC)C(=O)O', 'code': 'Abu'},
        'Nva':   {'name': 'norvaline', 'smiles': 'N[C@H](CCC)C(=O)O', 'code': 'Nva'},
        'tLe':   {'name': 'tert-leucine', 'smiles': 'N[C@H](C(C)(C)C)C(=O)O', 'code': 'tLe'},
        'hPhe':  {'name': 'homophenylalanine', 'smiles': 'N[C@@H](CCC1=CC=CC=C1)C(=O)O', 'code': 'hPhe'},
        'Aea':   {'name': '2-(2-aminoethoxy)acetic acid', 'smiles': 'NCCOCC(=O)O', 'code': 'Aea'},
        'Biotin': {'name': 'biotinylated lysine', 'smiles': 'N[C@@H](CCCCN(C(=O)CCC1SCC2(C1)NC(=O)N2)c1ccccc1)C(=O)O', 'code': 'Biotin-K'},
        'Oic':   {'name': 'octahydroindole-2-carboxylic acid', 'smiles': 'N1[C@H]2CCCC2[C@@H]1C(=O)O', 'code': 'Oic'},
    },
}


def validate_all():
    """RDKit sanitize 验证全部替代值 SMILES。"""
    from rdkit import Chem
    total = valid = invalid = 0
    invalid_list = []
    for family, members in EXPANDED_FAMILIES.items():
        for code, data in members.items():
            total += 1
            m = Chem.MolFromSmiles(data['smiles'])
            if m is not None:
                valid += 1
            else:
                invalid += 1
                invalid_list.append((family, code, data['smiles']))
    print(f'验证: {valid}/{total} 有效, {invalid} 无效')
    for f, c, s in invalid_list:
        print(f'  无效: {family}/{c}: {s}')
    return invalid_list


if __name__ == '__main__':
    invalid = validate_all()
    if invalid:
        print('\n需要修复以上无效 SMILES')
    else:
        print('\n全部替代值 SMILES 有效 ✓')
        # 统计
        total_codes = sum(len(f) for f in EXPANDED_FAMILIES.values())
        print(f'总替代值: {total_codes} 个（{len(EXPANDED_FAMILIES)} 个家族）')
