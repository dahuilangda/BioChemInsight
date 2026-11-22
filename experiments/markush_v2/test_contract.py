"""Markush v2 contract regression.

Locks: the fixed 575 denominator, the fail-closed unparsable-gold rule,
roundtrip invariants over the full denominator, and the adversarial cases
(numbering rotation acceptance, glyph-swap rejection,
extra-dummy rejection, benzene/cyclohexane saturation discrimination)."""
import sys
from pathlib import Path

from rdkit import RDLogger

sys_path = str(Path(__file__).resolve().parents[1])
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

from contract import (classify_dataset, emit, load_ip5m, parse_row,  # noqa: E402
                      strict_canon)

RDLogger.DisableLog('rdApp.warning')

DATA = Path(__file__).resolve().parents[0] / 'data' / 'ip5m.jsonl'
ROWS = load_ip5m(DATA)
CLS = classify_dataset(ROWS)

GOLD = 'NC([1*])=NC1=N[2*]=[3*]C([4*])=[5*]1 |$;;SCH3;;;;Z;Y;;R4;X;$|'
ROTATED = 'NC([2*])=NC1=N[3*]=[5*]C([4*])=[1*]1 |$;;SCH3;;;;Z;Y;;R4;X;$|'
SWAP = 'NC([1*])=NC1=N[2*]=[3*]C([4*])=[5*]1 |$;;Z;;;;SCH3;Y;;R4;X;$|'
EXTRA = 'NC([1*])=NC1=N[2*]=[3*]C([4*])=[5*]1[6*] |$;;SCH3;;;;Z;Y;;R4;X;;$|'
BENZ = 'c1ccccc1 |$[4*];;$|'
CYCLO = 'C1CCCCC1 |$[4*];;$|'
# Real kekule variants are generated dynamically by emit() (the RDKit
# normalized aromatic/kekule forms); hand-written strings tend to violate
# valence and become different molecules
KEK_ALT = emit(parse_row(GOLD).mol, parse_row(GOLD).labels)
UNPARSABLE = '[Ar][1*]C1CO1'


def test_denominator_is_fixed():
    assert CLS['excluded_sg'] == 226
    assert CLS['excluded_multi'] == 77
    assert len(CLS['denominator']) == 575


def test_full_denominator_invariants():
    fails = unparsable = roundtrip = 0
    for row in CLS['denominator']:
        gold = row['cxsmiles_dataset']
        self_ok = strict_canon(gold, gold)
        p = parse_row(gold)
        if not p.ok:
            unparsable += 1
            assert not self_ok, 'unparsable gold must be a failure'
            continue
        assert self_ok, row['id']
        emitted = emit(p.mol, p.labels)
        roundtrip += int(not strict_canon(emitted, gold))
        assert strict_canon(emitted, gold), row['id']
    assert fails == 0 and unparsable == 1 and roundtrip == 0


def test_attack_cases():
    assert strict_canon(GOLD, GOLD)
    assert strict_canon(ROTATED, GOLD), 'numbering rotation must accept'
    assert strict_canon(GOLD, ROTATED), 'numbering rotation must accept'
    assert not strict_canon(SWAP, GOLD), 'glyph swap must reject'
    assert not strict_canon(GOLD, SWAP), 'glyph swap must reject'
    assert not strict_canon(GOLD, EXTRA), 'extra dummy must reject'
    assert strict_canon(BENZ, BENZ)
    assert not strict_canon(BENZ, CYCLO), 'saturation must reject'
    assert not strict_canon(CYCLO, BENZ), 'saturation must reject'
    assert strict_canon(KEK_ALT, GOLD), 'kekulé variant must accept'
    assert strict_canon(GOLD, KEK_ALT), 'kekulé variant must accept'


def test_unparsable_gold_is_fail_closed():
    assert not strict_canon(UNPARSABLE, UNPARSABLE)
