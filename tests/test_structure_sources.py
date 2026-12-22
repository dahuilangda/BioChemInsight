from types import SimpleNamespace

import pytest

from utils.extraction_ledger import ExtractionLedger
from utils.MolNexTR.dataset import TrainDataset
from utils.MolNexTR.model import long_graph_issue
from utils.MolNexTR.tokenization import EOS_ID


def test_training_keeps_complete_target_or_rejects_row():
    label = [1] * 680 + [EOS_ID]
    tokenizer = SimpleNamespace(continuous_coords=False, smiles_to_sequence=lambda *args, **kwargs: (label, [679]))
    data = SimpleNamespace(args=SimpleNamespace(), phase2_sep=False, tokenizer={'chartok_coords': tokenizer})
    ref = {}
    TrainDataset._process_chartok_coords(data, 0, ref, 'C', edges=[[0]])
    assert ref['chartok_coords'].tolist() == label
    assert ref['atom_indices'].tolist() == [679]
    data.args.chartok_max_len = 480
    with pytest.raises(ValueError, match='target length'):
        TrainDataset._process_chartok_coords(data, 0, {}, 'C', edges=[[0]])


def test_long_graph_must_be_connected():
    prediction = {'decode_atom_count': 150}
    assert long_graph_issue(prediction, 'C' * 150) is None
    assert long_graph_issue(prediction, 'C' * 149 + '.C') == 'molnextr_disconnected_long_graph'
    assert long_graph_issue(prediction, '') == 'molnextr_invalid_long_graph'
    assert long_graph_issue({'decode_atom_count': 2}, '[Na+].[Cl-]') is None


def test_source_only_is_not_a_recognized_structure(tmp_path):
    ledger = ExtractionLedger(tmp_path)
    ledger.finalize_from_rows([dict(PAGE_NUM=1, STRUCTURE_TYPE='source_only', SEGMENT_FILE='crop.png')], [])
    coverage = ledger.coverage()
    assert coverage['source_only'] == 1
    assert coverage['accepted'] == coverage['filtered'] == 0
