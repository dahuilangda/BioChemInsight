import json

import pyarrow as pa
import pytest
from peptidecore import from_helm
from pyarrow import ipc

from training.peptide_data.artifacts import digest
from training.peptide_data.export_helm_targets import export


def test_helm_targets_bind_to_admitted_structure(tmp_path):
    record = from_helm("PEPTIDE1{A.G.K}$PEPTIDE1,PEPTIDE1,3:R2-1:R1$$$V2.0")
    table = pa.Table.from_pylist(
        [
            {
                "category": "peptide",
                "record_key": "example",
                "component": "component",
                "image_sha256": "image",
                "SMILES": record.smiles,
            }
        ]
    )
    arrow = tmp_path / "train.arrow"
    with ipc.new_file(str(arrow), table.schema) as stream:
        stream.write_table(table)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "training_release_approved": True,
                "files": {"train": {"path": str(arrow), "sha256": digest(arrow)}},
            }
        )
    )
    catalog = tmp_path / "catalog.jsonl"
    row = {
        "image_sha256": "image",
        "SMILES": record.smiles,
        "helm": record.source,
        "library_digest": record.library_digest,
    }
    catalog.write_text(json.dumps(row) + "\n")
    result = export(manifest, catalog)
    assert result["counts"] == {"train": 1}
    target = result["records"][0]
    assert target["record_key"] == "example"
    assert from_helm(target["helm"]).smiles == record.smiles
    row["helm"] = "PEPTIDE1{A.G.K}$$$$V2.0"
    catalog.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="does not reassemble"):
        export(manifest, catalog)
