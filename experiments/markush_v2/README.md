# Chemical Structure Recognition

Recognition of chemical structures in patent page images. Given a page
image containing one or more drawn structures, the system outputs the
corresponding molecular graphs as canonical SMILES strings. It handles
ordinary small molecules, peptides (including cyclic peptides), and
Markush structures — the variable-substituent notation used in patent
claims, with R-group labels and position-variant groups.

## Approach

Two recognition pipelines are maintained.

The **end-to-end pipeline** is the primary system. It follows the
MolScribe/MolNexTR design: a Swin Transformer encoder processes the page
image, a six-layer Transformer decoder generates an autoregressive
sequence of atom symbols with quantized 2D coordinates, and a classifier
applied to every atom pair predicts bond types. The predicted atoms,
coordinates, and bonds are assembled into a molecule and emitted as
canonical SMILES. The model was fine-tuned end to end on roughly 53,000
real pages scanned from USPTO patents.

The **two-stage pipeline** is kept as a reference for error analysis. A
CenterNet-style detector localizes atom positions, per-atom heads predict
element labels and pairwise bond types, a CTC head transcribes the glyph
labels drawn at variable positions, and a deterministic assembler
constructs the molecule. Stage-wise error compounding limits its
accuracy; the experiment log documents this quantitatively.

## Results

All evaluations run on held-out real pages. `strict` counts a page as
correct when the predicted molecule is graph-isomorphic to the ground
truth under the normalized comparison implemented in `contract.py`
(bond order phases, atom numbering, and dummy-atom isotope differences
do not affect the verdict).

| Evaluation | Result | Dataset |
|---|---|---|
| End-to-end, strict | 40.8% (358/878) | IP5-M, real patent pages |
| End-to-end, strict | 32.0% (33/103) | Mol2Smiles benchmark |
| End-to-end, strict | 44.6% (33/74) | USPTO-Markush benchmark |
| End-to-end, median Tanimoto | 1.00 / 0.92 / 1.00 | same three datasets |
| Semantic head, set-level strict | 93.30% | 228 held-out scaffolds |
| Element transfer, L1 reduction | 21% | USPTO 54k → IP5-M |
| Two-stage on synthetic pages, strict | 88.24% (225/255) | self-rendered held-out |
| Output chemical validity | 119/120 sanitize pass | IP5-M |

## Repository Layout

Model and chemistry:

| File | Description |
|---|---|
| `molnextr_model.py` | Native PyTorch implementation of the end-to-end model (Swin encoder, Transformer decoder, pairwise bond classifier) |
| `molnextr_finetune.py` | End-to-end fine-tuning loop |
| `detection_heads.py` | Detection and readout head (CenterNet-style trunk, Fourier coordinate readout) |
| `markush_head.py` | Markush-specific heads: variable-node classification, glyph box regression, glyph CTC |
| `rflow_semantic.py` | Semantic head: masked-core discrete-flow variant |
| `ar_semantic.py` | Semantic head: autoregressive variant |
| `ar_pointer.py` | Semantic head: pointer/copy variant |
| `contract.py` | Molecule assembly and the normalized `strict_canon` comparator |

Training:

| File | Description |
|---|---|
| `train_perception.py` | Perception head training (detection, element, bond, glyph objectives) |
| `train_semantic.py` | Semantic head training; trains all three variants under the same budget |
| `train_domain_joint.py` | Joint domain adaptation with geometric augmentation |
| `train_detection.py` | Detection domain adaptation (loss sharpening, scan-degradation augmentation) |

Evaluation:

| File | Description |
|---|---|
| `evaluate_end_to_end.py` | End-to-end evaluation on the three real-page benchmark splits |
| `evaluate_two_stage.py` | Two-stage evaluation on IP5-M with a fixed 575-page denominator |
| `evaluate_two_stage_joint.py` | Two-stage evaluation with the domain-adapted checkpoint |
| `evaluate_synthetic.py` | Regression evaluation on synthetic pages (oracle geometry) |
| `eval_perception.py` | Per-module perception evaluation (variable node, glyph box, CTC) |
| `align_gold_graph.py` | Graph-to-image alignment via RANSAC with quality gates |

Data tooling:

| File | Description |
|---|---|
| `export_cxsmiles.py` | Normalizes the 54k CXSMILES corpus into renderer input format |
| `augment_realistic.py` | Scan-degradation augmentation (blur, JPEG, ink variation, distractors) |
| `markush_render_semantic.py` | Self-annotated rendering with per-symbol alternatives |
| `markush_render_indigo.py` | Indigo-based layout rendering |
| `markush_render_corpus.py` | Base rendering corpus |
| `markush_render_multi.py` | Multi-variant rendering (seeds × bond styles) |
| `build_heldout_corpus.py` | Held-out corpus builder |
| `alternatives_gen.py` | Substituent alternatives vocabulary generator |

Tests:

`test_rflow_semantic.py`, `test_markush_head.py`, `test_contract.py`,
`test_alternatives_gen.py` — regression tests for the semantic head,
perception heads, assembly comparator, and alternatives generator.

## Usage

Two Python environments are used because the RDKit/transformers stack and
the MolScribe training stack have conflicting version requirements.

```bash
# Semantic head training and two-stage evaluation
python train_semantic.py train
python evaluate_two_stage.py

# End-to-end evaluation (MolScribe environment, torch 2.1.2 + cu121)
python evaluate_end_to_end.py --ckpt <swin_base_transformer_best.pth> \
    --splits ip5-markush,m2s,uspto-markush

# Regression tests
python -m pytest test_rflow_semantic.py test_markush_head.py \
    test_contract.py test_alternatives_gen.py -q
```

## Checkpoints

| Checkpoint | Description |
|---|---|
| `swin_base_transformer_best.pth` | End-to-end model, fine-tuned best |
| `joint5_final.pth` | Two-stage pipeline, domain-adapted |
| `uspto_hist_final.pth` | Element histogram weak supervision |
| `readnoise_final.pth` | Deployment noise-robust base |
| `ar_final.pth` | Autoregressive semantic head |

## Data Sources

| Dataset | Size | Source | License |
|---|---|---|---|
| USPTO mol-m-54k | 54,985 pages | MarkushGrapher-2 | CC-BY 4.0 |
| IP5-M | 878 pages | MarkushGrapher-2 | CC-BY 4.0 |
| Mol2Smiles, USPTO-Markush | 103, 74 pages | MarkushGrapher-2 | CC-BY 4.0 |
| MolScribe-USPTO | 680k page/MOL pairs | USPTO Grant Red Book | Public domain |
| Self-rendered corpus | ~50k pages | this project | internal |

## Experiment Log

`EVAL_RECORD.md` contains the dated experiment log: recipes, metrics,
audit findings, and the systematic-exclusion evidence for approaches that
were tried and rejected. Superseded scripts are archived in `_archive/`.
