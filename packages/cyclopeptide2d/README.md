# Cyclopeptide2D

2D structure generation for peptides, using explicit monomer connections and joint optimization of residue positions and orientations.

Requires Python 3.10+, RDKit, NumPy, and SciPy. The package runs independently of the surrounding repository and does not require model weights or network access.

## Installation

```bash
python -m pip install ./packages/cyclopeptide2d
```

For development, run from this directory:

```bash
python -m pip install -e '.[dev]'
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

## Python API

```python
from pathlib import Path

from rdkit import Chem

from cyclopeptide2d import depict, render_svg

smiles = "N1CC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC1=O"
result = depict(smiles, seed=0, maxiter=350)

if result.accepted:
    Path("structure.svg").write_text(render_svg(result), encoding="utf-8")
    Chem.MolToMolFile(result.molecule, "structure.mol")
else:
    print(result.report)
```

`depict` returns a `LayoutResult` containing a candidate molecule and a validation report. `accepted` is true only when the candidate passes validation. Invalid SMILES, radicals, wildcard atoms, and disconnected components raise `ValueError`. Unsupported ring structures and unsuccessful layouts return a rejected result with an error or measurements in the report.

`render_svg` requires an accepted result and uses its existing coordinates. Drawing options include `width` and `height`, both defaulting to 1000 pixels. Pass `width=None, height=None` for a compact canvas, or use `--tight` on the CLI. The monochrome drawing uses alternating aromatic bonds, scale-aware atom labels, and directional stereobonds. Layout coordinates use a bond length of 30 units. Specified stereochemistry is preserved; unspecified stereochemistry remains unspecified.

### Sequence input

Install the local `peptidecore` package and the `sequence` extra to use `depict_sequence` or `depict_record`:

```bash
python -m pip install ./packages/peptidecore './packages/cyclopeptide2d[sequence]'
```

```python
from cyclopeptide2d import depict_sequence

result = depict_sequence("PEPTIDE1{G.G.G.G.G.G.G.G}$PEPTIDE1,PEPTIDE1,8:R2-1:R1$$$V2.0")
```

The assembled record retains monomer ownership, attachment atoms, and source atom indices. The solver uses these connections directly for linear, cyclic, branched, and crosslinked peptides. Each chain keeps its own backbone path. Caps remain attached to their residue. See [PeptideCore](../peptidecore/README.md) for supported notation features.

## Command line

```bash
cyclopeptide2d \
  --smiles 'N1CC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC1=O' \
  --seed 0 --maxiter 350 --out ./result
```


Draw directly from HELM, BILN, FASTA, or a one-letter sequence:

```bash
cyclopeptide2d --sequence 'PEPTIDE1{G.G.G.G.G.G.G.G}$PEPTIDE1,PEPTIDE1,8:R2-1:R1$$$V2.0' --out ./cycle
cyclopeptide2d --sequence AGLP --format sequence --out ./linear --width 350 --height 520
```

Read a batch of SMILES, one per line, and write results to numbered subdirectories in input order.

```bash
cyclopeptide2d --smiles-file structures.smi --out ./batch --device cuda:all
```

Pass `-` to read the selected input from stdin. Use `--library` with a PeptideCore library snapshot to resolve custom monomers.
Use `--library builtin:extended` to draw sequences using the PeptideCore extended catalogue.
PeptideCore provides the `to-smiles` and `from-smiles` commands and preserves ring closure in HELM or BILN output.

`python -m cyclopeptide2d` provides the same interface.

| Output | Contents |
| --- | --- |
| `report.json` | Validation measurements and solver status |
| `structure.mol` | Molecule with 2D coordinates |
| `structure.svg` | Monochrome structure drawing |

Exit code 0 indicates that all inputs passed validation. Exit code 2 indicates that at least one input was rejected. Each batch item has its own report. A rejected layout clears the previous drawing files in its destination when a prior report exists.

## CPU and CUDA

CPU is the default and requires no PyTorch installation. Pass `device="cuda"` or `device="cuda:N"` to the Python layout functions, or use `--device` in the CLI. Install the `cuda` extra with a CUDA-enabled PyTorch build. The `auto` setting selects CUDA when available and otherwise uses the CPU.

For CPU batches, pass `--cpu-workers 4` with `--smiles-file`, or use `depict_many(smiles_list, cpu_workers=4)` from an importable Python script with an `if __name__ == "__main__"` guard. Each process lays out independent structures, and results follow input order. Set BLAS thread limits before launching multiple processes if your build uses threaded BLAS.

Use `device="cuda:all"` to use all visible GPUs or `device="cuda:0,1"` to choose a subset. CUDA indices follow `CUDA_VISIBLE_DEVICES`. Large search layers distribute candidate ranges across the selected devices. Reports list the GPUs that actually scored candidates in `search_devices`.

Use `depict_many(smiles_list, device="cuda:all")` to draw independent structures concurrently, with one worker per selected device. Workers take larger molecules first and pick up another molecule as soon as they finish. The resulting list follows the input order, and `time_budget` applies to each structure. With no time budget, repeated identical inputs in a batch share one layout calculation and receive independent copies of its result. From the CLI, use `cyclopeptide2d --smiles-file peptides.smi --device cuda:all --out drawings`. Each nonempty input line gets a numbered output directory, starting at 1. Invalid inputs get an error report while valid entries are still drawn. The command exits with status 2 if any entry is rejected.

CUDA evaluates batches of contact and bond-crossing scores in direction searches. The search also scores newly formed peptide bonds against nonincident placed bonds so that it can deprioritize crossings before continuous refinement. Small searches, constrained optimization, structure and stereo validation, and drawing remain on the CPU. Reports record the device that performed the search and the number of accelerated layers. Both paths use the same acceptance criteria.

The CLI and parallel CPU workers use one BLAS thread per process. For direct Python calls on hosts with many CPU cores, compare `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` against your usual settings using the timings in `report.json`. On one verified crosslinked cyclic peptide, refinement took 30.5 s with the host defaults and 2.0 s with the thread limits. Both runs produced identical SVG and MOL files. Keep the thread count fixed for layout snapshots. In a separate reviewed cyclic peptide case, one and twelve BLAS threads both passed validation, with different serialized MOL files.

`examples/profile_layouts.py --device cuda:all` records acceptance, end-to-end time, and the devices used for a JSON list of fixed inputs. The profiler uses one BLAS thread per process by default, matching the CLI, and records the effective backend settings. Use `--blas-threads` to measure other configurations.

On a 16-residue cyclic peptide, three paired runs took a median of 2.81 s on CPU and 1.12 s on one GPU. A separate batch check exercised 13 accelerated layers on each of two GPUs and matched the CPU coordinates exactly. In a shared-GPU timing run, using the less busy GPU alone took 3.94 s, while using both took 4.57–4.61 s. For a batch of twelve modified six-residue cycles, CUDA scored no search layers. The CPU run took 10.7 s including output verification, and the CUDA-requested run took 11.4 s. Both produced byte-identical SVG and MOL files.

## Method

The molecular graph is cut at peptide connections to form complete residues. Each residue receives local coordinates and a pose with two translation variables and one rotation variable; small rings remain part of their residue. Initialization places the residues on an asymmetric polygon, or searches connection directions and complete-residue reflections for larger rings.

L-BFGS relaxation and SLSQP optimize all residue poses together under bond-length, interface-angle, and nonbonded-separation constraints. Local rotations and residue reflections supply alternative arrangements when continuous optimization leaves intersections or close contacts. When a complete residue is too rigid for a closure, joint atom refinement preserves intrinsic ring geometry and adjusts the remaining connections with analytic derivatives. Crossings that survive continuous optimization are repaired by assigning one bond of each pair to a side of the other bond's line and enforcing the assignment as a constrained inequality.

Final validation independently checks every bond length, connection angle, nonbonded contact, bond crossing, small-ring intersection, and stereochemical MOL round trip. Solver convergence alone does not establish acceptance.

## Supported structures

Sequence-derived records support linear chains, head-to-tail cycles, disulfides, lactam closures, branches, and multiple closures through registered attachment atoms. Raw SMILES input recovers an amide backbone before segmentation; explicit records provide more reliable boundaries for modified residues and branches.

A crosslink may contain a ring, such as a xylyl bis-thioether between two cysteines or the triazole of a click reaction. Ring crosslinks and the E/Z geometry of a C=C crosslink are the least supported cases today and can fail.

Coverage remains incomplete. Short constrained loops, crowded long chains, and some branch arrangements can fail. Multiple connections on the same attachment atom, single-atom connectors, and disconnected component packing require further work. Failed structures return a report with their measurements.

The output is a chemical diagram, not a three-dimensional conformation. Side chains may face inward.

## Development

| Module | Responsibility |
| --- | --- |
| `api.py` | Input validation, depiction, and SVG output |
| `cli.py` | Command-line interface |
| `chemistry.py` | Graph traversal and stereochemistry checks |
| `frames.py` | Residue coordinates and connection geometry |
| `geometry.py` | Geometric measurements and intersection checks |
| `coordinates.py` | Mixed chart of free atoms and rigid ring bodies for the flexible stage |
| `flexible.py` | Joint atom refinement with fixed ring geometry, including E/Z half planes and contact clearance |
| `kinematics.py` | Initial pose search |
| `topology.py` | Crossing detection and separating half planes |
| `graph_seed.py` | Starting poses for crosslinked and branched graphs |
| `solver.py` | Continuous optimization and candidate refinement |

Tests cover residue partitioning, rigid transformations, analytic derivatives, spatial queries against exhaustive evaluation, junction-angle limits, rendering, and failure reports. Tests and examples are included in the source distribution; generated reports and build artifacts are excluded.

Use `cyclopeptide2d --sequence-file peptides.txt --format sequence --device cuda:all --out drawings` for a file with one sequence per line. Named monomers use brackets, as in `A[dA][Aib]G`. HELM and BILN files use the same one-record-per-line format. On CPU, pass `--cpu-workers 4` for parallel layouts, or use `depict_sequences(texts, cpu_workers=4)` under a Python main guard. Output directories are numbered in input order. Rejected records get a report and the command exits with status 2.
