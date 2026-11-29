# General peptide depiction

Research and implementation notes, 2026-11-08.

## Reference implementations

| Source | Relevant behavior | Use in this project |
| --- | --- | --- |
| [RDKit depiction API](https://rdkit.org/docs/source/rdkit.Chem.rdDepictor.html) | Fixed coordinates, ring templates, and path-angle expansion | Local fragment coordinates, a complete-graph seed, and an independent baseline |
| [CoordGen](https://github.com/schrodinger/coordgenlibs) | Macrocycle construction and configurable ring-system templates | A separate baseline for complex cyclic graphs |
| [pyPept](https://github.com/Boehringer-Ingelheim/pyPept) | Monomer-based peptide assembly with BILN, HELM, and natural-sequence input | An independent notation and assembly comparison |

RDKit exposes coordinate constraints and ring templates as separate controls. Its constrained depiction API also separates regeneration from rigid alignment and includes handling for existing wedging. This supports keeping molecular identity, coordinate construction, and stereo rendering as distinct steps.

CoordGen publishes its macrocycle implementation and template mechanism. Its stated emphasis is drawing quality. A result from that implementation remains subject to this project's chemical and geometric validation.

pyPept accepts complex monomer notation and uses an internal monomer representation. Its FASTA interface is restricted to natural amino acids. This supports the existing choice of HELM/BILN with registered definitions for modified and crosslinked peptides.

## Model

A peptide is a graph of monomer instances and attachment endpoints. The graph can contain paths, branches, multiple chains, parallel connections, and cycles. A molecular ring basis cannot determine which bonds are peptide connections.

For sequence-derived structures, assembly supplies retained attachment atoms and atom ownership. Layout uses these exact boundaries. Terminal decorations are merged with their adjacent backbone fragment. Every retained inter-fragment bond becomes an equality constraint. Branch chains remain separate paths, and additional closures remain explicit edges.

For unannotated SMILES, backbone discovery operates on amide transitions. Strongly connected components restrict cycle search to candidate cyclic regions; acyclic paths are processed without recursion over residues. Mixed-length residues and urea links remain representable. A bounded search reports exhaustion explicitly. This structural decomposition does not establish a unique monomer sequence.

## Local geometry and motion

The fast solver keeps a rigid fragment's internal coordinates. If that model cannot satisfy a closure, atom refinement releases acyclic local geometry while retaining intrinsic ring shapes. A mixed coordinate chart represents intrinsic rings by translation and rotation and other atoms by Cartesian positions. Its analytic pullback supplies objective and constraint derivatives. Auxiliary-ring initialization also supports Cartesian refinement with independent ring-distance constraints; every accepted result passes complete pair-distance validation for those ring templates. Small backbone cycles use coordinates derived from the closed polygon, including the corresponding carbonyl geometry. Larger backbones use local residue geometry.

Internal rings are identified within each fragment. A bond that belongs to a crosslink-induced molecular cycle may still be a bridge in the fragment. Such a bond permits side-chain motion. Bonds inside an intrinsic ring remain part of the rigid fragment.

Pendant-subgraph rotations and reflections retain internal bond lengths. A motion that changes a connection endpoint triggers a joint projection of all fragment poses onto the bond-closure and interface-angle constraints. Candidate quality is evaluated after that projection. This distinction is necessary for disulfide and multiply closed structures.

## Initialization and optimization

A simple cyclic chain uses the existing cycle and port-direction initializers. A branched or crosslinked registered graph uses a complete molecular embedding as a reference. For acyclic registered connection graphs, retain the complete embedding within each fragment and normalize shortened bridge bonds. This avoids losing branch directions during rigid fitting. Crosslinked graphs use weighted rigid fitting to determine fragment translations, rotations, and reflection choices. The reference provides an initial state; the registered graph determines the bonds to close.

Connection restoration first uses damped minimum-norm Jacobian steps with a line search. A feasible result is accepted only if its defect rank improves; otherwise full constrained optimization remains available. Continuous optimization uses analytic derivatives for poses, bond equalities, angular bounds, and separation terms. Half-plane alternatives supply explicit separating choices for intersecting bonds. A separate shared-path initializer places the long path outside a short auxiliary ring instead of forcing both paths into the same face. Segment crossing costs use exact pairwise geometry during beam construction. Coupled residue reflections explore configurations that a sequence of individually improving reflections can miss.

Atom and segment spatial queries restrict numerical work to potentially active interactions. Candidate pruning includes soft contacts and angular dependencies. Motions that require a global closure projection remain eligible because their effect extends beyond their moved atoms.

## Validation and performance

Evaluate conversion, molecular identity, geometry, and final-image readability independently. Acceptance requires complete bond checks, closure residuals, angle bounds, contacts, crossings, ring intrusions, and stereo reconstruction. Registered atom ownership and connection endpoints are retained in the output report.

The fixed review matrix includes linear chains, terminal modifications, noncanonical residues, head-to-tail rings, disulfides, lactams, branches, and multiple closures. Every row reaches the solver; unsuccessful attempts remain in the report. Expansion tests include altered atom order, mixed backbone lengths, charged termini, and long backbone searches.

Measure initialization, optimization, projection, and drawing separately. Report acceptance alongside latency and include rejected inputs and timeouts. Source snapshots, chemical inputs, seeds, dependency versions, and image hashes accompany runs.

GPU work should target batches of independent solves with persistent device state. A distance-kernel port alone does not remove CPU optimizer synchronization. Compare any GPU solver with the same CPU derivatives, constraints, acceptance rules, and fixed inputs before selecting it. Model training is a separate two-GPU workload.

## Measured coverage

The fixed twelve-group matrix accepts 96/96 structures; a new-seed synthetic matrix accepts 24/24. The earlier eight long-ring diagnostics and the three reviewed patent references pass separately. Source snapshots and per-input failures from earlier versions remain in the experiment outputs. Passing these sets does not establish full chemical-space coverage or real-image recognition performance.

A head-to-side thioether reference exposed an important decomposition distinction: an acylated terminal nitrogen can participate in the macrocycle even when a conventional linear backbone is also identifiable. Such a ring uses the macrocycle path; an ordinary disulfide loop does not turn a free-terminal backbone into a head-to-tail chain.

A 16-residue synthetic head-to-tail ring exercised 13 CUDA search layers per layout under PyTorch 2.9.1 with CUDA 12.8. Three alternating CPU and single-GPU trials produced the same isomeric molecular identity and passed layout QA. Median wall time was 2.81 s on CPU and 1.12 s with the GPU. The three shorter reviewed references ran on CPU even when CUDA was requested and had identical coordinates in both modes. This benchmark covers one GPU and one ring that enters the beam search. Results are in `output/peptide_cuda_batch_dispatch/single_gpu_long_cycle_repeated.json` and `single_gpu_reviewed_layouts.json`.

A three-item batch with two 16-residue rings and one short peptide exercised both RTX 4070 Ti SUPER devices. The two rings each used 13 CUDA search layers, preserved input order and produced identical coordinates. PyTorch reserved 28 MiB per device, excluding CUDA context overhead. The test ran on shared GPUs and checked correctness only. See `output/peptide_cuda_batch_dispatch/two_gpu_layout_smoke.json`.

On a shared machine with GPU 0 at 99% utilization, two alternating six-item batch trials took 5.24 and 5.43 s with fixed shards, and 5.92 and 5.04 s with dynamic dispatch. Dynamic dispatch assigned the three long rings across both GPUs in each trial. Fixed shards assigned all three to GPU 0. All structures and coordinates matched. The mixed timings provide no clear throughput gain under this load. See `output/peptide_cuda_batch_dispatch/shared_dual_gpu_timings.json`.

Per-phase timing on the same 16-residue ring separated search from the rest of the layout. Over three alternating trials, median search time was 1.85 s on CPU, 0.66 s on the busy GPU and 0.27 s on the less busy GPU. Total times were 2.56, 1.38 and 0.98 s. Each run outside the search phase took about 0.7 s at the median. See `output/peptide_cuda_batch_dispatch/shared_layout_phase_profile.json`.

A device-order comparison rotated three modes over the same six-item batch. Median wall times were 3.94 s for the less busy GPU alone, 4.61 s for `cuda:0,1` and 4.57 s for `cuda:1,0`. All coordinates matched. Under this shared load, adding the busy device did not improve throughput. See `output/peptide_cuda_batch_dispatch/shared_gpu_device_order.json` for per-run load snapshots.

## Remaining work

- Multiple registered ports on one atom and broader crosslink geometry coverage.
- Single-atom connector bodies and disconnected-component packing.
- Compact long-chain layouts evaluated at the actual model input size.
- Intrinsic glyph and stereo-mark clearance, patent-style calibration, and independent real-image evaluation.
- Controlled CPU/GPU and training comparisons with unchanged baseline checkpoints.

After pruning distant bond pairs in seed scoring, three paired CPU draws of the 16-residue ring gave medians of 3.15 s before pruning and 2.52 s after pruning. Pose, local coordinates, geometry checks, energy, and stereo round-trip matched exactly. In one separate run with a 128 MiB per-device allocator cap and one BLAS thread, CPU, single GPU, and dual GPU took 2.64 s, 1.86 s, and 1.59 s. All coordinates matched, and both GPUs scored candidates in the dual-GPU draw. See `output/peptide-profile-current.HxEJeT/paired-cpu.json` and `current-dual-cuda.json`.

Reusing segment offsets and lengths reduced median CUDA scoring time from 0.749 ms to 0.671 ms on 499,200 segment pairs, with identical scores. In three alternating trials per implementation on a 16-residue head-to-tail ring, median time from SMILES to SVG was 1.656 s before and 1.645 s after. The timing ranges overlapped. All six draws passed stereo round-trip checks and produced identical coordinates and SVG. See `output/cuda-segment-cost.bIKHwB/bench.log` and `output/cuda-layout-e2e.dDnbRF/bench.log`.

A warm CUDA profile of the 16-residue ring spent 1.50 s of 2.06 s in CPU pose optimization, including 0.33 s selecting contact candidates. Reusing the atom-to-bond offset inside the objective preserved coordinates, SVG and stereo round-trip, with no measurable end-to-end gain on this ring. See `output/layout-profile.rH3MU8/profile.log` and `paired.log`.

The contact endpoint cache was measured on three synthetic head-to-tail rings of 8, 16 and 20 residues with CUDA requested, and three reviewed patent structures on CPU. Two alternating trials per implementation and molecule yielded median wall-time reductions of 0.05–1.48% across the six cases. Timings overlapped for two cases. All 24 draws passed stereo round-trip checks with identical coordinates and SVG within each case. See `output/layout-contact-panel.a9Cru3/summary.json`.

Wheels built from `fc260b5` were installed into an isolated target and used to draw an ordered 16-, 8- and 17-residue batch. With a 128 MiB PyTorch allocator cap per device, both CUDA devices scored search candidates in both dual-device trials. Single- and dual-device draws had identical coordinates and SVG, and all passed stereo checks. Single-device trials took 3.65 and 3.53 s, and dual-device trials took 3.53 and 3.61 s on the shared GPUs. See `output/peptide-wheel-tested.ASLFZL/SHA256SUMS` and `output/peptide-wheel-dual.aRzA5Z/summary.json`.

On the same 16-, 8- and 17-residue batch, six alternating trials per mode on shared hardware gave median SMILES-to-SVG batch times of 5.44 s on one CUDA device and 4.86 s on two. The 16- and 17-residue layouts used separate GPUs in every dual-device trial. The 8-residue layout used CPU search. All coordinates and SVGs matched across runs. A concurrent CPU test was active, and the timing ranges overlapped. See `output/peptide-dual-shared.ExvZs6/summary.json`.

After the concurrent CPU test exited, the same six-trial comparison gave a median of 3.14 s on one GPU and 3.66 s on two. Both GPUs participated in each dual-device trial, and the coordinates and SVG matched exactly. The shared-load test and the quieter run gave different throughput results for this three-item batch. See `output/peptide-dual-jacobian.XIaZKA/summary.json`.

In a separate interleaved CPU comparison, reusing the constraint Jacobian indices changed median layout latency by −3.1% to +2.6% across six short cycles. The standalone Jacobian microbenchmarks improved by 10–28%, with identical matrices. See `output/peptide-jacobian.euPvG6/interleave-isolated.json` and `jacobian-microseconds.json`.

Using a pairwise squared-distance kernel avoids allocating a two-coordinate difference tensor during port seeding. An interleaved CPU repeat for two head-to-tail rings reduced median drawing time from 4.93 to 4.54 s at 24 residues and from 5.24 to 4.65 s at 32 residues. Both retained byte-identical SVG and identical atom coordinates. The earlier 24-residue run under concurrent load measured 4.41 versus 4.61 s, and the shared 16-residue CUDA run measured 2.68 versus 2.78 s with 13 accelerated search layers. Full package tests passed with 904 tests and one CUDA skip. The six accelerator tests passed separately with a CUDA-compatible environment. See `output/peptide-port-distance.gclGjT/{cpu,cpu_long_repeat,gpu}.json`.

An uneven batch of 8, 32, 8, 24 and 16 residues exercised the current size-ordered scheduler on shared GPUs. Both dual-device runs put the 32-residue ring on CUDA 0 and the 24- and 16-residue rings on CUDA 1. The 8-residue cases used CPU search in every run. The two single-device runs took 7.69 and 10.01 s and the dual-device runs took 11.39 and 11.71 s. All SVGs and atom coordinates were identical across modes. This run confirms distribution and output parity under contention, with no measured throughput benefit. See `output/peptide-dual-long.zi7Bnn/summary.json`.

The sequence-file CLI drew a 16-residue ring, a linear peptide with two named noncanonical monomers, a 17-residue ring, and the repeated 16-residue ring. Both RTX 4070 Ti SUPER devices scored candidates in each dual-device run, while the short linear peptide used CPU search. All SVG and Molfile outputs were byte-identical across the four runs, and each Molfile preserved the isomeric SMILES of its HELM input. Single-device runs took 3.01 and 2.64 s. Dual-device runs took 2.85 and 2.58 s. These ranges overlap on the shared GPUs, using a 128 MiB PyTorch allocator cap per device. See `output/peptide-sequence-cli-cuda.qjRYfD/summary.json`.

An in-place CUDA segment-scoring trial reused the projection, squared residual, crossing-mask and gap buffers. On 64 candidates with 10 new and 64 placed bonds, median GPU time rose from 0.412 to 0.519 ms across ten interleaved trials. Peak allocation stayed at 2,555,392 bytes above the input tensors. Scores and the 16-residue ring SVG and coordinates matched exactly. The existing segment scorer was retained.

Both wheels were rebuilt offline from a clean archive of `13b246f` with setuptools 78.1.0 and installed into an isolated target. The source-tree build had included previously generated bytecode from a local build directory. The clean wheels contained no bytecode or backup files. The installed CLI recovered `A[dA][Aib]G` from its SMILES and drew an ordered HELM file with two CPU processes. The cyclic and modified linear Molfiles matched the isomeric input structures, and the duplicate ring SVG was byte-identical. The installed extended library contained 324 monomers. See `output/peptide-wheel-clean.Xq7VKu/SHA256SUMS`.
