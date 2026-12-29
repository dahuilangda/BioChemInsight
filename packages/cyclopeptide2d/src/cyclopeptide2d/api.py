import math
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass, fields
from functools import partial
from itertools import islice
from multiprocessing import get_context
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdAbbreviations
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point2D, Point3D
from threadpoolctl import threadpool_limits

from .accelerator import SearchScorer
from .chemistry import stereo_roundtrip_ok
from .solver import residue_pose_layout

if TYPE_CHECKING:
    from peptidecore import ChemicalRecord, MonomerLibrary

_Payload = TypeVar("_Payload")

_MOLECULE_PICKLE_FLAGS = (
    Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble
)
ATOM_HIGHLIGHT_COLOUR = (1.0, 0.78, 0.78)


@dataclass
class LayoutResult:
    molecule: Chem.Mol | None
    report: dict[str, Any]

    @property
    def accepted(self) -> bool:
        return bool(self.molecule is not None and self.report.get("qa_pass"))


def validate_input(smiles: str) -> Chem.Mol:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("invalid_input_smiles")
    _validate_molecule(molecule)
    return molecule


def _validate_molecule(molecule: Chem.Mol) -> None:
    if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
        raise ValueError("input_contains_radical_electrons")
    if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
        raise ValueError("input_contains_unresolved_atoms")
    if len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError("input_contains_disconnected_components")


def depict(
    smiles: str,
    *,
    seed: int = 0,
    maxiter: int = 350,
    time_budget: float | None = None,
    device: str = "cpu",
) -> LayoutResult:
    return _depict_molecule(
        validate_input(smiles), seed=seed, maxiter=maxiter, time_budget=time_budget, device=device
    )


def _overpass(molecule, bonds, positions, index):
    from .geometry import crossing_bonds

    first, second = crossing_bonds(np.asarray(bonds), positions)
    if len(first) != 1 or index not in (first[0], second[0]):
        return None
    other = int(second[0] if index == first[0] else first[0])
    drawing = rdMolDraw2D.PrepareMolForDrawing(molecule, addChiralHs=False)
    for i in (index, other):
        bond = drawing.GetBondWithIdx(i)
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.GetIsAromatic() or bond.GetBondDir() != Chem.BondDir.NONE:
            return None
    a, b = bonds[index]
    c, d = bonds[other]
    u, v = positions[b] - positions[a], positions[d] - positions[c]
    axes = np.column_stack((u, -v))
    if abs(np.linalg.det(axes)) < 0.65 * np.linalg.norm(u) * np.linalg.norm(v):
        return None
    t, s = np.linalg.solve(axes, positions[c] - positions[a])
    if not (0.35 <= s <= 0.65 and 0.1 <= t <= 0.9):
        return None
    return a, b, float(t)


def depict_source_pose(molecule: Chem.Mol, *, overpass: int | None = None) -> LayoutResult:
    from .chemistry import _adjacency, peptide_macroring
    from .geometry import DEFAULT_CONFIG, _layout_metrics

    _validate_molecule(molecule)
    backbone = peptide_macroring(molecule)
    if not backbone or not molecule.GetNumConformers():
        return LayoutResult(None, {"qa_pass": False})
    conformer = molecule.GetConformer()
    points = conformer.GetPositions()
    if conformer.Is3D() or not np.isfinite(points).all():
        return LayoutResult(None, {"qa_pass": False})
    bonds = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds()]
    lengths = [np.linalg.norm(points[a, :2] - points[b, :2]) for a, b in bonds]
    median = float(np.median(lengths))
    if median <= 0:
        return LayoutResult(None, {"qa_pass": False})
    positions = (points[:, :2] - points[:, :2].mean(axis=0)) * (DEFAULT_CONFIG.bond / median)
    metrics = _layout_metrics(
        dict(enumerate(map(tuple, positions))), _adjacency(molecule), backbone, bonds,
        DEFAULT_CONFIG, small_rings=[ring for ring in molecule.GetRingInfo().AtomRings() if len(ring) <= 8],
    )
    crossing = None
    if overpass is not None and metrics["bond_crossings"] == 1:
        crossing = _overpass(molecule, bonds, positions, overpass)
    accepted = (
        metrics["bond_crossings"] == int(overpass is not None) and (overpass is None or crossing is not None)
        and metrics["n_ring_intrusions"] == 0
        and metrics["min_bond_ratio"] >= 0.5 and metrics["min_nonbonded_ratio"] >= 0.55
        and stereo_roundtrip_ok(molecule)
    )
    if not accepted:
        return LayoutResult(None, {"qa_pass": False, "metrics": metrics})
    laid = Chem.Mol(molecule)
    laid_conformer = laid.GetConformer()
    for atom, (x, y) in enumerate(positions):
        laid_conformer.SetAtomPosition(atom, Point3D(float(x), float(y), 0.0))
    report = {"qa_pass": True, "engine": "source_pose", "metrics": metrics}
    if crossing is not None:
        report["overpass"] = crossing
    return LayoutResult(laid, report)


def depict_many(
    smiles: Iterable[str],
    *,
    seed: int = 0,
    maxiter: int = 350,
    time_budget: float | None = None,
    device: str = "cpu",
    report_invalid: bool = False,
    cpu_workers: int = 1,
) -> list[LayoutResult]:
    _validate_cpu_workers(cpu_workers, device)
    inputs, indices = _batch_inputs(smiles, time_budget)
    molecules = []
    valid_indices = []
    results = {}
    for index, text in enumerate(inputs):
        try:
            molecule = validate_input(text)
        except ValueError as error:
            if not report_invalid:
                raise
            results[index] = LayoutResult(None, {"qa_pass": False, "error": str(error)})
        else:
            molecules.append(molecule)
            valid_indices.append(index)
    if cpu_workers > 1 and len(molecules) > 1:
        draw = partial(_depict_binary, seed=seed, maxiter=maxiter, time_budget=time_budget)
        layouts = _process_layouts(
            molecules, lambda index: molecules[index].ToBinary(_MOLECULE_PICKLE_FLAGS), draw, cpu_workers
        )
    else:
        layouts = _depict_many_molecules(
            molecules, seed=seed, maxiter=maxiter, time_budget=time_budget, device=device
        )
    results.update(zip(valid_indices, layouts, strict=True))
    return _expand_batch([results[index] for index in range(len(results))], indices)


def _batch_inputs(
    texts: Iterable[str], time_budget: float | None
) -> tuple[list[str], list[int] | None]:
    if time_budget is not None:
        return list(texts), None
    positions: dict[str, int] = {}
    indices = [positions.setdefault(text, len(positions)) for text in texts]
    return list(positions), indices


def _expand_batch(layouts: list[LayoutResult], indices: list[int] | None) -> list[LayoutResult]:
    if indices is None or len(indices) == len(layouts):
        return layouts
    seen = set()
    results = []
    for index in indices:
        result = layouts[index]
        if index in seen:
            molecule = Chem.Mol(result.molecule) if result.molecule is not None else None
            result = LayoutResult(molecule, deepcopy(result.report))
        seen.add(index)
        results.append(result)
    return results


def _validate_cpu_workers(cpu_workers: int, device: str) -> None:
    if cpu_workers < 1 or (cpu_workers > 1 and device != "cpu"):
        raise ValueError("cpu_workers must be positive and requires device='cpu' above one")


def _process_layouts(
    molecules: list[Chem.Mol],
    pack: Callable[[int], _Payload],
    draw: Callable[[_Payload], tuple[bytes | None, dict[str, Any]]],
    cpu_workers: int,
) -> list[LayoutResult]:
    scheduled = iter(_largest_first(molecules))
    count = min(cpu_workers, len(molecules))
    results = {}
    with ProcessPoolExecutor(
        max_workers=count,
        mp_context=get_context("spawn"),
        initializer=threadpool_limits,
        initargs=(1, "blas"),
    ) as workers:
        pending = {
            workers.submit(draw, pack(index)): index
            for index in islice(scheduled, 2 * count)
        }
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                index = pending.pop(future)
                payload, report = future.result()
                results[index] = LayoutResult(Chem.Mol(payload) if payload is not None else None, report)
            for index in islice(scheduled, len(completed)):
                pending[workers.submit(draw, pack(index))] = index
    return [results[index] for index in range(len(molecules))]


def _depict_binary(payload: bytes, **options) -> tuple[bytes | None, dict[str, Any]]:
    return _pack_layout(_depict_molecule(Chem.Mol(payload), **options))


def _depict_record_binary(
    payload: tuple[type["ChemicalRecord"], dict[str, Any], bytes], **options
) -> tuple[bytes | None, dict[str, Any]]:
    record_type, metadata, binary = payload
    molecule = Chem.Mol(binary)
    record = record_type(**metadata, _molecule=molecule)
    return _pack_layout(_depict_record_molecule(record, molecule, **options))


def _pack_layout(result: LayoutResult) -> tuple[bytes | None, dict[str, Any]]:
    molecule = result.molecule
    return (
        molecule.ToBinary(_MOLECULE_PICKLE_FLAGS) if molecule is not None else None,
        result.report,
    )


def _largest_first(molecules: list[Chem.Mol]) -> list[int]:
    return sorted(range(len(molecules)), key=lambda index: -molecules[index].GetNumAtoms())


def _depict_many_molecules(
    molecules: list[Chem.Mol],
    *,
    seed: int,
    maxiter: int,
    time_budget: float | None,
    device: str,
) -> list[LayoutResult]:
    def draw(index: int, selected: str) -> LayoutResult:
        return _depict_molecule(
            molecules[index], seed=seed, maxiter=maxiter, time_budget=time_budget, device=selected
        )

    return _dispatch_layouts(molecules, device, draw)


def _dispatch_layouts(
    molecules: list[Chem.Mol], device: str, draw: Callable[[int, str], LayoutResult]
) -> list[LayoutResult]:
    if not molecules:
        return []
    devices = SearchScorer(device).devices
    if len(devices) < 2 or len(molecules) == 1:
        return [draw(index, device) for index in range(len(molecules))]

    count = min(len(devices), len(molecules))
    pending: SimpleQueue[int] = SimpleQueue()
    for index in _largest_first(molecules):
        pending.put(index)

    def draw_on_device(selected: str) -> list[tuple[int, LayoutResult]]:
        completed = []
        while True:
            try:
                index = pending.get_nowait()
            except Empty:
                return completed
            completed.append((index, draw(index, selected)))

    with ThreadPoolExecutor(max_workers=count) as workers:
        results = dict(
            item for shard in workers.map(draw_on_device, devices[:count]) for item in shard
        )
    return [results[index] for index in range(len(molecules))]


def _wedge_counts(molecule: Chem.Mol) -> tuple[int, int]:
    bonds = list(molecule.GetBonds())
    wedge, dash = Chem.BondDir.BEGINWEDGE, Chem.BondDir.BEGINDASH
    for bond in bonds:
        if bond.GetBondDir() in (wedge, dash):
            bond.SetBondDir(Chem.BondDir.NONE)
    Chem.WedgeMolBonds(molecule, molecule.GetConformer())
    directions = [bond.GetBondDir() for bond in bonds]
    return directions.count(wedge), directions.count(dash)


def _orient_wedges(molecule: Chem.Mol, report: dict) -> Chem.Mol:
    candidate = Chem.Mol(molecule)
    solid, hashed = _wedge_counts(candidate)
    report["drawing_reflected"] = False
    if hashed <= solid:
        return molecule
    conformer = candidate.GetConformer()
    for i, (x, y, z) in enumerate(conformer.GetPositions()):
        conformer.SetAtomPosition(i, Point3D(-float(x), float(y), float(z)))
    reflected_solid, reflected_hashed = _wedge_counts(candidate)
    if (
        reflected_solid <= solid
        or reflected_solid + reflected_hashed != solid + hashed
        or not stereo_roundtrip_ok(candidate)
    ):
        return molecule
    pose = np.asarray(report["solution_pose"]).reshape(-1, 3)
    pose[:, 0] *= -1
    pose[:, 2] = np.pi - pose[:, 2]
    local = np.asarray(report["solution_local"])
    local[:, 1] *= -1
    report["solution_pose"] = pose.ravel().tolist()
    report["solution_local"] = local.tolist()
    report["drawing_reflected"] = True
    return candidate


def _depict_molecule(
    molecule: Chem.Mol,
    *,
    seed: int,
    maxiter: int,
    chemical_record=None,
    input_smiles: str | None = None,
    time_budget=None,
    device: str = "cpu",
) -> LayoutResult:
    if maxiter < 1:
        raise ValueError("maxiter must be positive")
    if time_budget is not None and (not math.isfinite(time_budget) or time_budget <= 0):
        raise ValueError("time_budget must be finite and positive")
    deadline = None if time_budget is None else time.monotonic() + time_budget
    scorer = SearchScorer(device)
    try:
        laid, report = residue_pose_layout(
            molecule,
            seed=seed,
            maxiter=maxiter,
            chemical_record=chemical_record,
            deadline=deadline,
            scorer=scorer,
        )
    finally:
        scorer.close()
    report["requested_device"] = device
    devices = [gpu for gpu in scorer.devices if gpu in scorer.used_devices]
    report["search_device"] = "cuda:" + ",".join(gpu[5:] for gpu in devices) if devices else "cpu"
    report["search_devices"] = devices
    report["accelerated_search_layers"] = scorer.gpu_batches
    report.setdefault("qa_pass", False)
    canonical = Chem.MolToSmiles(molecule) if input_smiles is None else input_smiles
    if laid is not None and Chem.MolToSmiles(laid) != canonical:
        raise RuntimeError("layout_changed_molecular_identity")
    if laid is not None and report["qa_pass"]:
        laid = _orient_wedges(laid, report)
    report["input_smiles"] = canonical
    return LayoutResult(laid, report)


def depict_record(
    record: "ChemicalRecord",
    *,
    seed: int = 0,
    maxiter: int = 350,
    time_budget: float | None = None,
    device: str = "cpu",
) -> LayoutResult:
    return _depict_record_molecule(
        record,
        _record_molecule(record),
        seed=seed,
        maxiter=maxiter,
        time_budget=time_budget,
        device=device,
    )


def _record_molecule(record: "ChemicalRecord") -> Chem.Mol:
    molecule = record.molecule
    _validate_molecule(molecule)
    if Chem.MolToSmiles(molecule) != record.smiles:
        raise ValueError("record_structure_mismatch")
    return molecule


def _depict_record_molecule(
    record: "ChemicalRecord",
    molecule: Chem.Mol,
    *,
    seed: int,
    maxiter: int,
    time_budget: float | None,
    device: str,
) -> LayoutResult:
    result = _depict_molecule(
        molecule,
        seed=seed,
        maxiter=maxiter,
        chemical_record=record,
        input_smiles=record.smiles,
        time_budget=time_budget,
        device=device,
    )
    result.report["chemical_record"] = record.as_dict()
    return result


def depict_sequence(
    text: str,
    *,
    input_format: Literal["HELM", "BILN", "FASTA", "sequence"] = "HELM",
    library: "MonomerLibrary | None" = None,
    seed: int = 0,
    maxiter: int = 350,
    time_budget: float | None = None,
    device: str = "cpu",
) -> LayoutResult:
    return depict_record(
        _sequence_reader(input_format)(text, library=library),
        seed=seed,
        maxiter=maxiter,
        time_budget=time_budget,
        device=device,
    )


def depict_sequences(
    texts: Iterable[str],
    *,
    input_format: Literal["HELM", "BILN", "FASTA", "sequence"] = "HELM",
    library: "MonomerLibrary | None" = None,
    seed: int = 0,
    maxiter: int = 350,
    time_budget: float | None = None,
    device: str = "cpu",
    report_invalid: bool = False,
    cpu_workers: int = 1,
) -> list[LayoutResult]:
    _validate_cpu_workers(cpu_workers, device)
    reader = _sequence_reader(input_format)
    inputs, indices = _batch_inputs(texts, time_budget)
    records = []
    molecules = []
    valid_indices = []
    results = {}
    for index, text in enumerate(inputs):
        try:
            record = reader(text, library=library)
            molecule = _record_molecule(record)
        except ValueError as error:
            if not report_invalid:
                raise
            results[index] = LayoutResult(None, {"qa_pass": False, "error": str(error)})
        else:
            records.append(record)
            molecules.append(molecule)
            valid_indices.append(index)

    def draw(index: int, selected: str) -> LayoutResult:
        return _depict_record_molecule(
            records[index],
            molecules[index],
            seed=seed,
            maxiter=maxiter,
            time_budget=time_budget,
            device=selected,
        )

    if cpu_workers > 1 and len(molecules) > 1:
        process_draw = partial(
            _depict_record_binary, seed=seed, maxiter=maxiter, time_budget=time_budget, device=device
        )

        def pack(index: int) -> tuple[type["ChemicalRecord"], dict[str, Any], bytes]:
            record = records[index]
            metadata = {
                item.name: getattr(record, item.name)
                for item in fields(record)
                if item.init and item.name != "_molecule"
            }
            return type(record), metadata, molecules[index].ToBinary(_MOLECULE_PICKLE_FLAGS)

        layouts = _process_layouts(molecules, pack, process_draw, cpu_workers)
    else:
        layouts = _dispatch_layouts(molecules, device, draw)
    results.update(zip(valid_indices, layouts, strict=True))
    return _expand_batch([results[index] for index in range(len(results))], indices)


def _sequence_reader(input_format: str):
    from peptidecore import from_biln, from_fasta, from_helm, from_sequence

    readers = {"HELM": from_helm, "BILN": from_biln, "FASTA": from_fasta, "sequence": from_sequence}
    try:
        return readers[input_format]
    except KeyError:
        raise ValueError("unsupported_sequence_format") from None


def render_svg(result: LayoutResult, *, width: int | None = 1000, height: int | None = 1000) -> str:
    drawer, _ = _draw_molecule(result, width, height)
    return drawer.GetDrawingText()


def render_png(result: LayoutResult, *, width: int, height: int) -> bytes:
    drawer, _ = _draw_molecule(result, width, height, image_format="png")
    return drawer.GetDrawingText()


def render_drawing(
    result: LayoutResult, *, width: int | None = 1000, height: int | None = 1000
) -> tuple[str, tuple[tuple[float, float], ...]]:
    drawer, molecule = _draw_molecule(result, width, height)
    points = map(drawer.GetDrawCoords, range(molecule.GetNumAtoms()))
    return drawer.GetDrawingText(), tuple((float(point.x), float(point.y)) for point in points)


def render_annotated_png(
    result: LayoutResult, *, width: int, height: int
) -> tuple[bytes, np.ndarray, Chem.Mol]:
    drawer, molecule = _draw_molecule(result, width, height, image_format="png")
    points = [drawer.GetDrawCoords(i) for i in range(molecule.GetNumAtoms())]
    coordinates = np.array([(point.x, point.y) for point in points])
    return drawer.GetDrawingText(), coordinates, molecule


def _draw_overpass(drawer, a, b, fraction):
    start, end = drawer.GetDrawCoords(a), drawer.GetDrawCoords(b)
    axis = np.array([end.x - start.x, end.y - start.y])
    center = np.array([start.x, start.y]) + fraction * axis
    width = drawer.drawOptions().bondLineWidth
    unit = axis / np.linalg.norm(axis)
    for color, stroke, length in ((1., 3., 1.5), (0., 1., 2.5)):
        drawer.SetColour((color, color, color))
        drawer.SetLineWidth(width * stroke)
        delta = length * width * unit
        drawer.DrawLine(Point2D(*(center - delta)), Point2D(*(center + delta)), True)


def _draw_molecule(
    result: LayoutResult, width: int | None, height: int | None, *,
    image_format: Literal["png", "svg"] = "svg",
) -> tuple[rdMolDraw2D.MolDraw2D, Chem.Mol]:
    if not result.accepted:
        raise ValueError("layout_failed_geometry_qa")
    if width is None and height is None:
        drawer = rdMolDraw2D.MolDraw2DSVG(-1, -1)
    elif width is None or height is None or width < 1 or height < 1:
        raise ValueError("image dimensions must both be positive or both be None")
    else:
        renderer = rdMolDraw2D.MolDraw2DCairo if image_format == "png" else rdMolDraw2D.MolDraw2DSVG
        drawer = renderer(width, height)
    work = rdMolDraw2D.PrepareMolForDrawing(result.molecule, kekulize=True, addChiralHs=False)
    options = drawer.drawOptions()
    bond_pixels = 30.0
    if width is None or height is None:
        options.scalingFactor = 1.2
    else:
        coordinates = work.GetConformer().GetPositions()[:, :2]
        if result.report.get("engine") == "source_pose":
            scale = float((np.array([width, height]) / np.maximum(np.ptp(coordinates, axis=0), 30.0)).min())
        else:
            options.rotate, scale = _drawing_orientation(coordinates, width, height)
        bond_pixels = min(bond_pixels, 0.84 * bond_pixels * scale)
    options.fixedBondLength = 1
    _apply_drawing_style(options, bond_pixels)
    drawer.DrawMolecule(work)
    if "overpass" in result.report:
        _draw_overpass(drawer, *result.report["overpass"])
    drawer.FinishDrawing()
    return drawer, work


def render_linear_peptide(molecule: Chem.Mol, *, width: int, height: int, image_format: Literal["png", "svg"]):
    from rdkit.Chem import rdCoordGen, rdDepictor

    work = Chem.Mol(molecule)
    rdCoordGen.AddCoords(work)
    rdDepictor.NormalizeDepiction(work, canonicalize=1, scaleFactor=1.5)
    positions = work.GetConformer().GetPositions()[:, :2]
    spans = np.ptp(positions, axis=0) + 3
    bond_pixels = 1.5 * min(width / spans[0], height / spans[1])
    return render_small_molecule(
        work, width=width, height=height, image_format=image_format, bond_pixels=min(30, bond_pixels),
    )


def _fitted_bond_pixels(molecule: Chem.Mol, width: int, height: int, limit: float) -> float:
    positions = molecule.GetConformer().GetPositions()[:, :2]
    edges = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in molecule.GetBonds()]
    if not edges:
        return limit
    start, end = np.asarray(edges).T
    lengths = np.linalg.norm(positions[start] - positions[end], axis=1)
    lengths = lengths[lengths > 1e-6]
    if not lengths.size:
        return limit
    span = np.ptp(positions, axis=0) / np.median(lengths)
    return min(limit, 0.86 * width / (span[0] + 1), 0.86 * height / (span[1] + 1))


def render_small_molecule(
    molecule: Chem.Mol,
    *,
    width: int,
    height: int,
    atom_labels: dict[int, str] | None = None,
    bond_pixels: float = 30.0,
    image_format: Literal["png", "svg"] = "png",
    highlight_atoms: Sequence[int] = (),
) -> bytes | str:
    if not molecule.GetNumConformers() or molecule.GetConformer().Is3D():
        raise ValueError("small molecule drawing requires a planar conformer")
    work = Chem.Mol(molecule)
    for index, label in (atom_labels or {}).items():
        work.GetAtomWithIdx(index).SetProp("_source_render_label", label)
    if any(group.GetProp("TYPE") == "SUP" for group in Chem.GetMolSubstanceGroups(work)):
        work = rdAbbreviations.CondenseAbbreviationSubstanceGroups(work)
        work.UpdatePropertyCache(strict=False)
    try:
        work = rdMolDraw2D.PrepareMolForDrawing(work, addChiralHs=False)
    except ValueError:
        work = rdMolDraw2D.PrepareMolForDrawing(work, kekulize=False, addChiralHs=False)
    renderer = rdMolDraw2D.MolDraw2DSVG if image_format == "svg" else rdMolDraw2D.MolDraw2DCairo
    drawer = renderer(width, height)
    options = drawer.drawOptions()
    _apply_drawing_style(options, _fitted_bond_pixels(work, width, height, bond_pixels))
    for atom in work.GetAtoms():
        if atom.HasProp("_source_render_label"):
            options.atomLabels[atom.GetIdx()] = atom.GetProp("_source_render_label")
    highlight = sorted({int(index) for index in highlight_atoms if 0 <= int(index) < work.GetNumAtoms()})
    if highlight:
        options.setHighlightColour(ATOM_HIGHLIGHT_COLOUR)
        drawer.DrawMolecule(work, highlightAtoms=highlight)
    else:
        drawer.DrawMolecule(work)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _apply_drawing_style(options, bond_pixels: float) -> None:
    options.useBWAtomPalette()
    options.fixedFontSize = max(3, round(0.60 * bond_pixels))
    options.bondLineWidth = max(1.0, min(1.8, 0.065 * bond_pixels))
    options.multipleBondOffset = 0.15
    options.singleColourWedgeBonds = True
    options.additionalAtomLabelPadding = 0.06
    options.padding = 0.07
    options.prepareMolsBeforeDrawing = False


def _drawing_orientation(coordinates: np.ndarray, width: int, height: int) -> tuple[float, float]:
    canvas = np.array([width, height])
    spans = np.maximum(np.ptp(coordinates, axis=0), 30.0)
    upright = float((canvas / spans).min())
    turned = float((canvas / spans[::-1]).min())
    rotation, scale = (90.0, turned) if turned > upright else (0.0, upright)
    if scale >= 1 / 0.84:
        return rotation, scale

    centered = coordinates - coordinates.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    x, y = axes[:, -1]
    principal = (math.degrees(math.atan2(y, x)) + 90) % 180 - 90
    minimum_scale = scale * 1.10
    for angle in (principal, principal + 90):
        theta = math.radians(angle)
        cosine, sine = math.cos(theta), math.sin(theta)
        rotated = coordinates @ np.array([[cosine, -sine], [sine, cosine]])
        spans = np.maximum(np.ptp(rotated, axis=0), 30.0)
        candidate = float((canvas / spans).min())
        if candidate > max(minimum_scale, scale):
            rotation, scale = angle, candidate
    return rotation, scale
