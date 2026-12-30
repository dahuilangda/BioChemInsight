import argparse
import gc
import hashlib
import ctypes
import os
from pathlib import Path
from typing import List

import cv2
import torch
import numpy as np
from rdkit import Chem

from .dataset import get_transforms
from .components import Encoder, Decoder, draftable_decode
from .confidence import (
    DecodeConfidence,
    decode_statistics,
    pose_matrix,
    view_to_page,
    rotate_page,
    rotation_matrix,
    same_structure,
    to_atom_box,
)
from .chemical import convert_graph_to_smiles, draft_molblock
from .tokenization import get_tokenizer
from .image_pose import project_atoms, transform_with_pose
from .stereo_head import accepts_stereo_extension, chartok_stereo_extension, load_stereo_head, propose_stereo


LONG_GRAPH_ATOMS = 128
INK_CONTRAST = 64
BLANK_IMAGE_ISSUE = "molnextr_blank_image"


def has_ink(image):
    limit = INK_CONTRAST * (np.iinfo(image.dtype).max / 255 if image.dtype.kind in "ui" else 1 / 255)
    image = np.ascontiguousarray(image)
    low = cv2.reduce(cv2.reduce(image, 0, cv2.REDUCE_MIN), 1, cv2.REDUCE_MIN).ravel()
    high = cv2.reduce(cv2.reduce(image, 0, cv2.REDUCE_MAX), 1, cv2.REDUCE_MAX).ravel()
    mean = np.asarray(cv2.mean(image))[:low.size]
    return bool(((mean - low) > limit).any() or ((high - mean) > limit).any())


def is_long_graph(prediction):
    return (prediction.get("decode_atom_count") or 0) > LONG_GRAPH_ATOMS


def long_graph_issue(prediction, smiles):
    if not is_long_graph(prediction) or prediction.get("decode_quality_issue"):
        return None
    graph = Chem.MolFromSmiles(smiles) if smiles else None
    if graph is None:
        return "molnextr_invalid_long_graph"
    if len(Chem.GetMolFrags(graph)) > 1:
        return "molnextr_disconnected_long_graph"
    return None


def long_graph_draft(prediction, issue):
    if not issue:
        return ''
    chartok = prediction['chartok_coords']
    return draft_molblock(chartok['coords'], chartok['symbols'], prediction['edges'])


def decode_draft(prediction):
    issue = prediction.get('decode_quality_issue')
    chartok = prediction.get('chartok_coords') or {}
    if not draftable_decode(issue) or 'edges' not in prediction or not chartok.get('symbols'):
        return ''
    return draft_molblock(chartok['coords'], chartok['symbols'], prediction['edges'])


def _pad_chartok_for_sep(module, states):
    import torch
    out_layer_keys = (
        "chartok_coords.output_layer.weight",
        "chartok_coords.output_layer.bias",
    )
    for name, param in module.named_parameters():
        is_out = any(name == k or name.endswith("." + k) for k in out_layer_keys)
        is_emb = (
            "chartok_coords" in name
            and "emb_luts" in name
            and name.endswith(".weight")
        )
        if not (is_out or is_emb):
            continue
        st = states.get(name)
        if st is None or st.dim() < 1:
            continue
        if st.shape[0] == param.shape[0] - 1:
            pad = (st[2:3]).clone()
            states[name] = torch.cat([st, pad], dim=0)
    return states


def sampler_agrees(saved, module):
    return ({key.replace('module.', '') for key in saved if 'atom_refiner.' in key}
            == {key for key in module if key.startswith('atom_refiner.')})


def loading(module, module_states):
    def remove_prefix(state_dict):
        return {k.replace('module.', ''): v for k, v in state_dict.items()}
    states = remove_prefix(module_states)
    states = _pad_chartok_for_sep(module, states)
    missing_keys, unexpected_keys = module.load_state_dict(states, strict=False)
    return missing_keys

BOND_TYPES = ["", "single", "double", "triple", "aromatic", "solid wedge", "dashed wedge"]
DEFAULT_PREPROCESS_LONG_EDGE = 512
DEFAULT_MAX_INFERENCE_BATCH_SIZE = 1
_LIBC = None


def _trim_process_memory():
    global _LIBC
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if os.name != "posix":
        return
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL("libc.so.6")
        _LIBC.malloc_trim(0)
    except Exception:
        pass


def resize_small_image_to_long_edge(image, target_long_edge=DEFAULT_PREPROCESS_LONG_EDGE):
    if image is None:
        return image
    height, width = image.shape[:2]
    long_edge = max(height, width)
    if long_edge <= 0 or long_edge >= target_long_edge:
        return image
    scale = target_long_edge / long_edge
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    return cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)


class MolnextrModel:
    def __init__(
        self,
        model_path,
        device=None,
        postprocess_workers=1,
        preprocess_long_edge=DEFAULT_PREPROCESS_LONG_EDGE,
        max_inference_batch_size=DEFAULT_MAX_INFERENCE_BATCH_SIZE,
        stereo_head_path=None,
        confidence_path=None,
        *,
        repair_graph=True,
    ):
        model_states = torch.load(model_path, map_location=torch.device('cpu'))
        args = self._get_args(model_states['args'])
        local_image_edges = any(
            name.removeprefix("module.").startswith("decoder.edges.local_image.")
            for name in model_states["decoder"]
        )
        if getattr(args, 'atom_history', False) and (
            set(args.formats) != {'chartok_coords', 'edges'} or not args.encoder.startswith('swin')
        ):
            raise ValueError('Atom history requires Swin and chartok_coords with edges')
        if local_image_edges != bool(getattr(args, "local_image_edges", False)):
            raise ValueError("MolNexTR local image bond configuration and weights disagree")
        segment_weights = any(
            name.removeprefix("module.").startswith("decoder.edges.segment_head.")
            for name in model_states["decoder"]
        )
        if segment_weights != bool(getattr(args, "bond_segment_neighbors", 0)):
            raise ValueError("MolNexTR bond segment configuration and weights disagree")
        offset_weights = any(
            name.removeprefix("module.").startswith("atom_pose.offset.") for name in model_states["decoder"]
        )
        if offset_weights != (getattr(args, "atom_pose_mode", "") == "spatial_offset"):
            raise ValueError("MolNexTR atom pose offset configuration and weights disagree")
        fine_pose_weights = any(
            name.removeprefix("module.").startswith("atom_pose.fine_projection.") for name in model_states["decoder"]
        )
        if fine_pose_weights != bool(getattr(args, "atom_pose_fine_grid", False)):
            raise ValueError("MolNexTR fine atom pose configuration and weights disagree")
        if local_image_edges and (
            args.continuous_coords or not {"chartok_coords", "edges"}.issubset(args.formats)
            or not args.encoder.startswith("swin")
        ):
            raise ValueError("Local image-conditioned bonds require Swin and discrete atom coordinates")
        if (
            getattr(args, "atom_pose_head", False)
            and getattr(args, "atom_pose_mode", "") in ("spatial", "spatial_offset")
            and not args.encoder.startswith("swin")
        ):
            raise ValueError("Spatial atom pose requires a Swin encoder")
        if device is None:
            device = torch.device('cpu')
        self.device = device
        self.postprocess_workers = max(1, int(postprocess_workers or 1))
        self.preprocess_long_edge = 0 if local_image_edges else max(0, int(preprocess_long_edge or 0))
        self.max_inference_batch_size = max(1, int(max_inference_batch_size or 1))
        self._args = args
        self.repair_graph = repair_graph and getattr(args, 'repair_graph', True)
        self.tokenizer = get_tokenizer(args)
        self.encoder, self.decoder = self._get_model(args, self.tokenizer, self.device, model_states)
        self.stereo_head = None
        if stereo_head_path:
            self.stereo_head = load_stereo_head(stereo_head_path, model_path, self.decoder.decoder['edges'])
        self.confidence = None
        if confidence_path:
            self.confidence = DecodeConfidence.load(confidence_path, model_path)
        self.transform = get_transforms(
            args.input_size, args.input_size, augment=False,
            crop_pad=5 if local_image_edges else 50,
        )

    def _get_args(self, args_states=None):
        parser = argparse.ArgumentParser()
        parser.add_argument('--encoder', type=str, default='swin_base')
        parser.add_argument('--decoder', type=str, default='transformer')
        parser.add_argument('--trunc_encoder', action='store_true')
        parser.add_argument('--no_pretrained', action='store_true')
        parser.add_argument('--use_checkpoint', action='store_true', default=True)
        parser.add_argument('--dropout', type=float, default=0.5)
        parser.add_argument('--embed_dim', type=int, default=256)
        parser.add_argument('--enc_pos_emb', action='store_true')
        group = parser.add_argument_group("transformer_options")
        group.add_argument("--dec_num_layers", help="No. of layers in transformer decoder", type=int, default=6)
        group.add_argument("--dec_hidden_size", help="Decoder hidden size", type=int, default=256)
        group.add_argument("--dec_attn_heads", help="Decoder no. of attention heads", type=int, default=8)
        group.add_argument("--dec_num_queries", type=int, default=128)
        group.add_argument("--hidden_dropout", help="Hidden dropout", type=float, default=0.1)
        group.add_argument("--attn_dropout", help="Attention dropout", type=float, default=0.1)
        group.add_argument("--max_relative_positions", help="Max relative positions", type=int, default=0)
        parser.add_argument('--continuous_coords', action='store_true')
        parser.add_argument('--compute_confidence', action='store_true')
        parser.add_argument('--input_size', type=int, default=384)
        parser.add_argument('--vocab_file', type=str, default=None)
        parser.add_argument('--coord_bins', type=int, default=64)
        parser.add_argument('--sep_xy', action='store_true', default=True)

        args = parser.parse_args([])
        if args_states:
            for key, value in args_states.items():
                args.__dict__[key] = value
        if args.vocab_file and not Path(args.vocab_file).exists():
            vocab_name = Path(args.vocab_file).name
            local_vocab = Path(__file__).resolve().parent / "vocab" / vocab_name
            if local_vocab.exists():
                args.vocab_file = str(local_vocab)
        return args

    def _get_model(self, args, tokenizer, device, states):
        encoder = Encoder(args, pretrained=False)
        args.encoder_dim = encoder.n_features
        decoder = Decoder(args, tokenizer)

        missing_encoder = loading(encoder, states['encoder'])
        if missing_encoder:
            raise ValueError('Incomplete encoder weights: ' + ', '.join(missing_encoder[:5]))
        missing = loading(decoder, states['decoder'])
        if any(key.startswith('decoder.edges.local_image.') for key in missing):
            raise ValueError('Incomplete local image bond weights')
        if any(key.startswith('decoder.edges.segment_head.') for key in missing):
            raise ValueError('MolNexTR bond segment weights are incomplete')
        has_history = any('.history.' in key for key in states['decoder'])
        if has_history != bool(getattr(args, 'atom_history', False)):
            raise ValueError('Atom history configuration and weights disagree')
        if any('.history.' in key for key in missing):
            raise ValueError('Incomplete atom history weights')
        has_refinement = any('.atom_refinement.' in key for key in states['decoder'])
        if has_refinement != bool(getattr(args, 'atom_refinement', False)):
            raise ValueError('Atom refinement configuration and weights disagree')
        if any('.atom_refinement.' in key for key in missing):
            raise ValueError('Incomplete atom refinement weights')
        if (not sampler_agrees(states['decoder'], decoder.state_dict())
                or any(key.startswith('atom_refiner.') for key in missing)):
            raise ValueError('Atom refiner configuration and weights disagree')
        has_density = any('.density.' in key for key in states['decoder'])
        if has_density != bool(getattr(args, 'graph_density', False)):
            raise ValueError('Graph density configuration and weights disagree')
        if any('.density.' in key for key in missing):
            raise ValueError('Incomplete graph density weights')
        has_pointer = any('.pointer.' in key for key in states['decoder'])
        if has_pointer != bool(getattr(args, 'atom_pointer', False)):
            raise ValueError('Atom pointer configuration and weights disagree')
        if any('.pointer.' in key for key in missing):
            raise ValueError('Incomplete atom pointer weights')
        has_transition = any('.transition.' in key for key in states['decoder'])
        if has_transition != bool(getattr(args, 'atom_transition', False)):
            raise ValueError('Atom transition configuration and weights disagree')
        adaptive = any('.transition.strength.' in key for key in states['decoder'])
        if adaptive != bool(getattr(args, 'adaptive_transition', False)):
            raise ValueError('Transition strength configuration and weights disagree')
        coverage = any('.transition.coordinates.' in key for key in states['decoder'])
        if coverage != bool(getattr(args, 'transition_coverage', False)):
            raise ValueError('Transition coverage configuration and weights disagree')
        forecast = any('.transition.forecast.' in key for key in states['decoder'])
        if forecast != bool(getattr(args, 'bond_forecast', False)):
            raise ValueError('Bond forecast configuration and weights disagree')
        affinity = any('.transition.affinity.' in key for key in states['decoder'])
        if affinity != bool(getattr(args, 'bond_affinity', False)):
            raise ValueError('Bond affinity configuration and weights disagree')
        symbols = any('.transition.affinity.symbols.' in key for key in states['decoder'])
        if symbols != bool(getattr(args, 'endpoint_symbols', False)):
            raise ValueError('Endpoint symbol configuration and weights disagree')
        continuation = any('.transition.affinity.continuation.' in key for key in states['decoder'])
        if continuation != bool(getattr(args, 'bond_continuation', False)):
            raise ValueError('Bond continuation configuration and weights disagree')
        neighborhood = any('.neighborhood.' in key for key in states['decoder'])
        if neighborhood != bool(getattr(args, 'bond_neighborhood', False)):
            raise ValueError('Bond neighborhood configuration and weights disagree')
        bond_coverage = any('.neighborhood.coverage.' in key for key in states['decoder'])
        if bond_coverage != bool(getattr(args, 'bond_coverage', False)) or (bond_coverage and not neighborhood):
            raise ValueError('Bond coverage configuration and weights disagree')
        calibrated = any('.neighborhood.response.' in key for key in states['decoder'])
        if calibrated != bool(getattr(args, 'coordinate_gain', False)) or (calibrated and not neighborhood):
            raise ValueError('Coordinate gain configuration and weights disagree')
        branch = any('.neighborhood.branch.' in key for key in states['decoder'])
        response = any('.neighborhood.branch_response.' in key for key in states['decoder'])
        if branch != bool(getattr(args, 'branch_decoder', False)) or (branch and not calibrated):
            raise ValueError('Branch decoder configuration and weights disagree')
        if response != branch or response != bool(getattr(args, 'branch_calibrated', False)):
            raise ValueError('Branch gain configuration and weights disagree')
        binding = any('.neighborhood.binding.' in key for key in states['decoder'])
        gain = any('.neighborhood.binding_response.' in key for key in states['decoder'])
        if binding != bool(getattr(args, 'atom_binding', False)) or binding != gain:
            raise ValueError('Atom binding configuration and weights disagree')
        if any('.neighborhood.' in key for key in missing):
            raise ValueError('Incomplete bond neighborhood weights')
        if any('.transition.' in key for key in missing):
            raise ValueError('Incomplete atom transition weights')
        domain = any('.domain.' in key for key in states['decoder'])
        if domain != bool(getattr(args, 'domain_adapter', False)):
            raise ValueError('Domain adapter configuration and weights disagree')
        if any('.domain.' in key for key in missing):
            raise ValueError('Incomplete domain adapter weights')
        has_context = any('.long_context.' in key for key in states['decoder'])
        if has_context != (getattr(args, 'long_context_start', None) is not None):
            raise ValueError('Long-context configuration and weights disagree')
        if any('.long_context.' in key for key in missing):
            raise ValueError('Incomplete long-context decoder weights')
        if decoder.atom_pose is not None and any(key.startswith('atom_pose.') for key in missing):
            raise ValueError('Incomplete spatial atom pose weights')

        if decoder.markush_position is not None and any(key.startswith('markush_position.') for key in missing):
            raise ValueError('Incomplete Markush position weights')

        encoder.to(device)
        decoder.to(device)
        encoder.eval()
        decoder.eval()
        return encoder, decoder

    def predict_images(
        self,
        input_images: List,
        return_atoms_bonds=False,
        return_confidence=False,
        batch_size=16,
        beam_size: int = 1,
        n_best: int = 1,
        return_image_pose=False,
        recover_chartok_stereo: bool = False,
        unique_pose_cells: bool = False,
        return_statistics: bool = False,
        return_graph: bool = False,
        *,
        review: bool = True,
    ):
        device = self.device
        outputs = []
        compute = return_confidence or return_statistics
        self.decoder.compute_confidence = compute
        scored = self.confidence is not None and return_confidence
        internal_batch_size = min(max(1, int(batch_size or 1)), self.max_inference_batch_size)
        source_images = [
            (image.shape[:2], hashlib.sha256(np.ascontiguousarray(image)).hexdigest())
            for image in input_images
        ] if return_image_pose else []
        original_images = list(input_images)
        inkless = [not has_ink(image) for image in original_images]
        input_images = [
            resize_small_image_to_long_edge(image, self.preprocess_long_edge)
            for image in input_images
        ]

        for idx in range(0, len(input_images), internal_batch_size):
            batch_images = input_images[idx:idx+internal_batch_size]
            if return_image_pose:
                transformed, poses = zip(*(
                    transform_with_pose(self.transform, image, source_images[idx + j][0])
                    for j, image in enumerate(batch_images)
                ))
                images = [item['image'] for item in transformed]
            else:
                images = [self.transform(image=image, keypoints=[])['image'] for image in batch_images]
            images = torch.stack(images, dim=0).to(device)
            with torch.inference_mode():
                features, hiddens = self.encoder(images)
                pose_head = getattr(self.decoder, "atom_pose", None) if return_image_pose else None
                position_head = getattr(self.decoder, "markush_position", None) if return_image_pose else None
                return_hidden = any(head is not None for head in (self.stereo_head, pose_head, position_head))
                batch_predictions = self.decoder.decode(
                    features, hiddens, return_atom_hidden=return_hidden,
                    unique_pose_cells=unique_pose_cells, compute_confidence=compute,
                )
                for item_index, prediction in enumerate(batch_predictions):
                    if inkless[idx + item_index]:
                        prediction.update(decode_quality_issue=BLANK_IMAGE_ISSUE, decode_atom_count=0)
                if return_hidden:
                    pose_images = (
                        pose_head.image_features(hiddens[1], hiddens[0])
                        if pose_head is not None and not self.decoder.pose_conditioned_edges else None
                    )
                    for image_index, prediction in enumerate(batch_predictions):
                        hidden = prediction.pop('_decoder_atom_hidden', None)
                        edge_pose = prediction.pop('_decoder_edge_pose', None)
                        if hidden is None or prediction.get('decode_quality_issue'):
                            continue
                        if self.stereo_head is not None:
                            proposal = propose_stereo(self.stereo_head, hidden, prediction['edges'])
                            if proposal is not None:
                                prediction['_stereo_proposal'] = proposal
                        chartok = prediction['chartok_coords']
                        atom_order = tuple(chartok['symbols']), tuple(map(tuple, chartok['coords']))
                        if position_head is not None:
                            prediction['_markush_positions'] = atom_order, position_head(hidden)
                        if pose_head is not None:
                            if edge_pose is None:
                                edge_pose = pose_head(hidden, pose_images[image_index], unique=unique_pose_cells)
                            prediction['_spatial_atom_pose'] = (*atom_order, edge_pose.tolist())
            valid_items = [
                (item_index, pred)
                for item_index, pred in enumerate(batch_predictions)
                if not pred.get("decode_quality_issue")
            ]
            smiles_by_index = {item_index: "" for item_index in range(len(batch_predictions))}
            molblock_by_index = {item_index: "" for item_index in range(len(batch_predictions))}
            quality_issues_by_index = {item_index: [] for item_index in range(len(batch_predictions))}
            if valid_items:
                smiles_list, molblock_list, graph_quality_issues, graph_quality_notes = self._graph_results(
                    valid_items, batch_images, return_confidence)
                for (item_index, _), smiles, molfile, issue, notes in zip(
                    valid_items, smiles_list, molblock_list, graph_quality_issues,
                    graph_quality_notes,
                ):
                    pred = batch_predictions[item_index]
                    molblock_by_index[item_index] = molfile
                    quality_issues_by_index[item_index].extend(notes)
                    if issue:
                        quality_issues_by_index[item_index].append(issue)
                    else:
                        smiles_by_index[item_index] = smiles
            retry = [(item_index, pred) for item_index, pred in valid_items
                     if not smiles_by_index[item_index] and pred.get('long_graph_gate')
                     and not is_long_graph(pred)]
            if retry:
                recovered = self._decode_without_heads(
                    retry, features, hiddens, batch_images, unique_pose_cells, compute)
                for item_index, (pred, smiles, molfile, notes_) in recovered.items():
                    pred['decoder_fallback'] = 'base'
                    batch_predictions[item_index] = pred
                    smiles_by_index[item_index] = smiles
                    molblock_by_index[item_index] = molfile
                    quality_issues_by_index[item_index] = notes_
            confidences = [None] * len(batch_predictions)
            if scored or return_statistics:
                confidences = self._confidences(
                    batch_predictions, smiles_by_index, quality_issues_by_index,
                    original_images[idx:idx + internal_batch_size], batch_images,
                    poses if return_image_pose else None, review=review and return_confidence)
                self._apply_view_replacements(
                    confidences, batch_predictions, smiles_by_index, molblock_by_index,
                    quality_issues_by_index, batch_images)
            for item_index, pred in enumerate(batch_predictions):
                smiles = smiles_by_index[item_index]
                molfile = molblock_by_index[item_index]
                issue = long_graph_issue(pred, smiles)
                draft = long_graph_draft(pred, issue) or decode_draft(pred)
                if issue:
                    pred["decode_quality_issue"] = issue
                    smiles, molfile = "", ""
                recovered = None
                if recover_chartok_stereo and smiles and not pred.get("decode_quality_issue"):
                    recovered = chartok_stereo_extension(smiles, molfile, pred["chartok_coords"]["smiles"])
                    if recovered is not None:
                        smiles, molfile = recovered
                pred_dict = {"predicted_smiles": smiles, "predicted_molfile": molfile}
                if not smiles and (molblock_by_index[item_index] or draft):
                    pred_dict["draft_molblock"] = molblock_by_index[item_index] or draft
                if recovered is not None:
                    pred_dict["chartok_stereo_recovered"] = True
                if quality_issues_by_index[item_index]:
                    pred_dict["quality_issues"] = quality_issues_by_index[item_index]
                for _meta_key in (
                    "confidence",
                    "decoder_fallback",
                ):
                    if _meta_key in pred:
                        pred_dict[_meta_key] = pred[_meta_key]
                if return_graph:
                    pred_dict["decoded_graph"] = pred
                if pred.get("decode_quality_issue"):
                    pred_dict["quality_issues"] = [pred["decode_quality_issue"]]
                    pred_dict["decode_atom_count"] = pred.get("decode_atom_count")
                    if scored:
                        pred_dict["confidence"] = 0.0
                    outputs.append(pred_dict)
                    continue
                if return_image_pose:
                    pose = poses[item_index]
                    chartok = pred['chartok_coords']
                    symbols, coords = chartok['symbols'], chartok['coords']
                    spatial = pred.get('_spatial_atom_pose')
                    coordinate_source = 'chartok'
                    refiner = pred.get('_atom_refiner')
                    if refiner is not None:
                        coords = chartok['_refined_coords']
                        coordinate_source = 'atom_refiner'
                    if spatial is not None and spatial[:2] == (tuple(symbols), tuple(map(tuple, coords))):
                        coords = spatial[2]
                        coordinate_source = 'spatial_atom_pose'
                    positions = pred.get('_markush_positions')
                    position_payload = (
                        {'markush_positions': positions[1]}
                        if positions is not None and positions[0] == (tuple(symbols), tuple(map(tuple, chartok['coords'])))
                        else {}
                    )
                    if refiner is not None:
                        position_payload['refined'] = refiner['trusted']
                        position_payload['coordinate_spread'] = [
                            max(spread) * self._args.input_size for spread in refiner['spread']]
                    symbol_count = len(symbols)
                    pred_dict['input_pixel_projection'] = {
                        **position_payload,
                        'coordinate_source': coordinate_source,
                        **pose, 'coordinate_alignment_verified': False,
                        'bonds': [
                            {'endpoints': [i, j], 'bond_type': BOND_TYPES[pred['edges'][i][j]]}
                            for i in range(symbol_count)
                            for j in range(i + 1, symbol_count)
                            if pred['edges'][i][j]
                        ],
                        'rgb_sha256': source_images[idx + item_index][1],
                        'atoms': [
                            {**point, 'atom_symbol': symbol}
                            for point, symbol in zip(
                                project_atoms(pose, coords),
                                symbols,
                                strict=True,
                            )
                        ],
                    }
                if return_atoms_bonds:
                    coords = pred['chartok_coords']['coords']
                    symbols = pred['chartok_coords']['symbols']
                    atom_list = []
                    for i, (symbol, coord) in enumerate(zip(symbols, coords)):
                        atom_dict = {"atom_number":f"{i}", "atom_symbol": symbol, "coords":(round(coord[0],3),round(coord[1],3))}
                        if return_confidence:
                            atom_dict["confidence"] = pred['chartok_coords']['atom_scores'][i]
                        atom_list.append(atom_dict)
                    pred_dict["atom_sets"] = atom_list
                    bond_list = []
                    num_atoms = len(symbols)
                    for i in range(num_atoms-1):
                        for j in range(i+1, num_atoms):
                            bond_type_int = pred['edges'][i][j]
                            if bond_type_int != 0:
                                bond_type_str = BOND_TYPES[bond_type_int]
                                bond_dict = {"atom_number":f"{i}","bond_type": bond_type_str, "endpoints": (i, j)}
                                if return_confidence:
                                    bond_dict["confidence"] = pred["edge_scores"].get((i, j))
                                bond_list.append(bond_dict)
                    pred_dict["bond_sets"] = bond_list
                if scored:
                    pred_dict["confidence"] = confidences[item_index][0]
                if return_statistics and confidences[item_index][1] is not None:
                    pred_dict["decode_statistics"] = confidences[item_index][1]
                if confidences[item_index] and confidences[item_index][2] is not None:
                    pred_dict["view_replacement"] = {"angle": confidences[item_index][2]["angle"],
                                                     "converted": confidences[item_index][2]["converted"]}
                outputs.append(pred_dict)
            del batch_images, images, features, hiddens
            for decoder in self.decoder.decoder.values():
                if hasattr(decoder, "decoder") and hasattr(decoder.decoder, "state"):
                    decoder.decoder.state["cache"] = None
                    decoder.decoder.state["src"] = None
            del batch_predictions, smiles_by_index, molblock_by_index, quality_issues_by_index
        del input_images
        _trim_process_memory()
        return outputs

    def _decode_without_heads(self, items, features, hiddens, batch_images, unique_pose_cells, compute):
        rows = [item_index for item_index, _ in items]
        with torch.inference_mode():
            again = self.decoder.decode(
                features[rows], tuple(hidden[rows] for hidden in hiddens),
                unique_pose_cells=unique_pose_cells, compute_confidence=compute, heads=False)
        retried = [(item_index, pred) for (item_index, _), pred in zip(items, again, strict=True)
                   if not pred.get('decode_quality_issue')]
        if not retried:
            return {}
        smiles_list, molblock_list, issues, notes = self._graph_results(retried, batch_images, True)
        return {item_index: (pred, smiles, molfile, list(notes_))
                for (item_index, pred), smiles, molfile, issue, notes_ in zip(
                    retried, smiles_list, molblock_list, issues, notes, strict=True)
                if smiles and not issue}

    def _graph_results(self, items, batch_images, return_confidence):
        node_coords = [pred['chartok_coords']['coords'] for _, pred in items]
        node_symbols = [pred['chartok_coords']['symbols'] for _, pred in items]
        edges = [pred['edges'] for _, pred in items]
        images = [batch_images[item_index] for item_index, _ in items]
        smiles_list, molblock_list, _, issues, notes = convert_graph_to_smiles(
            node_coords,
            node_symbols,
            edges,
            images=images,
            num_workers=self.postprocess_workers,
            return_notes=True,
            repair=self.repair_graph,
        )
        revision = [index for index, (_, pred) in enumerate(items)
                    if '_stereo_proposal' in pred and not issues[index]]
        if revision:
            revised, revised_blocks, _, revised_issues, revised_notes = convert_graph_to_smiles(
                [node_coords[index] for index in revision],
                [node_symbols[index] for index in revision],
                [items[index][1]['_stereo_proposal'][0] for index in revision],
                images=[images[index] for index in revision],
                num_workers=self.postprocess_workers,
                return_notes=True,
                repair=self.repair_graph,
            )
            smiles_list, molblock_list, notes = list(smiles_list), list(molblock_list), list(notes)
            for index, smiles, block, issue, block_notes in zip(
                    revision, revised, revised_blocks, revised_issues, revised_notes, strict=True,
            ):
                if not issue and block and accepts_stereo_extension(smiles_list[index], smiles):
                    smiles_list[index], molblock_list[index] = smiles, block
                    notes[index] = list(dict.fromkeys((*notes[index], *block_notes)))
                    pred = items[index][1]
                    pred['edges'], scores = pred['_stereo_proposal']
                    if return_confidence:
                        pred['edge_scores'].update(scores)
        return smiles_list, molblock_list, issues, notes

    def _view_replacement(self, reading, angle, image, batch_image, pose):
        graph = reading.get("decoded_graph")
        if graph is None:
            return None
        if pose is None:
            _, pose = transform_with_pose(self.transform, batch_image, image.shape[:2])
        rotation = rotation_matrix(image.shape, angle)
        frame = (pose_matrix(pose), pose_matrix(reading["input_pixel_projection"]))
        chartok = graph["chartok_coords"]
        coords = to_atom_box(view_to_page(chartok["coords"], *frame, rotation)).tolist()
        order = (tuple(chartok["symbols"]), tuple(map(tuple, coords)))
        for name in ("_token_coords", "_refined_coords"):
            if name in chartok:
                chartok[name] = to_atom_box(view_to_page(chartok[name], *frame, rotation)).tolist()
        graph = {**graph, "chartok_coords": {**chartok, "coords": coords}}
        spatial = graph.get("_spatial_atom_pose")
        if spatial is not None:
            graph["_spatial_atom_pose"] = (*order, view_to_page(spatial[2], *frame, rotation).tolist())
        positions = graph.get("_markush_positions")
        if positions is not None:
            graph["_markush_positions"] = (order, positions[1])
        return {"angle": angle, "graph": graph, "smiles": reading.get("predicted_smiles") or "",
                "molblock": reading.get("predicted_molfile") or "", "issues": list(reading.get("quality_issues") or [])}

    def _apply_view_replacements(self, confidences, predictions, smiles, molblocks, issues, batch_images):
        items = [(index, replacement["graph"]) for index, (_, _, replacement) in enumerate(confidences)
                 if replacement is not None]
        if not items:
            return
        for index, graph in items:
            predictions[index] = graph
        fixed_smiles, fixed_blocks, fixed_issues, fixed_notes = self._graph_results(items, batch_images, True)
        tokenizer = self.tokenizer["chartok_coords"]
        for (index, graph), replacement, smiles_, block, issue, notes in zip(
                items, (confidences[index][2] for index, _ in items), fixed_smiles, fixed_blocks, fixed_issues,
                fixed_notes, strict=True,
        ):
            if issue or not same_structure(smiles_, replacement["smiles"]):
                issues[index], smiles[index], molblocks[index] = replacement["issues"], replacement["smiles"], replacement["molblock"]
                replacement["converted"] = False
            else:
                issues[index] = [*notes, *([issue] if issue else [])]
                smiles[index], molblocks[index] = smiles_, block
                replacement["converted"] = True
            confidences[index] = (
                self.confidence.view_replacement[1], decode_statistics(graph, smiles[index], issues[index], tokenizer),
                replacement)

    def _confidences(self, predictions, smiles, issues, images, batch_images, poses=None, review=True):
        head, tokenizer = self.confidence, self.tokenizer["chartok_coords"]
        results = []
        for item_index, prediction in enumerate(predictions):
            if prediction.get("decode_quality_issue") or not prediction["chartok_coords"].get("symbols"):
                results.append((0.0, None, None))
                continue
            smiles_, issues_ = smiles[item_index], issues[item_index]
            statistics = decode_statistics(prediction, smiles_, issues_, tokenizer)
            score = head.score(statistics) if head is not None else 0.0
            if head is not None and is_long_graph(prediction):
                score = head.long_score(score, len(prediction['chartok_coords']['symbols']))
            replacement = None
            if head is not None and review and not is_long_graph(prediction) and head.reviews(score):
                page_type = head.page_type(statistics)
                readings = [
                    self.predict_images(
                        [rotate_page(images[item_index], angle)], return_confidence=True, return_statistics=True,
                        return_image_pose=True, return_graph=True, review=False)[0]
                    for angle in head.view_angles
                ]
                views = [(head.score(reading["decode_statistics"], page_type)
                          if "decode_statistics" in reading else 0.0,
                          same_structure(smiles_, reading.get("predicted_smiles") or "")) for reading in readings]
                score = head.rescore(score, views, page_type)
                if head.replaces(score, [smiles_, *(reading.get("predicted_smiles") or "" for reading in readings)]):
                    for angle, reading in zip(head.view_angles, readings, strict=True):
                        replacement = self._view_replacement(
                            reading, angle, images[item_index], batch_images[item_index],
                            None if poses is None else poses[item_index])
                        if replacement is not None:
                            break
            results.append((score, statistics, replacement))
        return results

    def predict_image_files(
        self,
        image_files: List,
        return_atoms_bonds=False,
        return_confidence=False,
        batch_size=16,
        beam_size: int = 1,
        n_best: int = 1,
        return_image_pose=False,
        recover_chartok_stereo: bool = False,
        unique_pose_cells: bool = False,
    ):
        outputs = []
        requested_batch_size = max(1, int(batch_size or 1))
        file_batch_size = min(requested_batch_size, self.max_inference_batch_size)
        for idx in range(0, len(image_files), file_batch_size):
            input_images = []
            for path in image_files[idx:idx + file_batch_size]:
                image = cv2.imread(path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                input_images.append(image)
            outputs.extend(
                self.predict_images(
                    input_images,
                    return_atoms_bonds=return_atoms_bonds,
                    return_confidence=return_confidence,
                    batch_size=file_batch_size,
                    beam_size=max(1, int(beam_size or 1)),
                    n_best=max(1, int(n_best or 1)),
                    return_image_pose=return_image_pose,
                    recover_chartok_stereo=recover_chartok_stereo,
                    unique_pose_cells=unique_pose_cells,
                )
            )
            del input_images
        return outputs
