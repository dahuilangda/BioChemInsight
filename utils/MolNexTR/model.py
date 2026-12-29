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
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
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


def _markush_config_enabled(config):
    if not isinstance(config, dict):
        return False
    return bool((config.get("structure_conditioning") or {}).get("enabled")) or bool(
        (config.get("attachment_count_head") or {}).get("enabled")
    )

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


def _molblock_backbone_key(molblock):
    if not molblock:
        return ""
    try:
        mol = Chem.MolFromMolBlock(
            str(molblock), sanitize=False, removeHs=False
        )
    except Exception:
        mol = None
    if mol is None:
        return ""
    editable = Chem.RWMol(mol)
    for atom_index in sorted(
        [atom.GetIdx() for atom in editable.GetAtoms() if atom.GetAtomicNum() == 0],
        reverse=True,
    ):
        editable.RemoveAtom(atom_index)
    backbone = editable.GetMol()
    if backbone.GetNumAtoms() == 0:
        return ""
    try:
        Chem.SanitizeMol(backbone)
        return Chem.MolToSmiles(backbone, canonical=True, isomericSmiles=True)
    except Exception:
        return ""


def _molblock_has_only_bonded_dummies(molblock):
    try:
        mol = Chem.MolFromMolBlock(
            str(molblock or ""), sanitize=False, removeHs=False
        )
    except Exception:
        mol = None
    if mol is None:
        return False
    dummies = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
    return bool(dummies and all(atom.GetDegree() > 0 for atom in dummies))


def _molblock_dummy_count(molblock):
    try:
        mol = Chem.MolFromMolBlock(
            str(molblock or ""), sanitize=False, removeHs=False
        )
    except Exception:
        mol = None
    if mol is None:
        return 0
    return int(sum(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()))


def _rollback_attachment_transaction(prediction, reason):
    base = prediction.get("_attachment_set_base_graph")
    if not isinstance(base, dict):
        return
    atom_data = prediction.get("chartok_coords")
    if not isinstance(atom_data, dict):
        return
    atom_data["symbols"] = list(base.get("symbols") or [])
    atom_data["coords"] = [list(point) for point in (base.get("coords") or [])]
    if "atom_scores" in atom_data or base.get("atom_scores"):
        atom_data["atom_scores"] = list(base.get("atom_scores") or [])
    prediction["edges"] = [list(row) for row in (base.get("edges") or [])]
    prediction["edge_scores"] = dict(base.get("edge_scores") or {})
    prediction["decode_atom_count"] = len(atom_data["symbols"])
    base_issue = base.get("decode_quality_issue")
    if base_issue:
        prediction["decode_quality_issue"] = base_issue
    else:
        prediction.pop("decode_quality_issue", None)
    accepted = list(prediction.get("attachment_set_predictions") or [])
    preserved = [item for item in accepted if item.get("action") == "preserve_existing"]
    rolled_back = [
        {**item, "reason": reason, "rolled_back_action": item.get("action")}
        for item in accepted
        if item.get("action") != "preserve_existing"
    ]
    prediction["attachment_set_predictions"] = preserved
    prediction["attachment_set_rejections"] = [
        *(prediction.get("attachment_set_rejections") or []),
        *rolled_back,
    ]
    transaction = dict(prediction.get("attachment_set_transaction") or {})
    transaction.update(
        {
            "status": "rolled_back",
            "reason": str(reason),
            "result_atom_count": len(atom_data["symbols"]),
        }
    )
    prediction["attachment_set_transaction"] = transaction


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
        markush_config_path=None,
        moe_config_path=None,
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
        self.markush_config_path = str(markush_config_path) if markush_config_path else None
        self.markush_config = None
        self.markush_train_model = None
        self.moe_config_path = str(moe_config_path) if moe_config_path else None
        self.moe_config = None
        self._ocr_service = None
        self._ocr_longest_edge = 1820
        self.moe_decoder = None
        self._args = args
        self.repair_graph = repair_graph and getattr(args, 'repair_graph', True)
        self.tokenizer = get_tokenizer(args)
        self.encoder, self.decoder = self._get_model(args, self.tokenizer, self.device, model_states)
        self.stereo_head = None
        if stereo_head_path:
            if self.markush_config_path or self.moe_config_path:
                raise ValueError('Stereo head requires the base graph decoder')
            self.stereo_head = load_stereo_head(stereo_head_path, model_path, self.decoder.decoder['edges'])
        self.confidence = None
        if confidence_path:
            if self.markush_config_path or self.moe_config_path:
                raise ValueError('Confidence head requires the base graph decoder')
            self.confidence = DecodeConfidence.load(confidence_path, model_path)
        self._maybe_load_moe_inference(model_states)
        self.transform = get_transforms(
            args.input_size, args.input_size, augment=False,
            crop_pad=5 if local_image_edges else 50,
        )

    def _maybe_load_moe_inference(self, model_states):
        if not self.moe_config_path:
            return
        from .moe import MoEDecoder, load_moe_config

        config = load_moe_config(self.moe_config_path)
        expert_kind = str(config.get("expert_kind", "lora"))
        if expert_kind not in ("lora", "full_mixture"):
            raise NotImplementedError(
                f"MoE config expert_kind={expert_kind!r} is not supported. Use "
                "'lora' (frozen base + LoRA adapter experts) or 'full_mixture' "
                "(frozen complete decoder + full-decoder specialist, logit mixture)."
            )
        num_experts = int(config.get("num_experts", 3))
        sep_extension_enabled = bool(
            config.get("sep_extension_enabled", False)
        )
        if sep_extension_enabled:
            representation = config.get("attachment_representation") or {}
            contract_errors = []
            if config.get("schema_version") != "molnextr_moe_native_attachment_v5":
                contract_errors.append("schema_version")
            if representation.get("schema_version") != "molnextr_single_attachment_extension_v1":
                contract_errors.append("attachment_representation")
            if representation.get("strict_failure") is not True:
                contract_errors.append("strict_failure")
            if representation.get("fallback") is not False:
                contract_errors.append("fallback")
            if expert_kind != "full_mixture" or num_experts < 3:
                contract_errors.append("fragment_expert")
            if config.get("attachment_set_decode_mode") != "direct_sidecar":
                contract_errors.append("direct_sidecar")
            if bool(config.get("route_fragment_to_base", False)):
                contract_errors.append("route_fragment_to_base")
            if bool(config.get("sidecar_broken_decode_fallback", False)):
                contract_errors.append("sidecar_broken_decode_fallback")
            if bool(config.get("per_bucket_decode_dispatch", False)):
                contract_errors.append("per_bucket_decode_dispatch")
            if bool(config.get("valence_repair_enabled", True)):
                contract_errors.append("valence_repair_enabled")
            if contract_errors:
                raise ValueError(
                    "invalid native attachment v5 inference contract: "
                    + ", ".join(contract_errors)
                )

        encoder_path = config.get("encoder_path")
        if encoder_path:
            encoder_checkpoint = torch.load(encoder_path, map_location="cpu")
            encoder_states = encoder_checkpoint.get(
                "encoder",
                encoder_checkpoint,
            )
            expected_names = set(
                encoder_checkpoint.get("trainable_parameter_names") or []
            )
            if expected_names and expected_names != set(encoder_states):
                raise ValueError(
                    "MolNexTR encoder checkpoint parameter manifest mismatch"
                )
            incompatible = self.encoder.load_state_dict(
                encoder_states,
                strict=False,
            )
            if incompatible.unexpected_keys:
                raise ValueError(
                    "MolNexTR encoder checkpoint has unexpected parameters: "
                    + ", ".join(incompatible.unexpected_keys[:5])
                )

        _base_dnl = int(getattr(self._args, "dec_num_layers", 6) or 6)
        _base_dhs = int(getattr(self._args, "dec_hidden_size", 256) or 256)
        _depth_override = int(config.get("dec_num_layers", 0) or 0)
        if _depth_override > 0:
            self._args.dec_num_layers = _depth_override
        _width_override = int(config.get("dec_hidden_size", 0) or 0)
        if _width_override > 0:
            self._args.dec_hidden_size = _width_override

        moe_decoder = MoEDecoder(
            self._args,
            self.tokenizer,
            num_experts=num_experts,
            expert0_dec_num_layers=(
                _base_dnl if (_depth_override or _width_override) else None),
            expert0_dec_hidden_size=(
                _base_dhs if (_depth_override or _width_override) else None),
            expert_names=config.get("expert_names"),
            expert_kind=expert_kind,
            lora_rank=int(config.get("lora_rank", 8)),
            lora_alpha=float(config.get("lora_alpha", 16)),
            include_output_layer=bool(config.get("include_output_layer", True)),
            include_edges=bool(config.get("include_edges", False)),
            sidecar_confidence_threshold=float(config.get("sidecar_confidence_threshold", 1.01)),
            sidecar_confidence_thresholds=config.get("sidecar_confidence_thresholds"),
            routing_strategy=config.get("routing_strategy", "soft_mixture"),
            router_kind=config.get("router_kind", "mean_mlp"),
            use_confidence_head=bool(config.get("use_confidence_head")),
            valence_repair_enabled=bool(config.get("valence_repair_enabled", True)),
            expected_fragment_star_logit_bias=float(config.get("expected_fragment_star_logit_bias", 0.0) or 0.0),
            expected_fragment_star_budget=int(config.get("expected_fragment_star_budget", 1) or 1),
            expected_fragment_max_atoms=int(config.get("expected_fragment_max_atoms", 30) or 0),
            mixture_complete_floor=float(config.get("mixture_complete_floor", 0.65)),
            full_mixture_sidecar_mode=config.get("full_mixture_sidecar_mode", "collapsed"),
            token_fusion_mode=config.get("token_fusion_mode", "fixed"),
            token_fusion_initial_sidecar_weight=float(
                config.get("token_fusion_initial_sidecar_weight", 0.2) or 0.2),
            token_fusion_dispatch=config.get("token_fusion_dispatch", "soft"),
            token_fusion_hard_threshold=float(
                config.get("token_fusion_hard_threshold", 0.5)
            ),
            specialist_ownership_scope=config.get(
                "specialist_ownership_scope", "full"
            ),
            decouple_fusion_policy_optimization=bool(
                config.get("decouple_fusion_policy_optimization", True)
            ),
            one_sided_fusion_oracle=bool(
                config.get("one_sided_fusion_oracle", True)
            ),
            attachment_set_enabled=bool(
                config.get("attachment_set_enabled", False)
            ),
            attachment_set_hidden_dim=int(
                config.get("attachment_set_hidden_dim", 256)
            ),
            attachment_set_num_queries=int(
                config.get("attachment_set_num_queries", 32)
            ),
            attachment_set_num_layers=int(
                config.get("attachment_set_num_layers", 3)
            ),
            attachment_set_num_heads=int(
                config.get("attachment_set_num_heads", 8)
            ),
            attachment_set_max_count=int(
                config.get("attachment_set_max_count", 30)
            ),
            attachment_set_min_confidence=float(
                config.get("attachment_set_min_confidence", 0.5)
            ),
            attachment_set_max_anchor_distance=float(
                config.get("attachment_set_max_anchor_distance", 0.25)
            ),
            attachment_set_decode_mode=config.get(
                "attachment_set_decode_mode", "token_mixture"
            ),
            attachment_set_feature_mode=config.get(
                "attachment_set_feature_mode", "single_scale"
            ),
            attachment_set_feature_levels=int(
                config.get("attachment_set_feature_levels", 3)
            ),
            attachment_set_max_feature_size=int(
                config.get("attachment_set_max_feature_size", 32)
            ),
            attachment_set_min_pointer_confidence=float(
                config.get("attachment_set_min_pointer_confidence", 0.15)
            ),
            attachment_set_heatmap_logit_scale=float(
                config.get("attachment_set_heatmap_logit_scale", 4.0)
            ),
            attachment_set_heatmap_prior_precision=float(
                config.get("attachment_set_heatmap_prior_precision", 8.0)
            ),
            sidecar_coordinate_context=config.get(
                "sidecar_coordinate_context", "full"
            ),
            fragment_terminal_action_head_enabled=bool(
                config.get("fragment_terminal_action_head_enabled", False)
            ),
            fragment_terminal_action_head_hidden_dim=int(
                config.get("fragment_terminal_action_head_hidden_dim", 128)
            ),
            fragment_structured_terminal_edge_enabled=bool(
                config.get("fragment_structured_terminal_edge_enabled", False)
            ),
        )
        moe_decoder.load_expert0_from_base(model_states["decoder"])
        if config.get("frozen_expert0") is False:
            expert_paths = config.get("expert_paths") or []
            expert0_path = config.get("expert0_path") or (
                expert_paths[0] if len(expert_paths) > 0 else None)
            if not expert0_path:
                raise RuntimeError(
                    "moe config declares unfrozen expert0 (frozen_expert0=false) "
                    "but no expert0 checkpoint path is set; silently falling "
                    "back to the base decoder would discard the joint training"
                )
            e0_states = torch.load(expert0_path, map_location="cpu")
            moe_decoder.load_expert(0, e0_states.get("decoder", e0_states))
        if expert_kind == "lora":
            adapter_path = config.get("adapter_path")
            if adapter_path:
                adapter_states = torch.load(adapter_path, map_location="cpu")
                moe_decoder.load_adapter(adapter_states["decoder"])
        else:
            expert_paths = config.get("expert_paths") or []
            expert1_path = config.get("expert1_path") or (
                expert_paths[1] if len(expert_paths) > 1 else None)
            if expert1_path:
                e1_states = torch.load(expert1_path, map_location="cpu")
                moe_decoder.load_expert(1, e1_states.get("decoder", e1_states))
            expert2_path = config.get("expert2_path") or (
                expert_paths[2] if len(expert_paths) > 2 else None)
            if expert2_path and len(moe_decoder.experts) > 2:
                e2_states = torch.load(expert2_path, map_location="cpu")
                moe_decoder.load_expert(2, e2_states.get("decoder", e2_states))
        router_path = config.get("router_path")
        if router_path:
            router_states = torch.load(router_path, map_location="cpu")
            if (
                isinstance(router_states, dict)
                and router_states.get("ocr_conditioning")
            ):
                expected_dim = int(getattr(self._args, "encoder_dim", 0) or 0)
                bundle_dim = int(router_states.get("feature_dim", 0) or 0)
                if expected_dim <= 0:
                    expected_dim = bundle_dim
                if bundle_dim and bundle_dim != expected_dim:
                    raise ValueError(
                        "ocr conditioning feature dim mismatch: "
                        f"router bundle={bundle_dim}, model={expected_dim}"
                    )
                moe_decoder.enable_ocr_conditioning(out_dim=expected_dim)
            moe_decoder.load_router(
                router_states,
                require_fusion_state=(moe_decoder.token_fusion_mode == "adaptive"),
                require_attachment_set_state=bool(
                    moe_decoder.attachment_set_enabled
                ),
                require_terminal_action_state=bool(
                    moe_decoder.fragment_terminal_action_head_enabled
                ),
            )
        confidence_path = config.get("confidence_path")
        if confidence_path and moe_decoder.confidence_head is not None:
            conf_states = torch.load(confidence_path, map_location="cpu")
            head_states = conf_states.get("confidence_head", conf_states)
            moe_decoder.confidence_head.load_state_dict(head_states, strict=False)

        moe_decoder.to(self.device).eval()
        self.moe_decoder = moe_decoder
        self.moe_config = config
        self._ocr_service = None
        self._ocr_longest_edge = int(
            os.environ.get(
                "CHEMICAL_OCR_LONGEST_EDGE",
                str(int(config.get("ocr_longest_edge", 1820) or 1820)),
            )
        )
        self.moe_decoder.route_fragment_to_base = bool(
            config.get("route_fragment_to_base", False)
        )
        self.moe_decoder.per_bucket_decode_dispatch = bool(
            config.get("per_bucket_decode_dispatch", False)
        )
        self.moe_decoder.sidecar_broken_decode_fallback = bool(
            config.get("sidecar_broken_decode_fallback", False)
        )
        self.moe_decoder.sep_extension_enabled = sep_extension_enabled
        prune_env = os.environ.get("MOLNEXTR_DUMMY_PRUNE_ENABLED", "").strip().lower()
        if prune_env in ("1", "true", "yes", "on"):
            self.moe_decoder.attachment_set_dummy_prune_enabled = True
        elif prune_env in ("0", "false", "no", "off"):
            self.moe_decoder.attachment_set_dummy_prune_enabled = False
        else:
            self.moe_decoder.attachment_set_dummy_prune_enabled = bool(
                config.get("attachment_set_dummy_prune_enabled", False)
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

    def _get_ocr_service(self):
        if self._ocr_service is not None:
            return self._ocr_service if self._ocr_service is not False else None
        try:
            import os as _os
            from utils.chemical_ocr_service import ChemicalOCRService
            model_path = _os.environ.get(
                "CHEMICAL_OCR_MODEL", "docling-project/ChemicalOCR")
            device = str(self.device)
            if device.startswith("cuda"):
                free_bytes = 0
                try:
                    import torch as _torch
                    if _torch.cuda.is_available():
                        free_bytes, _total = _torch.cuda.mem_get_info(0)
                except Exception:
                    free_bytes = 0
                if free_bytes < int(
                        _os.environ.get("CHEMICAL_OCR_MIN_FREE_MB", "2500")) * 1024**2:
                    device = "cpu"
            self._ocr_service = ChemicalOCRService(
                model_path,
                device=device,
                longest_edge=self._ocr_longest_edge,
            )
        except Exception as exc:
            print(f"[ocr-conditioning] service unavailable: "
                  f"{type(exc).__name__}: {str(exc)[:120]}", flush=True)
            self._ocr_service = False
        return self._ocr_service or None

    def _attach_ocr_memory(self, pil_images) -> None:
        moe = self.moe_decoder
        if moe is None or getattr(moe, "ocr_conditioning", None) is None:
            return
        try:
            service = self._get_ocr_service()
            if service is None:
                return
            from .ocr_conditioning import encode_ocr_cells
            tensors = []
            for image in pil_images:
                try:
                    cells = service(image)
                except Exception:
                    cells = []
                tensors.append(encode_ocr_cells(cells))
            memory, pad_mask = moe.ocr_conditioning(
                torch.stack(tensors).to(self.device))
            moe.set_ocr_memory(memory, pad_mask)
        except Exception as exc:
            print(f"[ocr-conditioning] memory attach failed (fail-open): "
                  f"{type(exc).__name__}: {str(exc)[:120]}", flush=True)
            moe.clear_ocr_memory()

    def predict_images(
        self,
        input_images: List,
        return_atoms_bonds=False,
        return_confidence=False,
        batch_size=16,
        beam_size: int = 1,
        n_best: int = 1,
        expected_structure_types=None,
        attachment_priors=None,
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
        if return_statistics and (self.moe_decoder is not None or self.markush_train_model is not None):
            raise ValueError("Decode statistics require the base graph decoder")
        compute = return_confidence or return_statistics
        self.decoder.compute_confidence = compute
        scored = self.confidence is not None and return_confidence
        if self.moe_decoder is not None:
            self.moe_decoder.compute_confidence = return_confidence
            for _expert in self.moe_decoder.experts:
                _expert.compute_confidence = return_confidence
        internal_batch_size = min(max(1, int(batch_size or 1)), self.max_inference_batch_size)
        source_images = [
            (image.shape[:2], hashlib.sha256(np.ascontiguousarray(image)).hexdigest())
            for image in input_images
        ] if return_image_pose else []
        original_images = list(input_images)
        input_images = [
            resize_small_image_to_long_edge(image, self.preprocess_long_edge)
            for image in input_images
        ]
        expected_structure_types = list(expected_structure_types or [None] * len(input_images))
        if len(expected_structure_types) != len(input_images):
            raise ValueError("expected_structure_types must match input_images length")
        attachment_priors = list(attachment_priors or [None] * len(input_images))
        if len(attachment_priors) < len(input_images):
            attachment_priors = attachment_priors + [None] * (len(input_images) - len(attachment_priors))

        for idx in range(0, len(input_images), internal_batch_size):
            batch_images = input_images[idx:idx+internal_batch_size]
            batch_expected = expected_structure_types[idx:idx+internal_batch_size]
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
                if self.moe_decoder is not None:
                    self.moe_decoder._attachment_priors_batch = [
                        attachment_priors[idx + j] for j in range(len(batch_images))
                    ]
                features, hiddens = self.encoder(images)
                if self.moe_decoder is not None:
                    self._attach_ocr_memory(batch_images)
                    batch_predictions = self.moe_decoder.decode(
                        features,
                        hiddens,
                        beam_size=beam_size,
                        n_best=n_best,
                        expected_structure_types=batch_expected,
                    )
                    self.moe_decoder.clear_ocr_memory()
                elif self.markush_train_model is not None:
                    batch_predictions = self.markush_train_model.decode(
                        features,
                        hiddens,
                        condition_on_structure=bool(
                            (self.markush_config or {}).get("structure_conditioning", {}).get("enabled")
                        ),
                    )
                else:
                    pose_head = getattr(self.decoder, "atom_pose", None) if return_image_pose else None
                    position_head = getattr(self.decoder, "markush_position", None) if return_image_pose else None
                    return_hidden = any(head is not None for head in (self.stereo_head, pose_head, position_head))
                    batch_predictions = self.decoder.decode(
                        features, hiddens, return_atom_hidden=return_hidden,
                        unique_pose_cells=unique_pose_cells, compute_confidence=compute,
                    )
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
                if self.moe_decoder is not None:
                    self.moe_decoder._attachment_priors_batch = None
            valid_items = [
                (item_index, pred)
                for item_index, pred in enumerate(batch_predictions)
                if not pred.get("decode_quality_issue")
            ]
            smiles_by_index = {item_index: "" for item_index in range(len(batch_predictions))}
            molblock_by_index = {item_index: "" for item_index in range(len(batch_predictions))}
            quality_issues_by_index = {item_index: [] for item_index in range(len(batch_predictions))}
            transaction_base_results = {}
            transaction_items = [
                (item_index, pred)
                for item_index, pred in valid_items
                if (pred.get("attachment_set_transaction") or {}).get("status")
                == "committed"
                and isinstance(pred.get("_attachment_set_base_graph"), dict)
            ]
            if transaction_items:
                base_nodes = [
                    pred["_attachment_set_base_graph"]["coords"]
                    for _, pred in transaction_items
                ]
                base_symbols = [
                    pred["_attachment_set_base_graph"]["symbols"]
                    for _, pred in transaction_items
                ]
                base_edges = [
                    pred["_attachment_set_base_graph"]["edges"]
                    for _, pred in transaction_items
                ]
                base_images = [
                    batch_images[item_index] for item_index, _ in transaction_items
                ]
                base_smiles, base_molblocks, _base_success, base_issues = (
                    convert_graph_to_smiles(
                        base_nodes,
                        base_symbols,
                        base_edges,
                        images=base_images,
                        num_workers=self.postprocess_workers,
                    )
                )
                for (item_index, pred), smiles, molblock, issue in zip(
                    transaction_items,
                    base_smiles,
                    base_molblocks,
                    base_issues,
                ):
                    transaction_base_results[item_index] = {
                        "smiles": smiles,
                        "molblock": molblock,
                        "issue": (
                            pred["_attachment_set_base_graph"].get(
                                "decode_quality_issue"
                            )
                            or issue
                            or ""
                        ),
                    }
            if valid_items:
                smiles_list, molblock_list, graph_quality_issues, graph_quality_notes = self._graph_results(
                    valid_items, batch_images, return_confidence)
                for (item_index, _), smiles, molfile, issue, notes in zip(
                    valid_items, smiles_list, molblock_list, graph_quality_issues,
                    graph_quality_notes,
                ):
                    pred = batch_predictions[item_index]
                    base_result = transaction_base_results.get(item_index)
                    if base_result is not None:
                        transaction_reason = ""
                        try:
                            parsed_smiles = Chem.MolFromSmiles(smiles) if smiles else None
                        except Exception:
                            parsed_smiles = None
                        modified_ok = bool(
                            parsed_smiles is not None and molfile and not issue
                        )
                        base_ok = bool(
                            base_result["smiles"]
                            and base_result["molblock"]
                            and not base_result["issue"]
                        )
                        edit_actions = {
                            str(item.get("action") or "")
                            for item in pred.get("attachment_set_predictions") or []
                        }
                        append_items = [
                            item
                            for item in pred.get("attachment_set_predictions") or []
                            if item.get("action") == "append"
                        ]
                        if not modified_ok:
                            transaction_reason = "residual_graph_conversion_failed"
                        else:
                            target_cardinality = int(
                                (pred.get("attachment_set_transaction") or {}).get(
                                    "target_cardinality", 0
                                )
                            )
                            base_dummy_count = _molblock_dummy_count(
                                base_result["molblock"]
                            )
                            modified_dummy_count = _molblock_dummy_count(molfile)
                            if modified_dummy_count > max(
                                target_cardinality, base_dummy_count
                            ):
                                transaction_reason = "residual_cardinality_exceeded"
                            elif (
                                "append" in edit_actions
                                and target_cardinality > 0
                                and base_dummy_count >= target_cardinality
                            ):
                                transaction_reason = (
                                    "residual_existing_attachment_satisfied_cardinality"
                                )
                            elif (
                                append_items
                                and base_dummy_count > 0
                                and any(
                                    item.get("anchor_resolution")
                                    != "decoder_atom_pointer"
                                    for item in append_items
                                )
                            ):
                                transaction_reason = (
                                    "residual_continuous_anchor_cannot_extend_existing_set"
                                )
                        if not transaction_reason and "append" in edit_actions and not _molblock_has_only_bonded_dummies(
                            molfile
                        ):
                            transaction_reason = "residual_unbonded_dummy"
                        elif not transaction_reason and base_ok:
                            base_key = _molblock_backbone_key(base_result["molblock"])
                            modified_key = _molblock_backbone_key(molfile)
                            if not base_key or modified_key != base_key:
                                transaction_reason = "residual_backbone_changed"
                        if transaction_reason:
                            _rollback_attachment_transaction(pred, transaction_reason)
                            smiles = base_result["smiles"]
                            molfile = base_result["molblock"]
                            issue = base_result["issue"]
                        else:
                            transaction = dict(
                                pred.get("attachment_set_transaction") or {}
                            )
                            transaction["status"] = "validated"
                            transaction["backbone_invariant"] = bool(base_ok)
                            pred["attachment_set_transaction"] = transaction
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
                    "expert_weights",
                    "routed_expert",
                    "routing_forced_complete",
                    "routing_forced_default",
                    "routing_strategy",
                    "routing_confidence",
                    "routing_required_threshold",
                    "confidence",
                    "attachment_repair",
                    "token_fusion_mode",
                    "token_fusion_dispatch",
                    "token_fusion_applied",
                    "token_fusion_sidecar_mean",
                    "attachment_set_predictions",
                    "attachment_set_rejections",
                    "attachment_set_selected_count",
                    "attachment_set_cardinality",
                    "attachment_set_decode_mode",
                    "attachment_set_transaction",
                    "attachment_graph_consistency",
                    "attachment_extension",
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
            if self.moe_decoder is not None:
                self.moe_decoder._clear_caches()
            else:
                for decoder in self.decoder.decoder.values():
                    if hasattr(decoder, "decoder") and hasattr(decoder.decoder, "state"):
                        decoder.decoder.state["cache"] = None
                        decoder.decoder.state["src"] = None
            del batch_predictions, smiles_by_index, molblock_by_index, quality_issues_by_index
            _trim_process_memory()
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

    def predict_image(self, image, return_atoms_bonds=False, return_confidence=False, *,
                      recover_chartok_stereo: bool = False):
        return self.predict_images([
            image], return_atoms_bonds=return_atoms_bonds, return_confidence=return_confidence,
            recover_chartok_stereo=recover_chartok_stereo)[0]

    def predict_image_files(
        self,
        image_files: List,
        return_atoms_bonds=False,
        return_confidence=False,
        batch_size=16,
        beam_size: int = 1,
        n_best: int = 1,
        expected_structure_types=None,
        attachment_priors=None,
        return_image_pose=False,
        recover_chartok_stereo: bool = False,
        unique_pose_cells: bool = False,
    ):
        outputs = []
        expected_structure_types = list(expected_structure_types or [None] * len(image_files))
        if len(expected_structure_types) != len(image_files):
            raise ValueError("expected_structure_types must match image_files length")
        attachment_priors = list(attachment_priors or [None] * len(image_files))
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
                    expected_structure_types=expected_structure_types[idx:idx + file_batch_size],
                    attachment_priors=attachment_priors[idx:idx + file_batch_size],
                    return_image_pose=return_image_pose,
                    recover_chartok_stereo=recover_chartok_stereo,
                    unique_pose_cells=unique_pose_cells,
                )
            )
            del input_images
            _trim_process_memory()
        return outputs

    def predict_final_results(self, image_file: str, return_atoms_bonds=False, return_confidence=False):
        return self.predict_image_files(
            [image_file], return_atoms_bonds=return_atoms_bonds, return_confidence=return_confidence)[0]
