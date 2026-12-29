from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Geometry import Point3D

from utils.kekule import molblock_kekule
from torch import nn
from torch.utils.data import DataLoader

from .components import Encoder
from .config import namespace_from_config
from .dataset import TrainDataset, bms_collate

SIDE_NAMES = ["left", "right", "top", "bottom"]
CHECKPOINT_KEYS = (
    "fragment_expert",
    "anchor_vocab",
    "input_dim",
    "hidden_dim",
    "dropout",
    "expert_depth",
    "expert_heads",
    "patch_size",
    "endpoint_queries",
)


def load_frozen_encoder(base_checkpoint: str, config: dict[str, Any], device: torch.device) -> tuple[nn.Module, Any]:
    checkpoint = torch.load(base_checkpoint, map_location="cpu")
    args = namespace_from_config(
        {
            "output_dir": str(config["output_dir"]),
            "formats": [],
            "augment": bool(config.get("augment", True)),
            "real_match": bool(config.get("real_match", False)),
            "coords_file": None,
            "predict_coords": False,
            "data_path": "",
        },
        checkpoint.get("args", {}),
    )
    args.save_path = str(config["output_dir"])
    args.data_path = ""
    encoder = Encoder(args, pretrained=False)
    state = {key.replace("module.", ""): value for key, value in checkpoint["encoder"].items()}
    encoder.load_state_dict(state, strict=False)
    return encoder.to(device), args


class FragmentAttachmentExpert(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float,
        anchor_classes: int,
        *,
        depth: int = 4,
        num_heads: int = 8,
        patch_size: int = 16,
        endpoint_queries: int = 4,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.patch_size = int(patch_size)
        self.endpoint_queries = int(endpoint_queries)
        self.image_patch_embed = nn.Conv2d(3, hidden_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.image_token_type = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.molnextr_token_type = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.endpoint_queries_param = nn.Parameter(torch.randn(1, self.endpoint_queries, hidden_dim) * 0.02)
        self.molnextr_projection = nn.Sequential(
            nn.LayerNorm(input_dim + 2),
            nn.Linear(input_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion_encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.endpoint_decoder = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.endpoint_norm = nn.LayerNorm(hidden_dim)
        self.global_norm = nn.LayerNorm(hidden_dim)
        self.presence_trunk = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.anchor_trunk = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.endpoint_objectness = nn.Linear(hidden_dim, 1)
        self.no_endpoint_objectness = nn.Linear(hidden_dim, 1)
        self.endpoint_point = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        self.endpoint_heatmap = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.endpoint_side = nn.Linear(hidden_dim, len(SIDE_NAMES))
        self.endpoint_presence = nn.Linear(hidden_dim, 2)
        self.anchor_token = nn.Linear(hidden_dim, anchor_classes)
        self.backbone_eligibility = nn.Linear(hidden_dim, 2)
        self.sidecar_applicability = nn.Linear(hidden_dim, 2)
        self.sidecar_risk = nn.Linear(hidden_dim, 2)

    def _tokens_with_coords(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim == 4:
            if features.shape[-1] == self.input_dim:
                spatial = features
            elif features.shape[1] == self.input_dim:
                spatial = features.permute(0, 2, 3, 1).contiguous()
            else:
                spatial = features
            batch, height, width, channels = spatial.shape
            tokens = spatial.reshape(batch, height * width, channels)
            y_coords = torch.linspace(0.0, 1.0, height, device=features.device, dtype=features.dtype)
            x_coords = torch.linspace(0.0, 1.0, width, device=features.device, dtype=features.dtype)
            yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
            coords = torch.stack([xx, yy], dim=-1).reshape(1, height * width, 2).expand(batch, -1, -1)
        elif features.ndim == 3:
            if features.shape[-1] == self.input_dim:
                tokens = features
            elif features.shape[1] == self.input_dim:
                tokens = features.permute(0, 2, 1).contiguous()
            else:
                tokens = features
            coords = torch.zeros(tokens.shape[0], tokens.shape[1], 2, device=features.device, dtype=features.dtype)
        else:
            tokens = features.flatten(start_dim=1).unsqueeze(1)
            coords = torch.zeros(tokens.shape[0], tokens.shape[1], 2, device=features.device, dtype=features.dtype)
        return torch.cat([tokens, coords], dim=-1)

    def _image_tokens(self, images: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        patches = self.image_patch_embed(images.float()).to(dtype=dtype)
        batch, channels, height, width = patches.shape
        tokens = patches.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
        y_coords = torch.linspace(0.0, 1.0, height, device=images.device, dtype=dtype)
        x_coords = torch.linspace(0.0, 1.0, width, device=images.device, dtype=dtype)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
        centers = torch.stack([xx, yy], dim=-1).reshape(1, height * width, 2).expand(batch, -1, -1)
        pos_embed = torch.zeros(batch, height * width, self.hidden_dim, device=images.device, dtype=dtype)
        pos_embed[..., :2] = centers
        return tokens + pos_embed + self.image_token_type.to(dtype=dtype), centers

    def forward(self, features: torch.Tensor, images: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        molnextr_tokens = self.molnextr_projection(self._tokens_with_coords(features))
        batch_size = molnextr_tokens.shape[0]
        dtype = molnextr_tokens.dtype
        molnextr_tokens = molnextr_tokens + self.molnextr_token_type.to(dtype=dtype)
        if images is None:
            image_tokens = torch.zeros(batch_size, 0, self.hidden_dim, device=features.device, dtype=dtype)
            image_centers = torch.zeros(batch_size, 0, 2, device=features.device, dtype=dtype)
        else:
            image_tokens, image_centers = self._image_tokens(images, dtype)
        cls_tokens = self.cls_token.to(dtype=dtype).expand(batch_size, -1, -1)
        fused_tokens = self.fusion_encoder(torch.cat([cls_tokens, image_tokens, molnextr_tokens], dim=1))
        global_hidden = self.global_norm(fused_tokens[:, 0])
        field_tokens = fused_tokens[:, 1:]
        image_field_tokens = fused_tokens[:, 1 : 1 + image_tokens.shape[1]]
        endpoint_queries = self.endpoint_queries_param.to(dtype=dtype).expand(batch_size, -1, -1)
        endpoint_contexts, _ = self.endpoint_decoder(
            query=endpoint_queries,
            key=field_tokens,
            value=field_tokens,
            need_weights=False,
        )
        endpoint_contexts = self.endpoint_norm(endpoint_contexts + endpoint_queries)
        endpoint_objectness_logits = self.endpoint_objectness(endpoint_contexts).squeeze(-1)
        no_endpoint_logit = self.no_endpoint_objectness(global_hidden)
        objectness_logits = torch.cat([endpoint_objectness_logits, no_endpoint_logit], dim=1)
        endpoint_objectness_probs = torch.softmax(endpoint_objectness_logits, dim=1)
        endpoint_hidden = (endpoint_contexts * endpoint_objectness_probs.unsqueeze(-1)).sum(dim=1)
        endpoint_query_points = torch.sigmoid(self.endpoint_point(endpoint_contexts))
        endpoint_point = (endpoint_query_points * endpoint_objectness_probs.unsqueeze(-1)).sum(dim=1)
        presence_hidden = self.presence_trunk(torch.cat([global_hidden, endpoint_contexts.max(dim=1).values], dim=1))
        anchor_hidden = self.anchor_trunk(torch.cat([global_hidden, endpoint_hidden], dim=1))
        return {
            "endpoint_presence": self.endpoint_presence(presence_hidden),
            "endpoint_side": self.endpoint_side(endpoint_hidden),
            "anchor_token": self.anchor_token(anchor_hidden),
            "backbone_eligibility": self.backbone_eligibility(anchor_hidden),
            "sidecar_applicability": self.sidecar_applicability(anchor_hidden),
            "sidecar_risk": self.sidecar_risk(anchor_hidden),
            "endpoint_objectness": objectness_logits,
            "endpoint_query_points": endpoint_query_points,
            "endpoint_point": endpoint_point,
            "endpoint_heatmap": self.endpoint_heatmap(image_field_tokens).squeeze(-1),
            "endpoint_heatmap_centers": image_centers,
        }


def probability_for(logits: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=1).gather(1, class_ids.unsqueeze(1)).squeeze(1)


def load_fragment_attachment_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: torch.device,
) -> tuple[FragmentAttachmentExpert, dict[str, Any]]:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"fragment attachment expert checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device)
    missing = [key for key in CHECKPOINT_KEYS if key not in checkpoint]
    if missing:
        raise ValueError(f"fragment attachment checkpoint is missing required keys: {missing}")
    expert = FragmentAttachmentExpert(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        dropout=float(checkpoint["dropout"]),
        anchor_classes=len(list(checkpoint["anchor_vocab"])),
        depth=int(checkpoint["expert_depth"]),
        num_heads=int(checkpoint["expert_heads"]),
        patch_size=int(checkpoint["patch_size"]),
        endpoint_queries=int(checkpoint["endpoint_queries"]),
    ).to(device)
    expert.load_state_dict(checkpoint["fragment_expert"], strict=True)
    expert.eval()
    return expert, checkpoint


@torch.no_grad()
def predict_fragment_attachment_batch(
    *,
    encoder: nn.Module,
    fragment_expert: FragmentAttachmentExpert,
    model_args: Any,
    image_paths: list[str],
    device: torch.device,
    batch_size: int,
    num_workers: int = 0,
) -> list[dict[str, Any]]:
    if not image_paths:
        return []
    rows = [
        {
            "file_path": str(Path(path).resolve()),
            "SMILES": "",
            "source_id": str(index),
        }
        for index, path in enumerate(image_paths)
    ]
    dataset = TrainDataset(model_args, pd.DataFrame(rows), tokenizer={}, split="train", dynamic_indigo=False)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=bms_collate,
        pin_memory=torch.cuda.is_available(),
    )
    encoder.eval()
    fragment_expert.eval()
    predictions: dict[int, dict[str, Any]] = {}
    for row_ids, images, _refs in loader:
        images = images.to(device, non_blocking=True)
        features, _ = encoder(images)
        outputs = fragment_expert(features, images)
        presence_probs = torch.softmax(outputs["endpoint_presence"], dim=1)
        side_probs = torch.softmax(outputs["endpoint_side"], dim=1)
        anchor_probs = torch.softmax(outputs["anchor_token"], dim=1)
        applicability_probs = torch.softmax(outputs["sidecar_applicability"], dim=1)
        risk_probs = torch.softmax(outputs["sidecar_risk"], dim=1)
        objectness_probs = torch.softmax(outputs["endpoint_objectness"], dim=1)
        endpoint_query_probs = objectness_probs[:, : outputs["endpoint_query_points"].shape[1]]
        selected_queries = endpoint_query_probs.argmax(dim=1)
        points = outputs["endpoint_query_points"][
            torch.arange(outputs["endpoint_query_points"].shape[0], device=device),
            selected_queries,
        ]
        pred_sides = side_probs.argmax(dim=1)
        pred_anchors = anchor_probs.argmax(dim=1)
        side_conf = probability_for(outputs["endpoint_side"], pred_sides)
        anchor_conf = probability_for(outputs["anchor_token"], pred_anchors)
        query_conf = endpoint_query_probs.gather(1, selected_queries.unsqueeze(1)).squeeze(1)
        sidecar_conf = (
            applicability_probs[:, 1]
            * presence_probs[:, 1]
            * side_conf
            * anchor_conf
            * query_conf
            * risk_probs[:, 1]
        )
        for local_index, row_id in enumerate(row_ids):
            predictions[int(row_id)] = {
                "endpoint_presence": int(presence_probs[local_index].argmax().detach().cpu().item()),
                "endpoint_presence_confidence": float(presence_probs[local_index, 1].detach().cpu().item()),
                "side": SIDE_NAMES[int(pred_sides[local_index].detach().cpu().item())],
                "side_confidence": float(side_conf[local_index].detach().cpu().item()),
                "anchor_index": int(pred_anchors[local_index].detach().cpu().item()),
                "anchor_confidence": float(anchor_conf[local_index].detach().cpu().item()),
                "applicability_confidence": float(applicability_probs[local_index, 1].detach().cpu().item()),
                "risk_confidence": float(risk_probs[local_index, 1].detach().cpu().item()),
                "query_objectness_confidence": float(query_conf[local_index].detach().cpu().item()),
                "no_endpoint_confidence": float(objectness_probs[local_index, -1].detach().cpu().item()),
                "sidecar_confidence": float(sidecar_conf[local_index].detach().cpu().item()),
                "endpoint_x": float(points[local_index, 0].detach().cpu().item()),
                "endpoint_y": float(points[local_index, 1].detach().cpu().item()),
            }
    return [predictions[index] for index in range(len(image_paths))]


@dataclass(frozen=True)
class FragmentAttachmentFusionResult:
    smiles: str
    molblock: str
    ready: bool
    issue: str = ""
    endpoint: dict[str, Any] | None = None
    anchor_atom_index: int = -1
    anchor_distance: float = -1.0


def _mol_from_block_or_smiles(molblock: str, smiles: str) -> Chem.Mol | None:
    mol = None
    if molblock:
        mol = Chem.MolFromMolBlock(molblock, sanitize=False, removeHs=False)
        if mol is not None:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                try:
                    mol.UpdatePropertyCache(strict=False)
                except Exception:
                    return None
    if mol is None and smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            try:
                rdDepictor.Compute2DCoords(mol)
            except Exception:
                pass
    return mol


def _normalized_atom_positions(mol: Chem.Mol) -> list[tuple[int, float, float]]:
    if mol.GetNumConformers() == 0:
        try:
            Chem.rdDepictor.Compute2DCoords(mol)
        except Exception:
            return []
    conf = mol.GetConformer()
    points = [(idx, float(conf.GetAtomPosition(idx).x), float(conf.GetAtomPosition(idx).y)) for idx in range(mol.GetNumAtoms())]
    if not points:
        return []
    min_x = min(x for _, x, _ in points)
    max_x = max(x for _, x, _ in points)
    min_y = min(y for _, _, y in points)
    max_y = max(y for _, _, y in points)
    span_x = max(1e-6, max_x - min_x)
    span_y = max(1e-6, max_y - min_y)
    return [(idx, (x - min_x) / span_x, (max_y - y) / span_y) for idx, x, y in points]


def _nearest_atom(mol: Chem.Mol, endpoint_x: float, endpoint_y: float) -> list[tuple[int, float]]:
    return sorted(
        ((idx, sqrt((x - endpoint_x) ** 2 + (y - endpoint_y) ** 2))
         for idx, x, y in _normalized_atom_positions(mol)
         if mol.GetAtomWithIdx(idx).GetAtomicNum() != 1),
        key=lambda item: item[1],
    )


def fuse_dummy_attachment(
    *,
    backbone_smiles: str,
    backbone_molblock: str,
    endpoint: dict[str, Any],
    min_sidecar_confidence: float = 0.20,
    max_anchor_distance: float = 0.35,
) -> FragmentAttachmentFusionResult:
    if not endpoint:
        return FragmentAttachmentFusionResult(backbone_smiles, backbone_molblock, False, "missing_endpoint_prediction")
    if int(endpoint.get("endpoint_presence") or 0) != 1:
        return FragmentAttachmentFusionResult(backbone_smiles, backbone_molblock, False, "endpoint_presence_negative", endpoint)
    confidence = float(endpoint.get("sidecar_confidence") or 0.0)
    if confidence < float(min_sidecar_confidence):
        return FragmentAttachmentFusionResult(backbone_smiles, backbone_molblock, False, "endpoint_confidence_below_threshold", endpoint)
    mol = _mol_from_block_or_smiles(backbone_molblock, backbone_smiles)
    if mol is None:
        return FragmentAttachmentFusionResult(backbone_smiles, backbone_molblock, False, "backbone_mol_unparseable", endpoint)
    endpoint_x = min(1.0, max(0.0, float(endpoint.get("endpoint_x") or 0.0)))
    endpoint_y = min(1.0, max(0.0, float(endpoint.get("endpoint_y") or 0.0)))
    candidates = _nearest_atom(mol, endpoint_x, endpoint_y)
    if not candidates:
        return FragmentAttachmentFusionResult(backbone_smiles, backbone_molblock, False, "no_anchor_atom_candidate", endpoint)
    if candidates[0][1] > float(max_anchor_distance):
        return FragmentAttachmentFusionResult(
            backbone_smiles, backbone_molblock, False,
            "endpoint_anchor_distance_above_threshold", endpoint,
            int(candidates[0][0]), float(candidates[0][1]))
    chosen_smiles = chosen_molblock = ""
    chosen_anchor = -1
    chosen_dist = -1.0
    for anchor_index, anchor_distance in candidates:
        if anchor_distance > float(max_anchor_distance):
            break
        rw = Chem.RWMol(mol)
        dummy_index = rw.AddAtom(Chem.Atom("*"))
        rw.AddBond(int(anchor_index), int(dummy_index), Chem.BondType.SINGLE)
        cand = rw.GetMol()
        try:
            Chem.SanitizeMol(cand)
        except Exception:
            try:
                cand.UpdatePropertyCache(strict=False)
            except Exception:
                continue
        try:
            cand_smiles = Chem.MolToSmiles(cand, canonical=True, isomericSmiles=True)
        except Exception:
            continue
        parsed = Chem.MolFromSmiles(cand_smiles) if cand_smiles else None
        if parsed is None:
            continue
        if sum(1 for atom in parsed.GetAtoms() if atom.GetAtomicNum() == 0) != 1:
            continue
        if cand.GetNumConformers() == 0:
            rdDepictor.Compute2DCoords(cand)
        conf = cand.GetConformer()
        anchor_pos = conf.GetAtomPosition(int(anchor_index))
        dx = 1.5 if str(endpoint.get("side")) == "right" else -1.5 if str(endpoint.get("side")) == "left" else 0.0
        dy = 1.5 if str(endpoint.get("side")) == "top" else -1.5 if str(endpoint.get("side")) == "bottom" else 0.0
        if dx == 0.0 and dy == 0.0:
            dx = 1.5
        conf.SetAtomPosition(int(dummy_index), Point3D(float(anchor_pos.x + dx), float(anchor_pos.y + dy), 0.0))
        try:
            cand_molblock = molblock_kekule(cand)
        except Exception:
            continue
        chosen_smiles, chosen_molblock = cand_smiles, cand_molblock
        chosen_anchor, chosen_dist = int(anchor_index), float(anchor_distance)
        break
    if chosen_anchor < 0:
        return FragmentAttachmentFusionResult(
            backbone_smiles, backbone_molblock, False,
            "fused_smiles_unparseable", endpoint)
    return FragmentAttachmentFusionResult(
        smiles=chosen_smiles, molblock=chosen_molblock, ready=True,
        endpoint=endpoint, anchor_atom_index=chosen_anchor, anchor_distance=chosen_dist)


def validate_fragment_attachment_checkpoint_metadata(
    checkpoint: dict[str, Any],
    *,
    allow_debug_checkpoint: bool,
) -> None:
    metrics = checkpoint.get("metrics") if isinstance(checkpoint.get("metrics"), dict) else {}
    if not metrics:
        raise ValueError("fragment attachment checkpoint is missing metrics; refusing runtime use")
    stage = str(metrics.get("config", {}).get("training_stage") or metrics.get("gate_report", {}).get("training_stage") or "")
    model_scale = metrics.get("model_scale") if isinstance(metrics.get("model_scale"), dict) else {}
    gate_report = metrics.get("gate_report") if isinstance(metrics.get("gate_report"), dict) else {}
    debug_reasons = []
    if metrics.get("debug_only") is True or model_scale.get("debug_only") is True:
        debug_reasons.append("checkpoint is marked debug_only")
    if stage == "micro_smoke":
        debug_reasons.append("checkpoint training_stage is micro_smoke")
    if gate_report.get("enforced") is not True or gate_report.get("accepted") is not True:
        debug_reasons.append("checkpoint training gate was not enforced and accepted")
    if model_scale.get("allowed_for_measured_or_formal_evidence") is not True:
        debug_reasons.append("checkpoint model_scale is not accepted for measured/formal evidence")
    if debug_reasons and not allow_debug_checkpoint:
        raise ValueError(
            "fragment attachment checkpoint is not production-eligible; "
            + "; ".join(debug_reasons)
            + ". Pass --allow-debug-fragment-attachment-checkpoint only for explicit diagnostic runs."
        )


def preflight_fragment_attachment_checkpoint(
    checkpoint_path: str | Path,
    *,
    allow_debug_checkpoint: bool = False,
) -> dict[str, Any]:
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"fragment attachment checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"fragment attachment checkpoint must be a dict: {path}")
    validate_fragment_attachment_checkpoint_metadata(
        checkpoint,
        allow_debug_checkpoint=bool(allow_debug_checkpoint),
    )
    return checkpoint


class FragmentAttachmentFusionRuntime:
    def __init__(
        self,
        *,
        checkpoint_path: str | Path,
        base_checkpoint: str | Path | None = None,
        device: torch.device | None = None,
        batch_size: int = 16,
        num_workers: int = 0,
        allow_debug_checkpoint: bool = False,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.expert, self.checkpoint = load_fragment_attachment_checkpoint(self.checkpoint_path, device=self.device)
        validate_fragment_attachment_checkpoint_metadata(
            self.checkpoint,
            allow_debug_checkpoint=bool(allow_debug_checkpoint),
        )
        resolved_base = str(base_checkpoint or self.checkpoint.get("base_checkpoint") or "")
        if not resolved_base:
            raise ValueError("fragment attachment checkpoint does not contain base_checkpoint and none was provided")
        config = {
            "output_dir": str(self.checkpoint_path.parent),
            "augment": False,
        }
        self.encoder, self.model_args = load_frozen_encoder(resolved_base, config, self.device)
        self.encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        self.batch_size = max(1, int(batch_size or 1))
        self.num_workers = max(0, int(num_workers or 0))

    def predict_endpoints(self, image_paths: list[str]) -> list[dict[str, Any]]:
        missing = [path for path in image_paths if not Path(path).exists()]
        if missing:
            raise FileNotFoundError(f"fragment attachment image paths do not exist: {missing[:5]}")
        unreadable = [path for path in image_paths if cv2.imread(path) is None]
        if unreadable:
            raise ValueError(f"fragment attachment image paths are unreadable: {unreadable[:5]}")
        return predict_fragment_attachment_batch(
            encoder=self.encoder,
            fragment_expert=self.expert,
            model_args=self.model_args,
            image_paths=image_paths,
            device=self.device,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
        )
