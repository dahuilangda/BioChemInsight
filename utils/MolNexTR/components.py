import importlib.util
import math
import numpy as np
import re
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import timm

from .utils import FORMAT_INFO, to_device
from .abbrs import ABBREVIATIONS, ELEMENTS


def _label_classifier():
    path = Path(__file__).resolve().parents[1] / 'markush_labels.py'
    spec = importlib.util.spec_from_file_location('_markush_labels', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.is_markush_label


is_markush_label = _label_classifier()
from .atom_history import AtomHistory
from .domain_adapter import DomainAdapter
from .atom_pointer import AtomPointer
from .atom_transition import AtomTransition
from .atom_binding import endpoint_labels
from .bond_neighborhood import BondNeighborhood
from .graph_density import GraphDensity, sparse_attenuation
from .atom_refinement import AtomRefinement
from .atom_refiner import AtomRefiner, reanchor
from .bond_segments import BondSegmentHead
from .image_pose import ImageAtomPose, MarkushPositionHead
from .attachment_extension import (
    AttachmentExtensionError,
    allowed_extension_token_ids,
    materialize_attachment_extension,
)
from .tokenization import SOS_ID, EOS_ID, PAD_ID, MASK_ID
from .decoding import GreedySearch
from .models import TransformerDecoder, Embeddings

REVERSE_EDGE_CLASSES = (0, 1, 2, 3, 4, 6, 5)
MAX_DECODE_ATOMS = 240
MAX_DECODE_BONDS = 160
MAX_DECODE_BOND_RATIO = 2.5
MAX_DECODE_SYMBOL_LEN = 24
ELEMENT_SET = set(ELEMENTS)


def decode_limits(args, format_='chartok_coords'):
    limit = getattr(args, 'chartok_max_len', None)
    if format_ == 'chartok_coords' and limit:
        return limit, max(MAX_DECODE_ATOMS, min(512, limit // 3))
    return FORMAT_INFO[format_]['max_len'], MAX_DECODE_ATOMS


class _PositionAttentionModule(nn.Module):
    def __init__(self, in_channels, **kwargs):
        super(_PositionAttentionModule, self).__init__()
        self.conv_b = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.conv_c = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.conv_d = nn.Conv2d(in_channels, in_channels, 1)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch_size, _, height, width = x.size()
        feat_b = self.conv_b(x).view(batch_size, -1, height * width).permute(0, 2, 1)
        feat_c = self.conv_c(x).view(batch_size, -1, height * width)
        attention_s = self.softmax(torch.bmm(feat_b, feat_c))
        feat_d = self.conv_d(x).view(batch_size, -1, height * width)
        feat_e = torch.bmm(feat_d, attention_s.permute(0, 2, 1)).view(batch_size, -1, height, width)
        out = self.alpha * feat_e + x

        return out


class _ChannelAttentionModule(nn.Module):
    def __init__(self, **kwargs):
        super(_ChannelAttentionModule, self).__init__()
        self.beta = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch_size, _, height, width = x.size()
        feat_a = x.view(batch_size, -1, height * width)
        feat_a_transpose = x.view(batch_size, -1, height * width).permute(0, 2, 1)
        attention = torch.bmm(feat_a, feat_a_transpose)
        attention_new = torch.max(attention, dim=-1, keepdim=True)[0].expand_as(attention) - attention
        attention = self.softmax(attention_new)

        feat_e = torch.bmm(attention, feat_a).view(batch_size, -1, height, width)
        out = self.beta * feat_e + x

        return out

class _DAHead(nn.Module):
    def __init__(self, in_channels, nclass, norm_layer=nn.BatchNorm2d, norm_kwargs=None, **kwargs):
        super(_DAHead, self).__init__()
        inter_channels = in_channels // 4
        self.conv_p1 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs)),
            nn.ReLU(True)
        )
        self.conv_c1 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs)),
            nn.ReLU(True)
        )
        self.pam = _PositionAttentionModule(inter_channels, **kwargs)
        self.cam = _ChannelAttentionModule(**kwargs)
        self.conv_p2 = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs)),
            nn.ReLU(True)
        )
        self.conv_c2 = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs)),
            nn.ReLU(True)
        )
        self.out = nn.Sequential(
            nn.Dropout(0.1),
            nn.Conv2d(inter_channels, nclass, 1)
        )


    def forward(self, x):
        feat_p = self.conv_p1(x)
        feat_p = self.pam(feat_p)
        feat_p = self.conv_p2(feat_p)

        feat_c = self.conv_c1(x)
        feat_c = self.cam(feat_c)
        feat_c = self.conv_c2(feat_c)

        feat_fusion = feat_p + feat_c

        outputs = []
        fusion_out = self.out(feat_fusion)
        outputs.append(fusion_out)

        return tuple(outputs)


class Encoder(nn.Module):
    def __init__(self, args, pretrained=False):
        super().__init__()
        model_name = args.encoder
        self.model_name = model_name
        if model_name.startswith('resnet'):
            self.model_type = 'resnet'
            self.cnn = timm.create_model(model_name, pretrained=pretrained)
            self.n_features = self.cnn.num_features
            self.cnn.global_pool = nn.Identity()
            self.cnn.fc = nn.Identity()
        elif model_name.startswith('convnext'):
            from torchvision.models import (
                ConvNeXt_Base_Weights,
                ConvNeXt_Large_Weights,
                convnext_base,
                convnext_large,
            )
            self.model_type = 'convnext'
            builders = {
                'convnext_base': (convnext_base, ConvNeXt_Base_Weights.IMAGENET1K_V1),
                'convnext_large': (convnext_large, ConvNeXt_Large_Weights.IMAGENET1K_V1),
            }
            if model_name not in builders:
                raise ValueError(f"Unsupported ConvNeXt encoder: {model_name}")
            builder, default_weights = builders[model_name]
            model = builder(weights=default_weights if pretrained else None)
            self.cnn = model.features
            self.norm = model.classifier[0]
            self.n_features = int(model.classifier[2].in_features)
        elif model_name.startswith('swin'):
            self.model_type = 'vision_transformer'
            self.transformer = timm.create_model(model_name, pretrained=pretrained, pretrained_strict=False,
                                                 use_checkpoint=args.use_checkpoint)
            scale = getattr(args, 'patch_scale', 1)
            if scale != 1:
                self.transformer.patch_embed.expand_resolution(scale)
            self.n_features = self.transformer.num_features
            self.transformer.head = nn.Identity()
        else:
            raise NotImplemented

    def forwards(self, transformer, x):
        x = transformer.patch_embed(x)
        if transformer.absolute_pos_embed is not None:
            x = x + transformer.absolute_pos_embed
        x = transformer.pos_drop(x)

        def layer_forward(layer, x, hiddens):
            for blk in layer.blocks:
                if not torch.jit.is_scripting() and layer.use_checkpoint:
                    x = torch.utils.checkpoint.checkpoint(
                        blk,
                        x,
                        use_reentrant=False,
                    )
                else:
                    x = blk(x)
            H, W = layer.input_resolution
            B, L, C = x.shape
            hiddens.append(x.view(B, H, W, C))
            if layer.downsample is not None:
                x = layer.downsample(x)
            return x, hiddens

        hiddens = []
        for layer in transformer.layers:
            x, hiddens = layer_forward(layer, x, hiddens)
        x = transformer.norm(x)
        hiddens[-1] = x.view_as(hiddens[-1])
        return x, hiddens

    def forward(self, x, refs=None):
        if self.model_type in ['resnet', 'efficientnet']:
            features = self.cnn(x)
            features = features.permute(0, 2, 3, 1)
            hiddens = []
        elif self.model_type == 'convnext':
            features = self.norm(self.cnn(x)).permute(0, 2, 3, 1).reshape(x.shape[0], -1, self.n_features)
            hiddens = []
        elif self.model_type == 'vision_transformer':
            if 'patch' in self.model_name:
                features, hiddens = self.forwards(self.transformer, x)
            else:
                features, hiddens = self.transformer(x)
        else:
            raise NotImplemented
        return features, hiddens


class TransformerDecoderBase(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args

        self.enc_trans_layer = nn.Sequential(
            nn.Linear(args.encoder_dim, args.dec_hidden_size)
        )
        self.enc_pos_emb = nn.Embedding(144, args.encoder_dim) if args.enc_pos_emb else None

        self.decoder = TransformerDecoder(
            num_layers=args.dec_num_layers,
            d_model=args.dec_hidden_size,
            heads=args.dec_attn_heads,
            d_ff=args.dec_hidden_size * 4,
            copy_attn=False,
            self_attn_type="scaled-dot",
            dropout=args.hidden_dropout,
            attention_dropout=args.attn_dropout,
            max_relative_positions=args.max_relative_positions,
            aan_useffn=False,
            full_context_alignment=False,
            alignment_layer=0,
            alignment_heads=0,
            long_context_start=getattr(args, 'long_context_start', None),
            pos_ffn_activation_fn='gelu'
        )

    def route(self, memory_bank):
        if self.domain is not None:
            self.domain.route = self.domain.weights(self.domain.logits(memory_bank))

    def enc_transform(self, encoder_out):
        batch_size = encoder_out.size(0)
        encoder_dim = encoder_out.size(-1)
        encoder_out = encoder_out.view(batch_size, -1, encoder_dim)
        max_len = encoder_out.size(1)
        device = encoder_out.device
        if self.enc_pos_emb:
            pos_emb = self.enc_pos_emb(torch.arange(max_len, device=device)).unsqueeze(0)
            encoder_out = encoder_out + pos_emb
        encoder_out = self.enc_trans_layer(encoder_out)
        return encoder_out


class TransformerDecoderAR(TransformerDecoderBase):
    def __init__(self, args, tokenizer):
        super().__init__(args)
        self.tokenizer = tokenizer
        self.vocab_size = len(self.tokenizer)
        self.history = (
            AtomHistory(tokenizer, args.dec_hidden_size, args.encoder_dim // 4)
            if getattr(args, 'atom_history', False) else None
        )
        self.density = None
        if getattr(args, 'graph_density', False):
            if self.history is None or self.decoder.long_context is None:
                raise ValueError('Graph density requires atom history and context layers')
            self.density = GraphDensity(
                args.encoder_dim, args.dec_hidden_size, decay=getattr(args, 'sparse_decay', 0.),
                min_atoms=getattr(args, 'long_graph_min_atoms', 0),
            )
        self.pointer = None
        if getattr(args, 'atom_pointer', False):
            if self.density is None:
                raise ValueError('Atom pointer requires graph density')
            self.pointer = AtomPointer(tokenizer, args.dec_hidden_size, args.encoder_dim // 4)
        self.transition = None
        affinity = getattr(args, 'bond_affinity', False)
        endpoint_symbols = getattr(args, 'endpoint_symbols', False)
        continuation = getattr(args, 'bond_continuation', False)
        if continuation and not endpoint_symbols:
            raise ValueError('Bond continuation requires endpoint symbols')
        if endpoint_symbols and not affinity:
            raise ValueError('Endpoint symbols require bond affinity')
        if affinity and not all(getattr(args, flag, False) for flag in (
            'atom_transition', 'transition_coverage', 'bounded_transition'
        )):
            raise ValueError('Bond affinity requires bounded atom transitions')
        if getattr(args, 'atom_transition', False):
            if self.pointer is None:
                raise ValueError('Atom transitions require an atom pointer')
            self.transition = AtomTransition(
                tokenizer, args.dec_hidden_size, args.encoder_dim // 4,
                adaptive=getattr(args, 'adaptive_transition', False),
                coverage=getattr(args, 'transition_coverage', False),
                forecast=getattr(args, 'bond_forecast', False),
                affinity=affinity, endpoint_symbols=endpoint_symbols, continuation=continuation,
            )
        self.neighborhood = None
        binding = getattr(args, 'atom_binding', False)
        if binding and not (endpoint_symbols and getattr(args, 'bond_neighborhood', False)):
            raise ValueError('Atom binding requires endpoint symbols and bond neighborhoods')
        if getattr(args, 'bond_neighborhood', False):
            if self.transition is None:
                raise ValueError('Bond neighborhoods require atom transitions')
            self.neighborhood = BondNeighborhood(
                tokenizer, args.encoder_dim // 4, args.dec_hidden_size,
                coverage=getattr(args, 'bond_coverage', False),
                calibrated=getattr(args, 'coordinate_gain', False),
                branch=getattr(args, 'branch_decoder', False), binding=binding,
            )
        self.decoder_token_positions = getattr(args, 'decoder_token_positions', False)
        self.output_layer = nn.Linear(args.dec_hidden_size, self.vocab_size, bias=True)
        self.embeddings = Embeddings(
            word_vec_size=args.dec_hidden_size,
            word_vocab_size=self.vocab_size,
            word_padding_idx=PAD_ID,
            position_encoding=True,
            dropout=args.hidden_dropout)
        self.domain = None
        if getattr(args, 'domain_adapter', False):
            self.domain = DomainAdapter(args.dec_hidden_size, getattr(args, 'domain_rank', 8),
                                        getattr(args, 'domain_routes', 1))
            self.domain.attach(self.decoder.transformer_layers)

    def dec_embedding(self, tgt, step=None):
        pad_idx = self.embeddings.word_padding_idx
        tgt_pad_mask = tgt.data.eq(pad_idx).transpose(1, 2)
        if self.decoder_token_positions:
            emb = self.embeddings(tgt.transpose(0, 1), step=step).transpose(0, 1)
        elif getattr(self.args, 'batch_invariant_embedding', False):
            emb = self.embeddings(tgt.reshape(1, -1, 1)).reshape(*tgt.shape[:2], -1)
        else:
            emb = self.embeddings(tgt, step=step)
        assert emb.dim() == 3
        return emb, tgt_pad_mask

    def visual_context(self, encoder_out, local_features, heads=True):
        memory = self.enc_transform(encoder_out)
        if self.density is None:
            return memory, None, None
        delta, scale, maps = self.density(encoder_out, local_features)
        if not heads:
            scale = torch.zeros_like(scale)
        return memory + (delta * scale).to(memory.dtype), scale, maps

    def project_atoms(self, features, maps):
        if self.pointer is None:
            return None
        image = self.pointer.project(features, maps)
        if self.transition is not None:
            image = (*image, self.transition.project(features, self.pointer.positions))
            if self.transition.coordinates is not None:
                total = maps[:, 0].sum((1, 2), keepdim=True)
                image = (*image, total)
                if getattr(self.args, 'bounded_transition', False):
                    patches = math.prod(maps.shape[-2:]) // self.density.stride ** 2
                    image = (*image, sparse_attenuation(total.detach() / patches, self.density.decay))
                    if self.transition.affinity is not None:
                        image = (*image, *self.transition.affinity.encode(features))
        if self.neighborhood is not None:
            if self.neighborhood.binding is not None:
                image = (*image, *endpoint_labels(self.transition.affinity.symbols.readout, image[-1]))
            image = (*image, *self.neighborhood.encode(features, self.pointer.positions))
        return image

    def predict_atoms(self, hidden, tokens, image, scale, previous=None):
        state = labels = None
        if self.neighborhood is not None:
            image, field = image[:-2], image[-2:]
            if self.neighborhood.binding is not None:
                image, labels = image[:-2], image[-2:]
        logits = self.output_layer(hidden)
        scores = parents = cells = None
        auxiliary = ()
        if self.pointer is not None:
            seen = self.pointer.visits(tokens, hidden.size(1) == 1)
            logits, scores = self.pointer(logits, hidden, tokens, image[:2], scale, seen)
        if self.transition is not None:
            logits, hidden, parents, cells, *auxiliary = self.transition(
                logits, hidden, tokens, image[2], scores, scale, *image[3:]
            )
        if self.neighborhood is not None:
            logits, state = self.neighborhood(logits, hidden, tokens, parents, field, seen, scale, previous,
                                              endpoints=(cells, labels))
        return logits, hidden, state, scores, parents, cells, *auxiliary

    def forward(self, encoder_out, labels, label_lengths, logit_bias=None,
                ocr_memory=None, local_features=None, return_spatial=False, return_transition=False,
                return_forecast=False):
        mem_pad_mask = None
        if ocr_memory is not None:
            ocr_mem, mem_pad_mask = ocr_memory
            ocr_mem = ocr_mem.to(encoder_out.device, encoder_out.dtype)
            encoder_out = torch.cat([ocr_mem, encoder_out], dim=1)
        batch_size, max_len, _ = encoder_out.size()
        memory_bank, scale, maps = self.visual_context(encoder_out, local_features)
        self.route(memory_bank)

        tgt = labels.unsqueeze(-1)
        tgt_emb, tgt_pad_mask = self.dec_embedding(tgt)
        if self.history is not None:
            tgt_emb = self.history(tgt_emb, labels, self.history.project(local_features), scale)
        src_pad_mask = None
        if mem_pad_mask is not None:
            visual_len = max_len - ocr_mem.size(1)
            visual_pad = torch.zeros(
                batch_size, 1, visual_len, dtype=torch.bool,
                device=mem_pad_mask.device)
            src_pad_mask = torch.cat(
                [mem_pad_mask.to(memory_bank.device, dtype=torch.bool),
                 visual_pad], dim=2)
        dec_out, *_ = self.decoder(tgt_emb=tgt_emb, memory_bank=memory_bank,
                                   tgt_pad_mask=tgt_pad_mask,
                                   src_pad_mask=src_pad_mask, context_scale=scale)

        image = self.project_atoms(local_features, maps)
        logits, dec_out, _, scores, parents, cells, *auxiliary = self.predict_atoms(dec_out, labels, image, scale)
        if logit_bias is not None:
            logits = logits + logit_bias.to(logits.device, dtype=logits.dtype).unsqueeze(1)
        result = logits[:, :-1], labels[:, 1:], dec_out
        if return_forecast:
            if not auxiliary:
                raise ValueError('Bond forecast is not enabled')
            return *result, parents, cells, *auxiliary
        if return_transition:
            return *result, parents, cells
        return (*result, maps, scores) if return_spatial else result

    def decode(
        self,
        encoder_out,
        beam_size: int,
        n_best: int,
        min_length: int = 1,
        max_length: int = 256,
        labels=None,
        logit_bias=None,
        decode_constraints=None,
        mask_y_coordinate_context: bool = False,
        terminal_action_head=None,
        terminal_star_token_id: int | None = None,
        allow_sep: bool = False,
        sampling_temp: float = 0.0,
        keep_topk: int = 1,
        return_step_stats: bool = False,
        local_features=None,
        heads: bool = True,
    ):
        if int(beam_size) != 1:
            import warnings
            warnings.warn(
                "MolNexTR decoding is greedy-only (beam search is unsupported and "
                "was removed); clamping beam_size=%d to 1." % int(beam_size),
                stacklevel=2,
            )
            beam_size = 1
        batch_size, max_len, _ = encoder_out.size()
        memory_bank, scale, maps = self.visual_context(encoder_out, local_features, heads)
        self.gate = scale.reshape(-1).tolist() if scale is not None else None
        closed = scale is not None and not scale.count_nonzero()
        self.route(memory_bank)
        image = None if closed else self.project_atoms(local_features, maps)
        orig_labels = labels

        decode_strategy = GreedySearch(
            sampling_temp=float(sampling_temp), keep_topk=int(keep_topk), batch_size=batch_size, min_length=min_length, max_length=max_length,
            pad=PAD_ID, bos=SOS_ID, eos=EOS_ID,
            return_attention=False, return_hidden=True, return_step_stats=return_step_stats)

        results = {
            "predictions": None,
            "scores": None,
            "attention": None
        }

        _, memory_bank = decode_strategy.initialize(memory_bank=memory_bank)
        star_token_id = terminal_star_token_id
        star_budgets = None
        star_logit_bias = None
        generated_star_counts = None
        sep_id = getattr(self.tokenizer, "sep_id", None)
        if decode_constraints:
            star_token_id = decode_constraints.get(
                "star_token_id", star_token_id
            )
            star_budgets = decode_constraints.get("star_budgets")
            star_logit_bias = decode_constraints.get("star_logit_bias")
            if star_token_id is not None and star_budgets is not None:
                star_budgets = star_budgets.to(memory_bank.device, dtype=torch.long).view(-1)
                if star_budgets.numel() != memory_bank.size(0):
                    star_budgets = star_budgets[: memory_bank.size(0)]
                generated_star_counts = torch.zeros_like(star_budgets)
            if star_token_id is not None and star_logit_bias is not None:
                star_logit_bias = star_logit_bias.to(memory_bank.device, dtype=torch.float32).view(-1)
                if star_logit_bias.numel() != memory_bank.size(0):
                    star_logit_bias = star_logit_bias[: memory_bank.size(0)]
        if (
            terminal_action_head is not None
            and star_token_id is not None
            and generated_star_counts is None
        ):
            generated_star_counts = torch.zeros(
                memory_bank.size(0),
                dtype=torch.long,
                device=memory_bank.device,
            )

        output_mask_table = None
        if self.tokenizer.output_constraint and self.tokenizer.sep_xy:
            output_mask_table = torch.tensor(
                [self.tokenizer.get_output_mask(token) for token in range(len(self.tokenizer))],
                dtype=torch.bool, device=memory_bank.device,
            )

        grid = self.history.project(local_features) if self.history is not None and not closed else None
        prefix = None
        neighborhood = None
        for step in range(decode_strategy.max_length):
            emitted_tgt = decode_strategy.current_predictions.view(-1, 1, 1)
            tgt = emitted_tgt
            if labels is not None:
                label = labels[:, step].view(-1, 1, 1)
                mask = label.eq(MASK_ID).long()
                tgt = tgt * mask + label * (1 - mask)
            if mask_y_coordinate_context:
                is_y = torch.tensor(
                    [
                        self.tokenizer.is_y(int(token))
                        for token in emitted_tgt.view(-1).tolist()
                    ],
                    dtype=torch.bool,
                    device=emitted_tgt.device,
                ).view_as(emitted_tgt)
                tgt = torch.where(
                    is_y,
                    torch.full_like(tgt, MASK_ID),
                    tgt,
                )
            position = step if self.decoder_token_positions else None
            tgt_emb, tgt_pad_mask = self.dec_embedding(tgt, step=position)
            if self.history is not None and not closed:
                if labels is not None or mask_y_coordinate_context:
                    prefix = tgt[..., 0] if prefix is None else torch.cat((prefix, tgt[..., 0]), dim=1)
                tokens = prefix if prefix is not None else decode_strategy.alive_seq
                tgt_emb = self.history(tgt_emb, tokens, grid, scale)
            dec_out, dec_attn, *_ = self.decoder(tgt_emb=tgt_emb, memory_bank=memory_bank,
                                                 tgt_pad_mask=tgt_pad_mask, step=step, context_scale=scale,
                                                 context=not closed)

            attn = dec_attn.get("std", None)

            if closed:
                dec_logits, neighborhood = self.output_layer(dec_out).squeeze(1), None
            else:
                dec_logits, dec_out, neighborhood, *_ = self.predict_atoms(
                    dec_out, tokens if self.history is not None else None, image, scale, neighborhood
                )
                dec_logits = dec_logits.squeeze(1)
            if (
                not allow_sep
                and sep_id is not None
                and 0 <= int(sep_id) < dec_logits.size(-1)
            ):
                dec_logits[:, int(sep_id)] = float("-inf")
            if logit_bias is not None:
                step_bias = logit_bias.to(dec_logits.device, dtype=dec_logits.dtype)
                if step_bias.size(0) != dec_logits.size(0):
                    step_bias = step_bias[: dec_logits.size(0)]
                dec_logits = dec_logits + step_bias
            if (
                star_token_id is not None
                and star_logit_bias is not None
                and 0 <= int(star_token_id) < dec_logits.size(-1)
            ):
                step_star_bias = star_logit_bias.to(dec_logits.device, dtype=dec_logits.dtype)
                if step_star_bias.size(0) != dec_logits.size(0):
                    step_star_bias = step_star_bias[: dec_logits.size(0)]
                dec_logits[:, int(star_token_id)] = dec_logits[:, int(star_token_id)] + step_star_bias
            output_mask = None
            if output_mask_table is not None:
                output_mask = output_mask_table.index_select(0, emitted_tgt.reshape(-1))
            elif self.tokenizer.output_constraint:
                output_mask = torch.tensor(
                    [self.tokenizer.get_output_mask(token) for token in emitted_tgt.reshape(-1).tolist()],
                    dtype=torch.bool, device=dec_logits.device,
                )
            if (
                terminal_action_head is not None
                and star_token_id is not None
                and 0 <= int(star_token_id) < dec_logits.size(-1)
            ):
                constrained_for_top = dec_logits
                if output_mask is not None:
                    constrained_for_top = constrained_for_top.masked_fill(
                        output_mask,
                        float("-inf"),
                    )
                if step < int(min_length):
                    constrained_for_top = constrained_for_top.clone()
                    constrained_for_top[:, EOS_ID] = float("-inf")
                if (
                    star_budgets is not None
                    and generated_star_counts is not None
                ):
                    exhausted = generated_star_counts.ge(star_budgets)
                    if bool(exhausted.any()):
                        constrained_for_top = constrained_for_top.clone()
                        constrained_for_top[
                            exhausted, int(star_token_id)
                        ] = float("-inf")
                base_top = constrained_for_top.argmax(dim=-1)
                has_attachment = (
                    generated_star_counts.gt(0)
                    if generated_star_counts is not None
                    else torch.zeros_like(base_top, dtype=torch.bool)
                )
                eligible = (
                    base_top.eq(EOS_ID)
                    | base_top.eq(int(star_token_id))
                    | has_attachment
                )
                step_fraction = torch.full(
                    (dec_logits.size(0),),
                    float(step) / float(max(1, decode_strategy.max_length - 1)),
                    dtype=torch.float32,
                    device=dec_logits.device,
                )
                (
                    dec_logits,
                    _terminal_pair,
                    _terminal_stop_pair,
                ) = terminal_action_head.adjust_logits(
                    dec_out.squeeze(1),
                    dec_logits,
                    eos_token_id=EOS_ID,
                    star_token_id=int(star_token_id),
                    has_attachment=has_attachment,
                    step_fraction=step_fraction,
                    eligible=eligible,
                )
            log_probs = F.log_softmax(dec_logits, dim=-1)

            if output_mask is not None:
                log_probs.masked_fill_(output_mask, -10000)
            if (
                star_token_id is not None
                and star_budgets is not None
                and generated_star_counts is not None
                and 0 <= int(star_token_id) < log_probs.size(-1)
            ):
                exhausted = generated_star_counts.ge(star_budgets)
                if bool(exhausted.any()):
                    log_probs[exhausted, int(star_token_id)] = -10000

            if allow_sep and sep_id is not None:
                for row_index, emitted_sequence in enumerate(
                    decode_strategy.alive_seq.tolist()
                ):
                    allowed_ids = allowed_extension_token_ids(
                        self.tokenizer, emitted_sequence
                    )
                    if allowed_ids is None:
                        continue
                    grammar_mask = torch.ones_like(
                        log_probs[row_index], dtype=torch.bool
                    )
                    if allowed_ids:
                        grammar_mask[list(allowed_ids)] = False
                    else:
                        grammar_mask[EOS_ID] = False
                    log_probs[row_index].masked_fill_(grammar_mask, -10000)

            label = labels[:, step + 1] if labels is not None and step + 1 < labels.size(1) else None
            decode_strategy.advance(log_probs, attn, dec_out, label)
            if (
                star_token_id is not None
                and generated_star_counts is not None
                and decode_strategy.current_predictions.numel() == generated_star_counts.numel()
            ):
                generated_star_counts = generated_star_counts + decode_strategy.current_predictions.eq(
                    int(star_token_id)
                ).long()
            any_finished = decode_strategy.is_finished.any()
            select_indices = decode_strategy.select_indices
            if select_indices is not None and beam_size > 1:
                memory_bank = memory_bank.index_select(0, select_indices)
                if labels is not None:
                    labels = labels.index_select(0, select_indices)
                if logit_bias is not None:
                    logit_bias = logit_bias.index_select(0, select_indices.to(logit_bias.device))
                if star_budgets is not None:
                    star_budgets = star_budgets.index_select(0, select_indices.to(star_budgets.device))
                if star_logit_bias is not None:
                    star_logit_bias = star_logit_bias.index_select(0, select_indices.to(star_logit_bias.device))
                if generated_star_counts is not None:
                    generated_star_counts = generated_star_counts.index_select(
                        0,
                        select_indices.to(generated_star_counts.device),
                    )
                self.map_state(lambda state, dim: state.index_select(dim, select_indices))
            if any_finished:
                decode_strategy.update_finished()
                if decode_strategy.done:
                    break

            select_indices = decode_strategy.select_indices
            if any_finished and beam_size == 1:
                if prefix is not None:
                    prefix = prefix.index_select(0, select_indices)
                if grid is not None:
                    grid = grid.index_select(0, select_indices)
                if neighborhood is not None:
                    neighborhood = tuple(t.index_select(0, select_indices) for t in neighborhood)
                if scale is not None:
                    scale = scale.index_select(0, select_indices)
                if image is not None:
                    image = tuple(t.index_select(0, select_indices) for t in image)
                memory_bank = memory_bank.index_select(0, select_indices)
                if labels is not None:
                    labels = labels.index_select(0, select_indices)
                if logit_bias is not None:
                    logit_bias = logit_bias.index_select(0, select_indices.to(logit_bias.device))
                if star_budgets is not None:
                    star_budgets = star_budgets.index_select(0, select_indices.to(star_budgets.device))
                if star_logit_bias is not None:
                    star_logit_bias = star_logit_bias.index_select(0, select_indices.to(star_logit_bias.device))
                if generated_star_counts is not None:
                    generated_star_counts = generated_star_counts.index_select(
                        0,
                        select_indices.to(generated_star_counts.device),
                    )
                self.map_state(lambda state, dim: state.index_select(dim, select_indices))

        results["scores"] = decode_strategy.scores
        results["token_scores"] = decode_strategy.token_scores
        results["predictions"] = decode_strategy.predictions
        results["attention"] = decode_strategy.attention
        results["hidden"] = decode_strategy.hidden
        if orig_labels is not None:
            for i in range(batch_size):
                pred = results["predictions"][i][0]
                label = orig_labels[i][1:len(pred) + 1]
                mask = label.eq(MASK_ID).long()
                pred = pred[:len(label)]
                results["predictions"][i][0] = pred * mask + label * (1 - mask)

        return (results["predictions"], results['scores'], results["token_scores"], results["hidden"],
                decode_strategy.second_scores, decode_strategy.entropy_scores)

    def map_state(self, fn):
        def _recursive_map(struct, batch_dim=0):
            for k, v in struct.items():
                if v is not None:
                    if isinstance(v, dict):
                        _recursive_map(v)
                    else:
                        struct[k] = fn(v, batch_dim)

        if self.decoder.state["cache"] is not None:
            _recursive_map(self.decoder.state["cache"])
        if self.domain is not None and self.domain.route is not None:
            self.domain.route = fn(self.domain.route, 0)

    def _step_logits(self, tgt_token, memory_bank, step, logit_bias=None):
        tgt = tgt_token.view(-1, 1, 1)
        tgt_emb, tgt_pad_mask = self.dec_embedding(tgt)
        dec_out, _dec_attn, *_ = self.decoder(
            tgt_emb=tgt_emb, memory_bank=memory_bank,
            tgt_pad_mask=tgt_pad_mask, step=step)
        dec_logits = self.output_layer(dec_out).squeeze(1)
        if logit_bias is not None:
            step_bias = logit_bias.to(dec_logits.device, dtype=dec_logits.dtype)
            if step_bias.size(0) != dec_logits.size(0):
                step_bias = step_bias[: dec_logits.size(0)]
            dec_logits = dec_logits + step_bias
        return dec_logits, dec_out


class GraphPredictor(nn.Module):
    def __init__(self, decoder_dim, coords=False, compact=False, image_width=None, segment_neighbors=0):
        super(GraphPredictor, self).__init__()
        self.coords = coords
        self.compact = compact
        self.mlp = nn.Sequential(
            nn.Linear(decoder_dim * 2, decoder_dim), nn.GELU(),
            nn.Linear(decoder_dim, 7)
        )
        self.local_image = None
        if image_width is not None:
            self.local_image = nn.Sequential(
                nn.LayerNorm(image_width), nn.Linear(image_width, decoder_dim), nn.GELU(),
                nn.Linear(decoder_dim, decoder_dim),
            )
            nn.init.zeros_(self.local_image[-1].weight)
            nn.init.zeros_(self.local_image[-1].bias)
        if segment_neighbors and image_width is None:
            raise ValueError('Bond segment features require local image features')
        self.segment_head = BondSegmentHead(image_width, segment_neighbors) if segment_neighbors else None
        if coords:
            self.coords_mlp = nn.Sequential(
                nn.Linear(decoder_dim, decoder_dim), nn.GELU(),
                nn.Linear(decoder_dim, 2)
            )

    def forward(self, hidden, indices=None, *, image=None, points=None):
        b, l, dim = hidden.size()
        if indices is None:
            index = [i for i in range(3, l, 3)]
            hidden = hidden[:, index]
        else:
            batch_id = torch.arange(b).unsqueeze(1).expand_as(indices).reshape(-1)
            indices = indices.view(-1)
            hidden = hidden[batch_id, indices].view(b, -1, dim)
        if self.local_image is not None:
            if image.ndim == 3:
                batch, cells, channels = image.shape
                side = math.isqrt(cells)
                if side * side != cells:
                    raise ValueError('Flattened local bond features require a square grid')
                image = image.reshape(batch, side, side, channels)
            image = image.permute(0, 3, 1, 2)
            points = points.to(device=image.device, dtype=image.dtype)
            valid = (points.ge(0) & points.le(1)).all(dim=-1, keepdim=True)
            points = torch.where(valid, points, 0.5)
            grid = points.unsqueeze(2).mul(2).sub(1)
            features = F.grid_sample(image, grid, padding_mode='border', align_corners=False)
            hidden = hidden + self.local_image(features.squeeze(-1).transpose(1, 2)) * valid
        logits = self.edge_logits(hidden)
        if self.segment_head is not None:
            logits = self.segment_head(logits, image, points, valid)
        results = {'edges': logits.permute(0, 3, 1, 2)}
        if self.coords:
            results['coords'] = self.coords_mlp(hidden)
        return results

    def edge_logits(self, hidden):
        batch, atoms, width = hidden.shape
        reduced_precision = hidden.dtype not in (torch.float32, torch.float64) or torch.is_autocast_enabled()
        if reduced_precision and (not self.compact or atoms <= 128):
            pairs = torch.cat((
                hidden.unsqueeze(2).expand(batch, atoms, atoms, width),
                hidden.unsqueeze(1).expand(batch, atoms, atoms, width),
            ), dim=-1)
            return self.mlp(pairs)

        projection, activation, classifier = self.mlp
        first, second = projection.weight.split(width, dim=1)
        left = F.linear(hidden, first, projection.bias)
        right = F.linear(hidden, second).unsqueeze(1)
        def classify(block, other):
            return classifier(activation(block.unsqueeze(2) + other))

        if torch.is_grad_enabled():
            if atoms <= 128:
                return classify(left, right)
            blocks = [checkpoint(classify, block, right, use_reentrant=False)
                      for block in left.split(64, dim=1)]
        else:
            blocks = [classify(block, right) for block in left.split(64, dim=1)]
        return torch.cat(blocks, dim=1)


def get_edge_prediction(edge_prob):
    edge_prob = np.asarray(edge_prob)
    if edge_prob.size == 0:
        return [], {}
    row, col = np.triu_indices(edge_prob.shape[0], k=1)
    reverse = REVERSE_EDGE_CLASSES
    forward = (edge_prob[row, col] + edge_prob[col, row][:, reverse]) / 2
    edge_prob[row, col] = forward
    edge_prob[col, row] = forward[:, reverse]
    prediction = np.argmax(edge_prob, axis=2)
    selected = prediction[row, col] != 0
    bond_scores = dict(zip(
        zip(row[selected].tolist(), col[selected].tolist(), strict=True),
        forward[selected].max(axis=1).tolist(),
        strict=True,
    ))
    return prediction.tolist(), bond_scores

def decode_terminal_dummy_single_bond_map(
    edge_prob,
    edge_prediction,
    edge_scores,
    symbols,
):
    symbols = list(symbols or [])
    dummy_indices = [
        index for index, symbol in enumerate(symbols)
        if "*" in str(symbol)
    ]
    if len(dummy_indices) != 1:
        return edge_prediction, edge_scores, None
    dummy_index = int(dummy_indices[0])
    anchors = [index for index in range(len(symbols)) if index != dummy_index]
    probabilities = np.asarray(edge_prob)
    if (
        not anchors
        or probabilities.ndim != 3
        or probabilities.shape[:2] != (len(symbols), len(symbols))
        or probabilities.shape[2] < 2
    ):
        return edge_prediction, edge_scores, None
    action_scores = []
    single_probabilities = []
    for anchor_index in anchors:
        no_bond = max(
            1.0e-12,
            0.5 * (
                float(probabilities[dummy_index, anchor_index, 0])
                + float(probabilities[anchor_index, dummy_index, 0])
            ),
        )
        single = max(
            1.0e-12,
            0.5 * (
                float(probabilities[dummy_index, anchor_index, 1])
                + float(probabilities[anchor_index, dummy_index, 1])
            ),
        )
        action_scores.append(math.log(single) - math.log(no_bond))
        single_probabilities.append(single)
    constrained = [list(row) for row in edge_prediction]
    for index in range(len(symbols)):
        constrained[dummy_index][index] = 0
        constrained[index][dummy_index] = 0
    constrained_scores = {
        key: value
        for key, value in dict(edge_scores or {}).items()
        if dummy_index not in key
    }

    valid_anchor_locals = []
    try:
        from rdkit import Chem, rdBase
        from .chemical import _atom_from_predicted_symbol

        log_block = rdBase.BlockLogs()
        bond_types = {
            1: Chem.BondType.SINGLE,
            2: Chem.BondType.DOUBLE,
            3: Chem.BondType.TRIPLE,
            4: Chem.BondType.AROMATIC,
            5: Chem.BondType.SINGLE,
            6: Chem.BondType.SINGLE,
        }
        for local_index, anchor_index in enumerate(anchors):
            try:
                editable = Chem.RWMol()
                atom_indices = []
                for symbol in symbols:
                    atom = (
                        Chem.Atom(0)
                        if "*" in str(symbol)
                        else _atom_from_predicted_symbol(str(symbol))
                    )
                    atom_indices.append(editable.AddAtom(atom))
                for left in range(len(symbols)):
                    if left == dummy_index:
                        continue
                    for right in range(left + 1, len(symbols)):
                        if right == dummy_index:
                            continue
                        bond_type = bond_types.get(int(edge_prediction[left][right]))
                        if bond_type is not None:
                            editable.AddBond(
                                atom_indices[left],
                                atom_indices[right],
                                bond_type,
                            )
                editable.AddBond(
                    atom_indices[dummy_index],
                    atom_indices[anchor_index],
                    Chem.BondType.SINGLE,
                )
                candidate = editable.GetMol()
                Chem.SanitizeMol(candidate)
                valid_anchor_locals.append(local_index)
            except Exception:
                continue
        del log_block
    except Exception:
        valid_anchor_locals = []

    if not valid_anchor_locals:
        return constrained, constrained_scores, {
            "dummy_index": dummy_index,
            "anchor_index": -1,
            "bond_type": 0,
            "action_score": None,
            "candidate_count": len(anchors),
            "valid_candidate_count": 0,
        }
    best_local = max(valid_anchor_locals, key=lambda index: action_scores[index])
    anchor_index = int(anchors[best_local])
    constrained[dummy_index][anchor_index] = 1
    constrained[anchor_index][dummy_index] = 1
    constrained_scores[tuple(sorted((dummy_index, anchor_index)))] = float(
        single_probabilities[best_local]
    )
    return constrained, constrained_scores, {
        "dummy_index": dummy_index,
        "anchor_index": anchor_index,
        "bond_type": 1,
        "action_score": float(action_scores[best_local]),
        "candidate_count": len(anchors),
        "valid_candidate_count": len(valid_anchor_locals),
    }


def decode_bond_limit(atom_count):
    return max(MAX_DECODE_BONDS, int(np.ceil(MAX_DECODE_BOND_RATIO * max(atom_count, 1))))


DRAFT_DECODE_ISSUES = ('molnextr_decode_invalid_symbols:', 'molnextr_decode_missing_eos')


def draftable_decode(issue):
    return str(issue or '').startswith(DRAFT_DECODE_ISSUES)


def _balanced(text: str) -> bool:
    depth = 0
    for char in text:
        depth += (char == "(") - (char == ")")
        if depth < 0:
            return False
    return depth == 0


def invalid_decode_symbol(symbol):
    text = str(symbol or "").strip()
    if len(text) > MAX_DECODE_SYMBOL_LEN:
        return text
    if not (text.startswith("[") and text.endswith("]")):
        return ""
    label = text[1:-1].strip()
    if not label or len(label) > MAX_DECODE_SYMBOL_LEN - 2:
        return text
    if re.fullmatch(r"\d*:?\*", label):
        return ""
    if label in ABBREVIATIONS:
        return ""
    atom_match = re.fullmatch(r"(?:\d+)?([A-Z][a-z]?)(?:@{1,2})?(?:H\d*)?(?:[+-]\d*)?", label)
    if atom_match and atom_match.group(1) in ELEMENT_SET:
        return ""
    aromatic_atom_match = re.fullmatch(r"([cnops])(?:H\d*)?(?:[+-]\d*)?", label)
    if aromatic_atom_match and aromatic_atom_match.group(1).upper() in ELEMENT_SET:
        return ""
    if re.fullmatch(r"R[A-Za-z0-9]*(?:'+)?", label):
        return ""
    if re.fullmatch(r"R'+", label):
        return ""
    if re.fullmatch(r"[A-Z][A-Za-z]?\d{1,2}(?:'+)?", label):
        return ""
    if re.fullmatch(r"[A-Z]'+", label):
        return ""
    if re.fullmatch(r"[A-Z]", label):
        return ""
    if re.fullmatch(r"[A-Za-z0-9(][A-Za-z0-9'()*+,\-]*", label) and _balanced(label) and not label.isdigit():
        return text if re.search(r"(.)\1{2,}", label) else ""
    if is_markush_label(label):
        return ""
    return text


class Decoder(nn.Module):
    def __init__(self, args, tokenizer):
        super(Decoder, self).__init__()
        self.args = args
        self.formats = args.formats
        self.tokenizer = tokenizer
        decoder = {}
        local_image_edges = getattr(args, 'local_image_edges', False)
        for format_ in args.formats:
            if format_ == 'edges':
                decoder['edges'] = GraphPredictor(
                    args.dec_hidden_size,
                    coords=args.continuous_coords,
                    compact=local_image_edges and (
                        (getattr(args, 'chartok_max_len', None) or 0) > FORMAT_INFO['chartok_coords']['compact_threshold']
                    ),
                    image_width=args.encoder_dim // 4 if local_image_edges else None,
                    segment_neighbors=getattr(args, 'bond_segment_neighbors', 0),
                )
            else:
                decoder[format_] = TransformerDecoderAR(args, tokenizer[format_])
        if getattr(args, 'atom_refinement', False):
            if not {'chartok_coords', 'edges'} <= decoder.keys() or args.continuous_coords:
                raise ValueError('Coordinate refinement requires discrete atoms and edges')
            decoder['atom_refinement'] = AtomRefinement(
                args.dec_hidden_size, args.encoder_dim // 4, args.coord_bins,
                density_scaled=getattr(args, 'graph_density', False), decay=getattr(args, 'sparse_decay', 0.),
            )
        self.decoder = nn.ModuleDict(decoder)
        self.compute_confidence = args.compute_confidence
        pose_mode = getattr(args, "atom_pose_mode", "")
        self.atom_pose = (
            ImageAtomPose(
                args.dec_hidden_size, args.encoder_dim // 4, refine=pose_mode == "spatial_offset",
                fine_width=args.encoder_dim // 8 if getattr(args, "atom_pose_fine_grid", False) else 0,
                coarse_first=bool(getattr(args, "atom_pose_coarse_weight", 0.0)),
            )
            if getattr(args, "atom_pose_head", False) and pose_mode in ("spatial", "spatial_offset")
            else None
        )

        self.pose_conditioned_edges = getattr(args, 'pose_conditioned_edges', False)
        if self.pose_conditioned_edges and (self.atom_pose is None or not local_image_edges):
            raise ValueError('Pose-conditioned edges require local image edges and spatial atom pose')

        self.markush_position = (
            MarkushPositionHead(args.dec_hidden_size) if getattr(args, 'position_head', False)
            else None
        )
        self.atom_refiner_fine = bool(getattr(args, 'atom_refiner_fine', False))
        self.atom_refiner_trust = getattr(args, 'atom_refiner_trust', 1.)
        self.atom_refiner_graph_atoms = getattr(args, 'atom_refiner_graph_atoms', 100)
        self.atom_refiner = None
        if getattr(args, 'atom_refiner', False):
            if 'chartok_coords' not in decoder or args.continuous_coords:
                raise ValueError('Atom refinement by sampling requires discrete chartok coordinates')
            scales = [args.encoder_dim // 4]
            if self.atom_refiner_fine:
                scales.insert(0, args.encoder_dim // 8)
            self.atom_refiner = AtomRefiner(
                args.dec_hidden_size, scales, layers=getattr(args, 'atom_refiner_layers', 3), uncertainty=True,
            )

    def atom_context(self, hidden, indices, tokens, stages):
        tokenizer = self.tokenizer['chartok_coords']
        indices = indices.to(hidden.device)
        hidden = hidden.gather(1, indices.clamp_min(0)[..., None].expand(-1, -1, hidden.size(-1))).float()
        scales = [ImageAtomPose.image_grid(stage).permute(0, 3, 1, 2).float() for stage in stages]
        return hidden, scales, tokenizer.sequence_points(tokens.to(hidden.device), indices)

    def refine_atoms(self, hidden, indices, tokens, stages):
        if self.atom_refiner is None:
            raise ValueError('Atom refinement by sampling is disabled')
        atoms, scales, reference = self.atom_context(hidden, indices, tokens, stages)
        indices = indices.to(hidden.device)
        refined = [self.refine_image(atoms[b:b + 1], [scale[b:b + 1] for scale in scales], reference[b:b + 1],
                                     indices[b:b + 1].gt(0)) for b in range(hidden.size(0))]
        return tuple(torch.cat(part) for part in zip(*refined, strict=True))

    def refine_image(self, atoms, scales, reference, valid):
        position, _, _, spread = self.atom_refiner(atoms, scales, reference)
        trusted = (spread.amax(-1) < self.atom_refiner_trust) & valid
        moved = reanchor(reference[0], torch.where(trusted[..., None], position, reference)[0], trusted[0])
        if moved is not None and (moved - reference[0]).norm(dim=-1).max() > 2 / scales[-1].shape[-1]:
            reference = moved[None]
            position, _, _, spread = self.atom_refiner(atoms, scales, reference)
            trusted = (spread.amax(-1) < self.atom_refiner_trust) & valid
        return (torch.where(trusted[..., None], position, reference), spread / scales[-1].shape[-1], trusted)

    def forward(self, encoder_out, hiddens, refs, logit_biases=None,
                ocr_memory=None):
        results = {}
        refs = to_device(refs, encoder_out.device)
        logit_biases = logit_biases or {}
        for format_ in self.formats:
            if format_ == 'edges':
                atom_format = next(
                    name for name in ('atomtok_coords', 'chartok_coords') if name in results
                )
                graph = self.decoder['edges']
                local = {'image': hiddens[1], 'points': refs['atom_pose']} if graph.local_image is not None else {}
                predictions = graph(results[atom_format][2], indices=refs['atom_indices'][0], **local)
                targets = {'edges': refs['edges']}
                if 'coords' in predictions:
                    targets['coords'] = refs['coords']
                results['edges'] = (predictions, targets)
            else:
                labels, label_lengths = refs[format_]
                results[format_] = self.decoder[format_](
                    encoder_out,
                    labels,
                    label_lengths,
                    logit_bias=logit_biases.get(format_),
                    ocr_memory=ocr_memory,
                    local_features=hiddens[1] if self.decoder[format_].history is not None else None,
                )
        return results

    def decode(
        self,
        encoder_out,
        hiddens=None,
        refs=None,
        beam_size=1,
        n_best=1,
        logit_biases=None,
        decode_constraints=None,
        return_atom_hidden=False,
        mask_y_coordinate_context=False,
        terminal_action_head=None,
        terminal_star_token_id=None,
        structured_terminal_dummy_edge=False,
        allow_sep: bool = False,
        sampling_temp: float = 0.0,
        keep_topk: int = 1,
        unique_pose_cells: bool = False,
        compute_confidence: bool | None = None,
        heads: bool = True,
    ):
        compute = self.compute_confidence if compute_confidence is None else compute_confidence
        if self.atom_refiner is not None and hiddens is None:
            raise ValueError('Atom refinement by sampling requires encoder features')
        results = {}
        predictions = []
        logit_biases = logit_biases or {}
        decode_constraints = decode_constraints or {}
        for format_ in self.formats:
            if format_ in ['atomtok', 'atomtok_coords', 'chartok_coords']:
                max_len, atom_limit = decode_limits(self.args, format_)
                results[format_] = self.decoder[format_].decode(
                    encoder_out,
                    beam_size,
                    n_best,
                    max_length=max_len,
                    logit_bias=logit_biases.get(format_),
                    decode_constraints=decode_constraints.get(format_),
                    mask_y_coordinate_context=bool(mask_y_coordinate_context),
                    terminal_action_head=(
                        terminal_action_head if format_ == 'chartok_coords' else None
                    ),
                    terminal_star_token_id=(
                        terminal_star_token_id if format_ == 'chartok_coords' else None
                    ),
                    allow_sep=(allow_sep if format_ == 'chartok_coords' else False),
                    sampling_temp=float(sampling_temp),
                    keep_topk=int(keep_topk),
                    return_step_stats=bool(compute),
                    local_features=hiddens[1] if self.decoder[format_].history is not None else None,
                    heads=heads,
                )
                gates = self.decoder[format_].gate
                outputs, scores, token_scores, _, second_scores, entropy_scores = results[format_]
                beam_preds = [[self.tokenizer[format_].sequence_to_smiles(x.tolist()) for x in pred]
                              for pred in outputs]
                predictions = []
                for pred in beam_preds:
                    if pred:
                        predictions.append({format_: pred[0]})
                    else:
                        predictions.append({
                            format_: {"smiles": "", "symbols": [], "coords": [], "indices": []},
                            "decode_quality_issue": "molnextr_decode_missing_eos",
                            "decode_atom_count": 0,
                        })
                for i, pred in enumerate(predictions):
                    sequence = outputs[i][0].tolist() if len(outputs[i]) else []
                    symbols = pred[format_].get('symbols') or []
                    atom_count = len(symbols)
                    pred['decode_atom_count'] = atom_count
                    pred[format_]['_token_sequence'] = list(sequence)
                    if gates is not None:
                        pred['long_graph_gate'] = float(gates[i])
                    if EOS_ID not in sequence:
                        pred['decode_quality_issue'] = 'molnextr_decode_missing_eos'
                    elif atom_count > atom_limit:
                        pred['decode_quality_issue'] = f'molnextr_decode_atom_limit_exceeded:{atom_count}'
                    else:
                        bad_symbols = [symbol for symbol in symbols if invalid_decode_symbol(symbol)]
                        if bad_symbols:
                            pred['decode_quality_issue'] = (
                                'molnextr_decode_invalid_symbols:' + ','.join(bad_symbols[:3])
                            )
                if compute:
                    for i in range(len(predictions)):
                        sequence = (
                            outputs[i][0].tolist()
                            if i < len(outputs) and len(outputs[i])
                            else []
                        )
                        if (
                            predictions[i].get('decode_quality_issue')
                            or i >= len(token_scores)
                            or not token_scores[i]
                            or i >= len(scores)
                            or not scores[i]
                        ):
                            predictions[i][format_]['atom_scores'] = []
                            predictions[i][format_].pop('average_token_score', None)
                            continue
                        indices = np.array(predictions[i][format_]['indices']) - 3
                        if format_ == 'chartok_coords':
                            atom_scores = []
                            for symbol, index in zip(predictions[i][format_]['symbols'], indices):
                                atom_score = (np.prod(token_scores[i][0][index - len(symbol) + 1:index + 1])
                                              ** (1 / len(symbol))).item()
                                atom_scores.append(atom_score)
                        else:
                            atom_scores = np.array(token_scores[i][0])[indices].tolist()
                        predictions[i][format_]['atom_scores'] = atom_scores
                        predictions[i][format_]['average_token_score'] = scores[i][0]
                        predictions[i][format_]['token_scores'] = list(token_scores[i][0])
                        predictions[i][format_]['second_scores'] = second_scores[i][0]
                        predictions[i][format_]['entropy_scores'] = entropy_scores[i][0]
                        if allow_sep and getattr(self.tokenizer[format_], 'sep_id', None) in sequence:
                            sep_position = sequence.index(
                                self.tokenizer[format_].sep_id
                            )
                            extension_scores = []
                            for token_position in range(
                                sep_position + 1, len(sequence)
                            ):
                                if sequence[token_position] in (
                                    EOS_ID,
                                    PAD_ID,
                                    self.tokenizer[format_].sep_id,
                                ):
                                    break
                                if token_position < len(token_scores[i][0]):
                                    extension_scores.append(
                                        max(
                                            float(token_scores[i][0][token_position]),
                                            1.0e-12,
                                        )
                                    )
                            if extension_scores:
                                predictions[i][format_][
                                    'attachment_extension_score'
                                ] = float(
                                    math.exp(
                                        sum(math.log(value) for value in extension_scores)
                                        / len(extension_scores)
                                    )
                                )
            if format_ == 'edges':
                if 'atomtok_coords' in results:
                    atom_format = 'atomtok_coords'
                elif 'chartok_coords' in results:
                    atom_format = 'chartok_coords'
                else:
                    raise NotImplemented
                dec_out = results[atom_format][3]
                pose_images = (
                    self.atom_pose.image_features(hiddens[1], hiddens[0]) if self.pose_conditioned_edges else None
                )
                for i in range(len(dec_out)):
                    issue = predictions[i].get('decode_quality_issue')
                    if (issue and not draftable_decode(issue)) or i >= len(dec_out) or len(dec_out[i]) == 0:
                        if not issue:
                            predictions[i]['decode_quality_issue'] = 'molnextr_decode_missing_eos'
                        atom_count = len(predictions[i][atom_format].get('symbols') or [])
                        predictions[i]['edges'] = [[0] * atom_count for _ in range(atom_count)]
                        if compute:
                            predictions[i]['edge_scores'] = {}
                            predictions[i][atom_format].pop('average_token_score', None)
                        continue
                    hidden = dec_out[i][0].unsqueeze(0)
                    indices = torch.LongTensor(predictions[i][atom_format]['indices']).unsqueeze(0)
                    if return_atom_hidden or self.pose_conditioned_edges:
                        gather_indices = indices.to(hidden.device).clamp(
                            min=0,
                            max=max(0, hidden.size(1) - 1),
                        )
                        atoms = hidden[0].index_select(0, gather_indices[0]).detach()
                        if return_atom_hidden:
                            predictions[i]['_decoder_atom_hidden'] = atoms
                    graph = self.decoder['edges']
                    local = {}
                    if graph.local_image is not None:
                        if self.pose_conditioned_edges:
                            pose = self.atom_pose(atoms, pose_images[i], unique=unique_pose_cells)
                            if return_atom_hidden:
                                predictions[i]['_decoder_edge_pose'] = pose
                            points = pose.unsqueeze(0)
                        else:
                            points = hidden.new_tensor(predictions[i][atom_format]['coords']).reshape(1, -1, 2)
                        local = {'image': hiddens[1][i:i + 1], 'points': points}
                    pred = graph(hidden, indices, **local)
                    prob = F.softmax(pred['edges'].squeeze(0).permute(1, 2, 0), dim=2).detach().cpu().numpy()
                    edge_pred, edge_score = get_edge_prediction(prob)
                    if structured_terminal_dummy_edge:
                        (
                            edge_pred,
                            edge_score,
                            structured_edge_action,
                        ) = decode_terminal_dummy_single_bond_map(
                            prob,
                            edge_pred,
                            edge_score,
                            predictions[i][atom_format].get('symbols') or [],
                        )
                        if structured_edge_action is not None:
                            predictions[i][
                                'structured_terminal_edge_action'
                            ] = structured_edge_action
                    bond_count = len(edge_score)
                    bond_limit = decode_bond_limit(len(predictions[i][atom_format].get('symbols') or []))
                    if bond_count > bond_limit:
                        predictions[i]['decode_quality_issue'] = (
                            f'molnextr_decode_bond_limit_exceeded:{bond_count}>{bond_limit}'
                        )
                        atom_count = len(predictions[i][atom_format].get('symbols') or [])
                        predictions[i]['edges'] = [[0] * atom_count for _ in range(atom_count)]
                        if compute:
                            predictions[i]['edge_scores'] = {}
                            predictions[i][atom_format].pop('average_token_score', None)
                        del hidden, indices, pred, prob, edge_score, edge_pred
                        continue
                    predictions[i]['edges'] = edge_pred
                    if issue:
                        del hidden, indices, pred, prob, edge_score, edge_pred
                        continue
                    if self.atom_refiner is not None and indices.numel():
                        refined, spread, trusted = self.refine_atoms(
                            hidden, indices,
                            torch.tensor([SOS_ID, *predictions[i][atom_format]['_token_sequence']], device=hidden.device)[None],
                            [hiddens[level][i:i + 1] for level in ((0, 1) if self.atom_refiner_fine else (1,))],
                        )
                        atoms = predictions[i][atom_format]
                        atoms['_token_coords'] = atoms['coords']
                        atoms['_refined_coords'] = refined[0].tolist()
                        if len(atoms['symbols']) >= self.atom_refiner_graph_atoms:
                            atoms['coords'] = atoms['_refined_coords']
                        predictions[i]['_atom_refiner'] = {
                            'spread': spread[0].tolist(), 'trusted': trusted[0].tolist(),
                        }
                    elif 'atom_refinement' in self.decoder and indices.numel():
                        atoms = predictions[i][atom_format]
                        points = torch.as_tensor(atoms['coords'], dtype=torch.float32, device=hidden.device)
                        refined = self.decoder['atom_refinement'](
                            hidden, indices, hiddens[1][i:i + 1], points[None], pred['edges'])
                        atoms['coords'] = refined[0].tolist()
                    if compute:
                        predictions[i]['edge_scores'] = edge_score
                        edge_score_values = list(edge_score.values())
                        predictions[i]['edge_score_product'] = (
                            np.sqrt(np.prod(edge_score_values)).item()
                            if edge_score_values else 1.0
                        )
                        predictions[i]['overall_score'] = predictions[i][atom_format]['average_token_score'] * \
                                                          predictions[i]['edge_score_product']
                        predictions[i][atom_format].pop('average_token_score')
                        predictions[i].pop('edge_score_product')
                    del hidden, indices, pred, prob, edge_score
                if allow_sep and atom_format == 'chartok_coords':
                    for prediction in predictions:
                        if prediction.get('decode_quality_issue'):
                            continue
                        atom_data = prediction.get(atom_format) or {}
                        extension_score = atom_data.get(
                            'attachment_extension_score'
                        )
                        try:
                            materialized_edges, extension_metadata = (
                                materialize_attachment_extension(
                                    atom_data,
                                    prediction.get('edges') or [],
                                    sep_count=int(
                                        atom_data.get(
                                            'extension_sep_count', 0
                                        )
                                    ),
                                    invalid_extension_tokens=bool(
                                        atom_data.get(
                                            'extension_has_invalid_tokens',
                                            False,
                                        )
                                    ),
                                    attachment_confidence=extension_score,
                                )
                            )
                        except AttachmentExtensionError as exc:
                            prediction['decode_quality_issue'] = (
                                'molnextr_invalid_attachment_extension:'
                                + str(exc)
                            )
                            continue
                        prediction['edges'] = materialized_edges
                        prediction['attachment_extension'] = extension_metadata
                        prediction['decode_atom_count'] = len(
                            atom_data.get('symbols') or []
                        )
                        if compute:
                            anchor_index = extension_metadata[
                                'anchor_atom_index'
                            ]
                            dummy_index = extension_metadata[
                                'dummy_atom_index'
                            ]
                            prediction.setdefault('edge_scores', {})[
                                (anchor_index, dummy_index)
                            ] = float(extension_score or 0.0)
                for decoder in self.decoder.values():
                    if hasattr(decoder, "decoder") and hasattr(decoder.decoder, "state"):
                        decoder.decoder.state["cache"] = None
                        decoder.decoder.state["src"] = None
                results.clear()
        return predictions
