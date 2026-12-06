
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActivationFunction:
    relu = "relu"
    gelu = "gelu"


def sequence_mask(lengths, max_len=None):
    if max_len is None:
        max_len = lengths.max()
    arange = torch.arange(max_len, device=lengths.device, dtype=lengths.dtype)
    return arange < lengths.unsqueeze(1)


class DecoderBase(nn.Module):
    def __init__(self):
        super(DecoderBase, self).__init__()


    def init_state(self, src, memory_bank, enc_hidden):
        pass

    def map_state(self, fn):
        pass

    def detach_state(self):
        pass

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class MultiHeadedAttention(nn.Module):
    def __init__(self, head_count, model_dim, dropout=0.1,
                 max_relative_positions=0):
        assert model_dim % head_count == 0
        super(MultiHeadedAttention, self).__init__()

        self.dim_per_head = model_dim // head_count
        self.model_dim = model_dim
        self.head_count = head_count
        self.dropout = nn.Dropout(dropout)

        self.linear_keys = nn.Linear(model_dim, head_count * self.dim_per_head, bias=True)
        self.linear_values = nn.Linear(model_dim, head_count * self.dim_per_head, bias=True)
        self.linear_query = nn.Linear(model_dim, head_count * self.dim_per_head, bias=True)
        self.softmax = nn.Softmax(dim=-1)
        self.final_linear = nn.Linear(head_count * self.dim_per_head, model_dim, bias=True)

        self.max_relative_positions = max_relative_positions
        if max_relative_positions > 0:
            vocab_size = max_relative_positions * 2 + 1
            self.relative_positions_embeddings = nn.Embedding(
                vocab_size, self.dim_per_head
            )

    def _relative_position_bucket(self, relative_positions):
        return relative_positions

    def forward(self, key, value, query, mask=None, layer_cache=None,
                attn_type=None):
        batch_size = key.size(0)
        dim_per_head = self.dim_per_head
        head_count = self.head_count

        def shape(x):
            return x.view(batch_size, -1, head_count, dim_per_head).transpose(1, 2)

        def unshape(x):
            return x.transpose(1, 2).contiguous().view(batch_size, -1, head_count * dim_per_head)

        query_heads = shape(self.linear_query(query))
        key_heads = shape(self.linear_keys(key))
        value_heads = shape(self.linear_values(value))

        if layer_cache is not None:
            if attn_type == "self":
                if layer_cache.get("self_keys") is not None:
                    key_heads = torch.cat(
                        [layer_cache["self_keys"], key_heads], dim=2
                    )
                if layer_cache.get("self_values") is not None:
                    value_heads = torch.cat(
                        [layer_cache["self_values"], value_heads], dim=2
                    )
                layer_cache["self_keys"] = key_heads
                layer_cache["self_values"] = value_heads
            elif attn_type == "context":
                if layer_cache.get("memory_keys") is None:
                    layer_cache["memory_keys"] = key_heads
                    layer_cache["memory_values"] = value_heads
                else:
                    key_heads = layer_cache["memory_keys"]
                    value_heads = layer_cache["memory_values"]

        key_len = key_heads.size(2)
        query_len = query_heads.size(2)

        scale = math.sqrt(dim_per_head)
        scores = torch.matmul(query_heads, key_heads.transpose(2, 3)) / scale

        if self.max_relative_positions > 0 and attn_type == "self":
            range_vec = torch.arange(
                key_len, device=scores.device, dtype=torch.long
            )
            relative_pos = range_vec.unsqueeze(0) - range_vec.unsqueeze(1)
            rp = relative_pos.clamp(-self.max_relative_positions,
                                     self.max_relative_positions)
            rp = rp + self.max_relative_positions
            rp_emb = self.relative_positions_embeddings(rp)
            scores = scores + torch.einsum(
                "bhid,jkd->bhij", query_heads, rp_emb
            )

        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask, float("-inf"))

        attn = self.softmax(scores)
        drop_attn = self.dropout(attn)

        context = torch.matmul(drop_attn, value_heads)

        output = self.final_linear(unshape(context))

        return output, attn.detach()

    def update_dropout(self, dropout):
        self.dropout.p = dropout


class AverageAttention(nn.Module):
    def __init__(self, model_dim, dropout=0.1, aan_useffn=False):
        super(AverageAttention, self).__init__()
        self.model_dim = model_dim

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "AverageAttention is not used in MolNexTR's default config. "
            "If you see this error, the model was configured with "
            "self_attn_type='average', which is not supported."
        )

    def update_dropout(self, dropout):
        pass


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1, activation_fn=ActivationFunction.relu):
        super(PositionwiseFeedForward, self).__init__()
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

        if isinstance(activation_fn, str):
            act_name = activation_fn
        else:
            act_name = str(activation_fn)

        if act_name in ("gelu", "ActivationFunction.gelu"):
            self.activation = nn.GELU()
        else:
            self.activation = nn.ReLU()

    def forward(self, x):
        inter = self.w_1(self.layer_norm(x))
        output = self.w_2(self.dropout(self.activation(inter)))
        return output + x

    def update_dropout(self, dropout):
        self.dropout.p = dropout


class Elementwise(nn.Module):
    def __init__(self, merge_mode, modules):
        assert merge_mode in ("concat", "sum", "mlp")
        super(Elementwise, self).__init__()
        self.merge_mode = merge_mode
        for idx, module in enumerate(modules):
            self.add_module(str(idx), module)

    def forward(self, inputs):
        n_features = inputs.size(-1)
        outputs = []
        for i in range(n_features):
            outputs.append(self._modules[str(i)](inputs[:, :, i]))

        if self.merge_mode == "concat":
            return torch.cat(outputs, dim=-1)
        else:
            return torch.stack(outputs, dim=0).sum(dim=0)

    def __getitem__(self, idx):
        return self._modules[str(idx)]
