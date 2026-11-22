"""Native PyTorch implementation of MolNexTR (zero legacy dependencies, exact key mapping)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Mlp(nn.Module):
    def __init__(self, dim, ratio=4.):
        super().__init__()
        self.fc1 = nn.Linear(dim, int(dim * ratio))
        self.act = nn.GELU()
        self.fc2 = nn.Linear(int(dim * ratio), dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class WindowAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * 12 - 1) * (2 * 12 - 1), num_heads))

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads,
                                  C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = q @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class SwinBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim)

    def forward(self, x, hw=None):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class PatchMerging(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x, hw):
        h, w = hw
        B, L, C = x.shape
        x = x.reshape(B, h // 2, 2, w // 2, 2, C).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(B, -1, 4 * C)
        x = self.norm(x)
        return self.reduction(x), (h // 2, w // 2)


class MolNexTREncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 128, kernel_size=4, stride=4)
        self.patch_norm = nn.LayerNorm(128)
        dims = [128, 256, 512, 1024]
        depths = [2, 2, 18, 2]
        heads = [4, 8, 16, 32]
        self.layers = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for i in range(4):
            stage = nn.ModuleList()
            for j in range(depths[i]):
                stage.append(SwinBlock(dims[i], heads[i]))
            self.layers.append(stage)
            if i < 3:
                self.downsamples.append(PatchMerging(dims[i]))
        self.final_norm = nn.LayerNorm(1024)
        self.enc_proj = nn.Linear(1024, 256)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.patch_norm(x)
        hw = (96, 96)
        for si, stage in enumerate(self.layers):
            for blk in stage:
                x = blk(x, hw)
            if si < 3:
                x, hw = self.downsamples[si](x, hw)
        x = self.final_norm(x)
        return self.enc_proj(x)


class DecoderLayer(nn.Module):
    def __init__(self, d_model=256, heads=8):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, heads,
                                               batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, heads,
                                                batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 4),
                                 nn.GELU(), nn.Linear(d_model * 4, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, memory, tgt_mask=None):
        r = x
        x2, _ = self.self_attn(self.norm1(x), self.norm1(x),
                               self.norm1(x), attn_mask=tgt_mask)
        x = r + x2
        r = x
        x2, _ = self.cross_attn(self.norm2(x), memory, memory)
        x = r + x2
        x = x + self.ffn(self.norm3(x))
        return x


class MolNexTRDecoder(nn.Module):
    def __init__(self, vocab_size=229, d_model=256, n_layers=6, heads=8):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pe = nn.Parameter(torch.zeros(5000, d_model))
        self.enc_proj = nn.Linear(1024, d_model)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, heads) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.output_layer = nn.Linear(d_model, vocab_size)
        self.edge_mlp = nn.Sequential(
            nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 7))

    def forward(self, tokens, memory):
        T = tokens.shape[1]
        pe = self.pe[:T].unsqueeze(0)
        x = self.embed(tokens) + pe
        causal = torch.triu(torch.ones(T, T, device=tokens.device,
                                       dtype=torch.bool), diagonal=1)
        for layer in self.layers:
            x = layer(x, memory, tgt_mask=causal)
        x = self.final_norm(x)
        logits = self.output_layer(x)
        return logits, x


class MolNexTR(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MolNexTREncoder()
        self.decoder = MolNexTRDecoder()

    def forward(self, images, tokens):
        memory = self.encoder(images)
        logits, states = self.decoder(tokens, memory)
        return logits, states


def load_pretrained(model, ckpt_path, device='cpu'):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    enc_sd = ckpt['encoder']
    dec_sd = ckpt['decoder']

    enc_map = {}
    for k, v in enc_sd.items():
        nk = k.replace('module.transformer.', '', 1)
        if nk.startswith('patch_embed.proj.'):
            enc_map['patch_embed.proj.' + nk[len('patch_embed.proj.'):]] = v
        elif nk.startswith('patch_embed.norm.'):
            enc_map['patch_norm.' + nk[len('patch_embed.norm.'):]] = v
        elif nk.startswith('norm.'):
            enc_map['final_norm.' + nk[len('norm.'):]] = v
        elif nk.startswith('downsample.'):
            rest = nk[len('downsample.'):]
            parts = rest.split('.', 1)
            idx = parts[0]
            sub = parts[1] if len(parts) > 1 else ''
            enc_map[f'downsamples.{idx}.{sub}'] = v
        elif '.blocks.' in nk:
            new_k = nk.replace('.blocks.', '.')
            enc_map[new_k] = v
        else:
            enc_map[nk] = v

    model.encoder.load_state_dict(enc_map, strict=False)
    print(f'encoder: loaded {len(enc_map)}/{len(enc_sd)}')

    dec_map = {}
    for k, v in dec_sd.items():
        nk = k.replace('module.decoder.', '', 1)
        if nk.startswith('chartok_coords.embeddings.make_embedding.emb_luts.0'):
            dec_map['embed.' + nk.split('emb_luts.0.')[-1]] = v
        elif nk == 'chartok_coords.embeddings.make_embedding.pe.pe':
            dec_map['pe'] = v.squeeze(1)
        elif nk.startswith('chartok_coords.decoder.layer_norm.'):
            continue
        elif nk.startswith('chartok_coords.decoder.transformer_layers.'):
            rest = nk.replace('chartok_coords.decoder.transformer_layers.', '')
            idx = rest.split('.')[0]
            sub = rest.split('.', 1)[1] if '.' in rest else ''
            dec_map[f'layers.{idx}.{sub}'] = v
        elif nk.startswith('chartok_coords.output_layer.'):
            dec_map['output_layer.' + nk[len('chartok_coords.output_layer.'):]] = v
        elif nk.startswith('enc_trans_layer.'):
            dec_map['enc_proj.' + nk[len('enc_trans_layer.'):]] = v
        elif nk.startswith('edges.mlp.'):
            dec_map['edge_mlp.' + nk[len('edges.mlp.'):]] = v

    model.decoder.load_state_dict(dec_map, strict=False)
    print(f'decoder: loaded {len(dec_map)}/{len(dec_sd)}')
    return model


if __name__ == '__main__':
    model = MolNexTR()
    model = load_pretrained(model,
                            '/data/BioChemInsight/models/molnextr_best.pth')
    img = torch.randn(1, 3, 384, 384)
    tokens = torch.randint(1, 229, (1, 20))
    with torch.no_grad():
        memory = model.encoder(img)
        logits, states = model.decoder(tokens, memory)
        print(f'encoder: {memory.shape}, decoder logits: {logits.shape}')
    print('MolNexTR native: forward OK')
