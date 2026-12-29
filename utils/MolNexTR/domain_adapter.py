import torch
from torch import nn

TARGETS = (
    'self_attn.linear_keys', 'self_attn.linear_values', 'self_attn.linear_query', 'self_attn.final_linear',
    'context_attn.linear_keys', 'context_attn.linear_values', 'context_attn.linear_query', 'context_attn.final_linear',
    'feed_forward.w_1', 'feed_forward.w_2',
)


class DomainAdapter(nn.Module):
    def __init__(self, width, rank=8, routes=1):
        super().__init__()
        if routes < 1:
            raise ValueError('Domain adapter needs at least one route')
        self.rank, self.routes = rank, routes
        self.router = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width // 4), nn.GELU(), nn.Linear(width // 4, routes)
        )
        self.down = nn.ModuleDict()
        self.up = nn.ModuleDict()
        self.scale = rank ** -.5
        self.route = None

    def attach(self, layers):
        if self.down:
            raise ValueError('Domain adapter is already attached')
        for index, layer in enumerate(layers):
            for target in TARGETS:
                unit = layer.get_submodule(target)
                keys = [f'{index}_{target}_{route}'.replace('.', '_') for route in range(self.routes)]
                for key in keys:
                    self.down[key] = nn.Linear(unit.in_features, self.rank, bias=False)
                    self.up[key] = nn.Linear(self.rank, unit.out_features, bias=False)
                    nn.init.zeros_(self.up[key].weight)
                unit.register_forward_hook(self.adjust(keys))
        self.to(next(layers[0].parameters()).device)

    def adjust(self, keys):
        def hook(module, args, output):
            if self.route is None or not torch.any(self.route):
                return output
            weight = self.route[:output.size(0), 1:].to(output.dtype)
            delta = sum(self.up[key](self.down[key](args[0])) * weight[:, route:route + 1, None]
                        for route, key in enumerate(keys))
            return output + delta * self.scale
        return hook

    def forward(self, memory):
        return self.weights(self.logits(memory))

    def logits(self, memory):
        values = self.router(memory.mean(1))
        return torch.cat((values.new_zeros(values.size(0), 1), values), 1)

    @staticmethod
    def weights(logits):
        return logits.softmax(-1)

    def select(self, rows):
        if self.route is not None:
            self.route = self.route.index_select(0, rows)
