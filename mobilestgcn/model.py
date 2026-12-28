"""Stage-wise partial graph networks for two-person skeletons."""

import copy
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

PARENTS = (
    1,
    20,
    20,
    2,
    20,
    4,
    5,
    6,
    20,
    8,
    9,
    10,
    0,
    12,
    13,
    14,
    0,
    16,
    17,
    18,
    20,
    7,
    7,
    11,
    11,
)
BUDGETS = {
    "B0": (16, 16, 44, 56),
    "B1": (16, 16, 56, 72),
    "B2": (16, 24, 64, 96),
    "B3": (16, 16, 56, 72),
    "B4": (24, 24, 96, 128),
}


def adjacency():
    inward = torch.zeros(25, 25)
    for child, parent in enumerate(PARENTS):
        if child != parent:
            inward[child, parent] = 1
    a = torch.stack((torch.eye(25), inward, inward.t()))
    return a / a.sum(-1, keepdim=True).clamp_min(1)


class PartialGraph(nn.Module):
    """Static edge weights, with four topology groups in the last stage."""

    def __init__(self, channels, budget, stage, block):
        super().__init__()
        generator = torch.Generator().manual_seed(17 + 1009 * stage + 97 * block)
        self.register_buffer(
            "fixed_indices", torch.randperm(channels, generator=generator)[:budget]
        )
        self.weight = nn.Parameter(torch.empty(3, budget, budget))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.groups = 4 if stage == 3 else 1
        a = adjacency()
        if self.groups > 1:
            a = a.unsqueeze(0).repeat(self.groups, 1, 1, 1)
        self.register_buffer("adjacency", a)
        positions = a.flatten().nonzero().flatten()
        self.register_buffer("edge_positions", positions)
        self.edge_scores = nn.Parameter(torch.zeros(len(positions)))

    def effective_adjacency(self):
        if self.edge_scores is None:
            return self.adjacency
        flat = self.adjacency.flatten().clone()
        p = self.edge_positions
        scaled = flat.index_select(0, p) * (2 * self.edge_scores.sigmoid())
        return flat.index_copy(0, p, scaled).view_as(self.adjacency)

    def forward(self, x):
        idx = self.fixed_indices
        active = x.index_select(1, idx)
        adj = self.effective_adjacency()
        if self.groups == 1:
            aggregated = torch.einsum("nbtw,kvw->knbtv", active, adj)
        else:
            parts = torch.split(active, active.shape[1] // self.groups, dim=1)
            aggregated = torch.cat(
                [
                    torch.einsum("nbtw,kvw->knbtv", part, adj[i])
                    for i, part in enumerate(parts)
                ],
                dim=2,
            )
        updated = torch.einsum("knbtv,kob->notv", aggregated, self.weight)
        result = x.clone()
        result.index_copy_(1, idx, updated)
        return result


class ExpandedTemporal(nn.Module):
    def __init__(self, c, stride, ratio):
        super().__init__()
        self.expanded = math.ceil(c * ratio)
        self.layers = nn.Sequential(
            nn.Conv2d(c, self.expanded, 1, bias=False),
            nn.BatchNorm2d(self.expanded),
            nn.ReLU(),
            nn.Conv2d(
                self.expanded,
                self.expanded,
                (9, 1),
                stride=(stride, 1),
                padding=(4, 0),
                groups=self.expanded,
                bias=False,
            ),
            nn.BatchNorm2d(self.expanded),
        )

    def forward(self, x):
        return self.layers(x)


class MicroStem(nn.Module):
    def __init__(self, width, k):
        super().__init__()
        self.k = k
        self.modality = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(3, k, 1, bias=False), nn.BatchNorm2d(k), nn.ReLU()
                )
                for _ in range(3)
            ]
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(3 * k, width, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU()
        )

    def forward(self, x):
        return self.fusion(
            torch.cat(
                [m(x[:, 3 * i : 3 * i + 3]) for i, m in enumerate(self.modality)], dim=1
            )
        )


class PersonInteraction(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(c))

    def forward(self, z, mask):
        mean = (z * mask.to(z.dtype).unsqueeze(-1)).sum(1) / mask.sum(
            1, keepdim=True
        ).clamp_min(1).to(z.dtype)
        difference = (z[:, 0] - z[:, 1]).abs()
        update = self.alpha * difference
        return mean + update * mask.all(1, keepdim=True).to(z.dtype)


class Block(nn.Module):
    def __init__(self, channels, budget, stage, block, stride):
        super().__init__()
        self.stride = stride
        self.graph = PartialGraph(channels, budget, stage, block)
        self.graph_bn = nn.BatchNorm2d(channels)
        self.temporal_dw = nn.Conv2d(
            channels,
            channels,
            (9, 1),
            stride=(stride, 1),
            padding=(4, 0),
            groups=channels,
            bias=False,
        )
        self.temporal_bn = nn.BatchNorm2d(channels)
        self.pointwise = nn.Conv2d(channels, channels, 1, bias=False)
        self.out_bn = nn.BatchNorm2d(channels)

    def forward(self, x: Tensor) -> Tensor:
        residual = (
            x
            if self.stride == 1
            else F.avg_pool2d(
                x, kernel_size=(self.stride, 1), stride=(self.stride, 1), ceil_mode=True
            )
        )
        x = F.relu(self.graph_bn(self.graph(x)), inplace=True)
        x = F.relu(self.temporal_bn(self.temporal_dw(x)), inplace=True)
        x = self.out_bn(self.pointwise(x))
        return F.relu(x + residual, inplace=True)


class Stage(nn.Module):
    def __init__(self, index, inputs, width, budget, depth):
        super().__init__()
        self.entry_projection = nn.Conv2d(inputs, width, 1, bias=False)
        self.entry_bn = nn.BatchNorm2d(width)
        self.blocks = nn.ModuleList(
            [
                Block(width, budget, index, j, 2 if index and j == 0 else 1)
                for j in range(depth)
            ]
        )

    def forward(self, x):
        x = self.entry_bn(self.entry_projection(x))
        for block in self.blocks:
            x = block(x)
        return x


class MobileSTGCN(nn.Module):
    def __init__(self, model="B0", classes=60):
        super().__init__()
        # Preserve the paper initialization order. The original training code
        # constructed a base network before substituting the modality stem,
        # graph layers and, for B3, the expanded temporal convolutions.
        self.stem = nn.Conv2d(9, 32, 1, bias=False)
        self.stages = nn.ModuleList(
            [
                Stage(i, inputs, width, budget, depth)
                for i, (inputs, width, budget, depth) in enumerate(
                    zip(
                        (32, 32, 64, 96),
                        (32, 64, 96, 128),
                        BUDGETS[model],
                        (2, 3, 3, 2),
                    )
                )
            ]
        )
        self.classifier = nn.Linear(128, classes)
        for stage in self.stages:
            for block in stage.blocks:
                # Replacement graph layers retained the original weights.
                nn.init.kaiming_uniform_(
                    torch.empty_like(block.graph.weight), a=math.sqrt(5)
                )
        self.stem = MicroStem(32, 12 if model == "B1" else 8)
        self.interaction = PersonInteraction(128)
        for i, stage in enumerate(self.stages):
            for block in stage.blocks:
                if model == "B3" and i >= 2:
                    c = block.pointwise.out_channels
                    block.temporal_dw = ExpandedTemporal(c, block.stride, 1.125)
                    block.temporal_bn = nn.Identity()
                    block.pointwise = nn.Conv2d(
                        block.temporal_dw.expanded, c, 1, bias=False
                    )
                if i == 3:
                    nn.init.kaiming_uniform_(
                        torch.empty_like(block.graph.weight), a=math.sqrt(5)
                    )

    def forward(self, x):
        n, _, t, _, people = x.shape
        mask = x[:, :3].abs().sum(dim=(1, 2, 3)) > 0
        x = x * mask[:, None, None, None, :].to(x.dtype)
        x = x.permute(0, 4, 1, 2, 3).contiguous().view(n * people, 9, t, 25)
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        z = x.mean((2, 3)).view(n, people, -1)
        return self.classifier(self.interaction(z, mask))

    @torch.no_grad()
    def export(self):
        deployed = copy.deepcopy(self).eval()
        for layer in deployed.modules():
            if isinstance(layer, PartialGraph):
                layer.adjacency.copy_(layer.effective_adjacency())
                layer.register_parameter("edge_scores", None)
        return deployed
