"""FP32 AveragedModel shadows with explicit, selective buffer policy."""

import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

DECAYS = {"ema_medium": 0.999}


class MultiDecayEMA:
    def __init__(self, online, warmup_steps, decays=None):
        self.decays = dict(DECAYS if decays is None else decays)
        self.warmup_steps = int(warmup_steps)
        self.updates = 0
        self.shadows = {
            name: AveragedModel(
                online, multi_avg_fn=get_ema_multi_avg_fn(d), use_buffers=False
            )
            .requires_grad_(False)
            .eval()
            for name, d in self.decays.items()
        }
        self.bn_names = set()
        for prefix, module in online.named_modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                for suffix in ("running_mean", "running_var"):
                    if getattr(module, suffix, None) is not None:
                        self.bn_names.add((prefix + "." if prefix else "") + suffix)
        self._online_parameters = list(online.parameters())
        self._online_buffers = dict(online.named_buffers())
        self._parameters = {
            name: list(s.module.parameters()) for name, s in self.shadows.items()
        }
        self._buffers = {
            name: dict(s.module.named_buffers()) for name, s in self.shadows.items()
        }
        assert all(
            p.dtype == torch.float32 and not p.requires_grad
            for s in self.shadows.values()
            for p in s.parameters()
        )

    @torch.no_grad()
    def after_optimizer_step(self, online, global_step, successful=True):
        if not successful or global_step <= self.warmup_steps:
            return False
        initialize = self.updates == 0
        for name, shadow in self.shadows.items():
            parameters = self._parameters[name]
            if initialize:
                for target, source in zip(parameters, self._online_parameters):
                    target.copy_(source.detach())
            else:
                shadow.multi_avg_fn(
                    parameters,
                    [p.detach() for p in self._online_parameters],
                    shadow.n_averaged,
                )
            target_bn = []
            source_bn = []
            for key, target in self._buffers[name].items():
                source = self._online_buffers[key].detach()
                if not initialize and key in self.bn_names:
                    assert target.is_floating_point()
                    target_bn.append(target)
                    source_bn.append(source)
                else:
                    target.copy_(
                        source
                    )  # Includes integer counts, deterministic indices and adjacency.
            if target_bn:
                shadow.multi_avg_fn(target_bn, source_bn, shadow.n_averaged)
            shadow.n_averaged.add_(1)
        self.updates += 1
        return True

    @torch.no_grad()
    def evaluation_module(self, name, online):
        if self.updates == 0:
            # Epoch 5: show an explicitly marked online copy, not random initial weights.
            self.shadows[name].module.load_state_dict(online.state_dict(), strict=True)
        return self.shadows[name].module.eval()

    def state_dict(self):
        return {
            "decays": self.decays,
            "warmup_steps": self.warmup_steps,
            "updates": self.updates,
            "bn_names": sorted(self.bn_names),
            "shadows": {k: v.state_dict() for k, v in self.shadows.items()},
        }

    def load_state_dict(self, state):
        assert (
            state["decays"] == self.decays
            and state["warmup_steps"] == self.warmup_steps
        )
        assert state["bn_names"] == sorted(self.bn_names)
        for name, shadow in self.shadows.items():
            shadow.load_state_dict(state["shadows"][name], strict=True)
            assert int(shadow.n_averaged) == state["updates"]
        self.updates = state["updates"]

    def storage_bytes(self):
        return sum(
            t.numel() * t.element_size()
            for s in self.shadows.values()
            for t in s.state_dict().values()
        )
