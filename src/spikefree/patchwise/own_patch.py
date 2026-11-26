"""Same-backbone patch-wise ablation: SpikeFreeNet (SNN) or its ANN twin trained and evaluated patch by patch.

Each pixel is classified from its exact pool x pool (11 x 11) patch through SpikeFreeNet.patch_logits (GAP over the
whole patch map, 1x1 head), so the weights are the whole-image model's; the difference to spikefree is that the
convolutions run once per pixel instead of once per scene. No distillation (labeled patches only). Training uses
the patch machinery (>= iters optimizer steps, Adam 1e-3 / wd 1e-4 with per-step cosine annealing, batch 32);
energy comes from profile_patch (weights read once per 2048 patches, scaled to the whole map).
"""
import torch
import torch.nn as nn

from .patch import run_patch_model
from ..model import SpikeFreeNet

PATCH_OWN = {"spikefree_patch": True, "ann_patch": False}  # name -> student is an SNN


class PatchSpikeFree(nn.Module):
    """[B, C, P, P] patches -> logits [B, ncls]."""

    def __init__(self, net, T):
        super().__init__()
        self.net, self.T = net, T

    def forward(self, x):
        return self.net.patch_logits(x, self.T)


def run_own_patch(c, ctx):
    snn = PATCH_OWN[c["effective_method"]]
    torch.manual_seed(c["seed"])
    net = SpikeFreeNet(ctx["x"].shape[-1], ctx["ncls"], c["D"], c["depth"], c["pool"], snn=snn,
                       shortcut=c["shortcut"]).to(ctx["device"])
    meta = dict(name=c["effective_method"], snn=snn, T=c["T"] if snn else 1, patch=c["pool"], epochs=1,
                bs=c["bs"], opt="adam", lr=c["lr"], wd=1e-4, sched="cos", eta_min=0.0, multistep=False,
                momentum=0.0, nesterov=False, max_batch=0)
    res = run_patch_model(c, ctx, PatchSpikeFree(net, meta["T"]), meta, min_iters=c["iters"])
    if snn:  # LIF rates of the last forward = the profiled patches (our LIF has no v_threshold)
        res["firing_rates_fp32"] = [float(r) for r in net.firing_rates()]
    return res
