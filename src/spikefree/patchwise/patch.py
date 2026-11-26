"""Patch-wise training, full-map inference and scene-level energy for any patch-wise model.

- Patches: P x P windows centred on a pixel of the zero-padded scene.
- Training (train_patch): patch centres are the training pixels; every pixel outside `allowed` is zeroed in the
  training input (inductive protocol: the test region never enters a training patch). Each model uses its own
  schedule from meta (epochs, batch, optimizer, lr, weight decay, optional per-step cosine schedule), a fresh
  shuffle per epoch, the model after the last epoch (no validation split). Epochs = max(meta epochs,
  ceil(min_iters / steps per epoch)), so a model takes at least min_iters optimizer steps (default MIN_ITERS =
  1500, the iterations of the whole-image methods).
- Inference (predict_patch): one patch forward per pixel of the map, in batches of `batch` (2048), each split
  into sub-batches of meta["max_batch"] when set (memory only; the result is the same); a CUDA OOM halves the
  sub-batch and retries (see _forward).
- Energy (profile_patch): the Profiler (root = PatchNet, weights read once per 2048 patches per timestep) counts
  the operations of n real patches (256 test patches in run_patch_model); counts are scaled by H*W / n, because
  the map needs one patch forward per pixel. Spiking models run with allow_foreign_neurons (a spikingjelly LIFNode
  is charged like our LIF) and, for spikingjelly multi-step models, multistep=T. The explicit reports inside a
  model (hooks) are active only during this call.
"""
import gc
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import hooks
from ..energy import E_BIT, Profiler, counts_by_kind, energy
from ..infer import metrics

WEIGHT_READS_PER = 2048
MIN_ITERS = 1500  # at least as many optimizer steps as the whole-image methods
N_PROFILE = 256


def _device(model):
    return next(model.parameters()).device


class PatchSource:
    """P x P patches of a zero-padded [H, W, C] scene, gathered on `device` -> [N, C, P, P]."""

    def __init__(self, x, P, device):
        r = P // 2
        self.P, self.r, self.dev = P, r, device
        self.H, self.W = x.shape[:2]
        cube = np.pad(np.asarray(x, dtype=np.float32), ((r, r), (r, r), (0, 0)))
        self.cube = torch.from_numpy(np.ascontiguousarray(cube.transpose(2, 0, 1))).to(device)
        self.ar = torch.arange(P, device=device)

    def get(self, xy):
        c = torch.as_tensor(np.asarray(xy), device=self.dev).long()
        rows = (c[:, 0:1] + self.ar)[:, :, None]
        cols = (c[:, 1:2] + self.ar)[:, None, :]
        return self.cube[:, rows, cols].permute(1, 0, 2, 3).contiguous()


def _optimizer(model, meta):
    if meta["opt"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=meta["lr"], momentum=meta["momentum"],
                               weight_decay=meta["wd"], nesterov=meta["nesterov"])
    if meta["opt"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=meta["lr"], weight_decay=meta["wd"])
    if meta["opt"] == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=meta["lr"], weight_decay=meta["wd"])
    raise ValueError("unknown optimizer %r" % (meta["opt"],))


def effective_epochs(meta, n, min_iters=MIN_ITERS):
    """(epochs, steps per epoch): meta["epochs"], raised so that epochs * steps >= min_iters."""
    bs = meta["bs"]
    spe = max(1, n // bs + (1 if n % bs >= 2 or n < 2 else 0))  # a 1-sample last batch is skipped
    return max(meta["epochs"], int(math.ceil(min_iters / float(spe)))), spe


def augment(xb, rng):
    """Optional flip / rotation augmentation per patch [N, C, P, P] (meta["aug"]): with probability 0.5 one of
    fliplr, flipud, rot90 k = 1, 2, 3 (equally likely); fliplr / flipud flip the width / height axis."""
    out = xb.clone()
    for i in range(len(xb)):
        if rng.random_sample() > 0.5:
            p = rng.random_sample()
            if p <= 0.2:
                out[i] = torch.flip(xb[i], dims=(2,))
            elif p <= 0.4:
                out[i] = torch.flip(xb[i], dims=(1,))
            else:
                k = 1 if p <= 0.6 else (2 if p <= 0.8 else 3)
                out[i] = torch.rot90(xb[i], k=k, dims=(1, 2))
    return out


def train_patch(model, meta, x, gt, train_xy, allowed, seed, min_iters=MIN_ITERS):
    """Train on patches centred on train_xy (labels gt, 1-based). Raises if a centre is outside `allowed`."""
    train_xy = np.asarray(train_xy)
    if not allowed[train_xy[:, 0], train_xy[:, 1]].all():
        raise ValueError("training patch centre outside the allowed region")
    y_np = gt[train_xy[:, 0], train_xy[:, 1]].astype(np.int64) - 1
    if (y_np < 0).any():
        raise ValueError("unlabeled training pixel")
    dev = _device(model)
    src = PatchSource(np.where(allowed[..., None], x, 0), meta["patch"], dev)
    y = torch.from_numpy(y_np).to(dev)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    rng_aug = np.random.RandomState(seed + 7919) if meta.get("aug") else None  # separate stream: same shuffles
    opt = _optimizer(model, meta)
    n, bs = len(train_xy), meta["bs"]
    epochs, spe = effective_epochs(meta, n, min_iters)
    sched = None
    if meta.get("sched", "none") == "cos":  # per-step cosine annealing over all steps
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * spe, eta_min=meta.get("eta_min", 0.0))
    elif meta.get("sched", "none") != "none":
        raise ValueError("unknown schedule %r" % (meta["sched"],))
    model.train()
    t0 = time.time()
    first = last = float("nan")
    iters = 0
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2 <= n:  # a single-sample batch breaks BatchNorm in training mode
                continue
            xb = src.get(train_xy[idx])
            if rng_aug is not None:
                xb = augment(xb, rng_aug)
            out = model(xb)
            loss = F.cross_entropy(out, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            last = loss.item()
            if iters == 0:
                first = last
            iters += 1
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return dict(train_s=time.time() - t0, final_loss=float(last), loss_first=float(first), iters=iters,
                epochs=epochs, paper_epochs=meta["epochs"], min_iters=min_iters, n_train=n)


def _reset_state(model):
    """Clear all neuron state (spikingjelly MemoryModules and modules with their own reset()). A model that resets
    only after a successful forward keeps stale membrane state after a forward aborted by OOM."""
    try:
        from spikingjelly.activation_based import functional
    except ImportError:
        return
    functional.reset_net(model)
    for m in model.modules():  # modules with their own reset() that reset_net does not know
        if hasattr(m, "reset") and callable(m.reset) and not hasattr(m, "step_mode"):
            try:
                m.reset()
            except TypeError:
                pass


def _run_chunk(model, q):
    return model(q.repeat(2, 1, 1, 1))[:1] if len(q) == 1 else model(q)


@torch.no_grad()
def _forward(model, meta, p, state=None):
    """Logits of a patch batch, in sub-batches of meta["max_batch"] (the starting size). On a CUDA OOM the cache is
    freed, the sub-batch halved and the chunk retried (down to 1 patch); the reduced size is kept in `state` for the
    following calls. A 1-sample chunk is run as a pair (some models squeeze the batch dimension). Inference
    only: the result does not depend on the sub-batch size."""
    if state is None:
        state = {}
    mb = state.get("mb") or meta.get("max_batch") or len(p)
    outs = []
    i = 0
    oom = False
    while i < len(p):
        q = p[i:i + mb]
        try:
            outs.append(_run_chunk(model, q))
        except torch.cuda.OutOfMemoryError:
            if len(q) <= 1:
                raise
            mb = max(1, len(q) // 2)
            state["mb"] = mb
            oom = True
        if oom:  # outside the except block so the traceback (and its tensors) is released before retrying
            oom = False
            _reset_state(model)
            gc.collect()
            torch.cuda.empty_cache()
            continue
        i += len(q)
    return torch.cat(outs)


@torch.no_grad()
def predict_patch(model, meta, x, batch=2048):
    """Class map [H, W] (int64, classes 1..ncls): one patch forward per pixel."""
    model.eval()
    dev = _device(model)
    src = PatchSource(x, meta["patch"], dev)
    H, W = x.shape[:2]
    xy = np.stack(np.meshgrid(np.arange(H), np.arange(W), indexing="ij"), -1).reshape(-1, 2)
    pred = torch.empty(H * W, dtype=torch.long, device=dev)
    state = {}
    for i in range(0, len(xy), batch):
        pred[i:i + batch] = _forward(model, meta, src.get(xy[i:i + batch]), state).argmax(1) + 1
    return pred.reshape(H, W).cpu().numpy()


@torch.no_grad()
def profile_patch(model, meta, x, xy=None, n=N_PROFILE, seed=0, return_info=False):
    """Scene-level counts: counts of the patches centred on xy (default: n random pixels) x H*W / len(xy)."""
    H, W = x.shape[:2]
    if xy is None:
        rng = np.random.RandomState(seed)
        flat = rng.choice(H * W, size=min(n, H * W), replace=False)
        xy = np.stack([flat // W, flat % W], 1)
    xy = np.asarray(xy)
    if len(xy) < 2:
        raise ValueError("profile at least 2 patches")
    model.eval()
    p = PatchSource(x, meta["patch"], _device(model)).get(xy)
    snn = meta["snn"]
    node_rates, handles = [], []
    if snn:
        for m in model.modules():
            if hasattr(m, "v_threshold"):
                handles.append(m.register_forward_hook(
                    lambda mod, i, o: node_rates.append(float(o.detach().float().mean()))))
    try:
        with Profiler(model, snn, weight_reads_per=WEIGHT_READS_PER, allow_foreign_neurons=snn,
                      multistep=meta["T"] if meta.get("multistep") else 0) as prof, hooks.active(prof):
            model(p)
            inline_rates = hooks.rates()
    finally:
        for h in handles:
            h.remove()
    scale = H * W / float(len(xy))
    counts = {k: v * scale for k, v in prof.counts.items()}
    if not return_info:
        return counts
    return counts, dict(log=prof.log, firing_rates=node_rates + inline_rates, n_patches=int(len(xy)),
                        scale=scale, weight_reads_per=WEIGHT_READS_PER)


def run_patch_model(c, ctx, model, meta, min_iters=MIN_ITERS):
    """train_patch -> predict_patch (full map) -> metrics -> profile (256 test patches) of an already built model.
    c: resolved run config (uses c["seed"]); ctx: run.prepare() context. quantize() supports only SpikeFreeNet, so
    quant is None and the int8 energy rows use the fp32 profile counts with the int8 constants (flagged
    int8_from_fp32_profile)."""
    x, gt, te = ctx["x"], ctx["gt"], ctx["test_xy"]
    r = train_patch(model, meta, x, gt, ctx["train_xy"], ctx["allowed"], c["seed"], min_iters=min_iters)
    model.eval()
    src = PatchSource(x, meta["patch"], _device(model))
    _forward(model, meta, src.get(te[:min(len(te), 2048)]))  # warm-up before timing
    if _device(model).type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    pred = predict_patch(model, meta, x)
    if _device(model).type == "cuda":
        torch.cuda.synchronize()
    map_s = time.time() - t0
    fp32 = metrics(pred, gt, te)
    rng = np.random.RandomState(c["seed"] + 7919)
    idx = rng.choice(len(te), size=min(N_PROFILE, len(te)), replace=False)
    counts, info = profile_patch(model, meta, x, xy=te[idx], return_info=True)
    kinds = counts_by_kind(info["log"], info["scale"])
    mems = tuple(E_BIT)
    en = {"fp32": {m: energy(counts, "fp32", m) for m in mems}, "int8": {m: energy(counts, "int8", m) for m in mems}}
    return dict(pred_fp32=pred, fp32=fp32, quant=None, quant_drop_OA=None, int8_from_fp32_profile=True, energy=en,
                counts=dict(fp32=counts, int8=counts), map_s=map_s, firing_rates_fp32=info["firing_rates"],
                counts_by_kind=dict(fp32=kinds, int8=kinds),
                firing_rates_quant=None, params=int(sum(p.numel() for p in model.parameters())),
                train_s=r["train_s"], train=r, snn=meta["snn"], meta=meta,
                profile=dict(n_patches=info["n_patches"], scale=info["scale"],
                             weight_reads_per=info["weight_reads_per"]))
