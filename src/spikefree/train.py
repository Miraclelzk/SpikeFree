"""Crop sampling, sparse cross-entropy, unlabeled-pixel distillation and the training loop."""
import time

import numpy as np
import torch
import torch.nn.functional as F


class CropSampler:
    """Random crops centred on (jittered) training pixels of a reflect-padded scene.
    Pixels outside `allowed` get input 0, keep=False, label 0 (inductive protocol)."""

    def __init__(self, x, gt_train, allowed, crop=64, jitter=16, device="cuda"):
        self.crop, self.jitter, self.dev = crop, jitter, device
        self.H, self.W = gt_train.shape
        r = crop // 2
        self.r = r
        xm = np.where(allowed[..., None], x, 0).astype(np.float32)  # forbidden pixels never enter the cube
        pad = ((r, r), (r, r))
        self.cube = torch.from_numpy(np.ascontiguousarray(
            np.pad(xm, pad + ((0, 0),), mode="reflect").transpose(2, 0, 1))).to(device)
        self.allowed_pad = torch.from_numpy(np.pad(allowed, pad, mode="reflect")).to(device)
        lab = np.pad(np.where(allowed, gt_train, 0), pad)  # zero-padded: reflected labels are not repeated
        self.lab = torch.from_numpy(lab).long().to(device)
        self.train_xy = np.argwhere(gt_train > 0)
        self.allowed = allowed
        self.ar = torch.arange(crop, device=device)

    def _centers(self, bs, rng):
        c = self.train_xy[rng.randint(len(self.train_xy), size=bs)]
        j = rng.randint(-self.jitter, self.jitter + 1, size=c.shape)
        n = np.clip(c + j, 0, [self.H - 1, self.W - 1])
        bad = ~self.allowed[n[:, 0], n[:, 1]]
        n[bad] = c[bad]  # the unjittered training centre is always allowed
        return n

    def sample(self, bs, rng):
        c = torch.from_numpy(self._centers(bs, rng)).to(self.dev)
        rows = (c[:, 0:1] + self.ar)[:, :, None]
        cols = (c[:, 1:2] + self.ar)[:, None, :]
        xc = self.cube[:, rows, cols].permute(1, 0, 2, 3).contiguous()
        lab = self.lab[rows, cols]
        keep = self.allowed_pad[rows, cols]
        return xc, lab, keep


def sparse_ce(logits, lab):
    """Cross-entropy on pixels with lab > 0 (classes are 1-based in lab)."""
    m = lab > 0
    return F.cross_entropy(logits.permute(0, 2, 3, 1)[m], lab[m] - 1)


def kd_loss(student, teacher, keep, tau):
    """tau^2 * KL(teacher || student) per pixel (summed over classes), averaged over `keep` pixels."""
    tp = (teacher / tau).softmax(1)
    ls = F.log_softmax(student / tau, 1)
    kl = F.kl_div(ls, tp, reduction="none").sum(1)
    return tau ** 2 * kl[keep].mean()


def kd_mask(keep, lab, mode):
    """Pixels the distillation term averages over: "keep" = every allowed pixel of the crop,
    "labeled" = allowed pixels that carry a training label (lab > 0), "unlabeled_matched" = as many allowed
    unlabeled pixels as "labeled" holds, drawn at random over the whole batch (torch RNG; all of them if fewer)."""
    if mode == "keep":
        return keep
    if mode == "labeled":
        return keep & (lab > 0)
    if mode == "unlabeled_matched":
        n = int((keep & (lab > 0)).sum())
        cand = (keep & (lab == 0)).flatten().nonzero().squeeze(1)
        pick = cand[torch.randperm(len(cand), device=cand.device)[:n]]
        out = torch.zeros(keep.numel(), dtype=torch.bool, device=keep.device)
        out[pick] = True
        return out.view(keep.shape)
    raise ValueError("kd_mask must be one of %s, got %r" % (KD_MASKS, mode))


KD_MASKS = ("keep", "labeled", "unlabeled_matched")


_kd_mask = kd_mask  # train_model's argument of the same name shadows the function


def train_model(net, sampler, T, iters=1500, teacher=None, kd=1.0, tau=2.0, seed=0, lr=1e-3, bs=32,
                kd_mask="keep"):
    """kd_mask: "keep" distills on every allowed crop pixel, "labeled" only on pixels with lab > 0,
    "unlabeled_matched" on as many random unlabeled pixels (see kd_mask)."""
    if kd_mask not in KD_MASKS:
        raise ValueError("kd_mask must be one of %s, got %r" % (KD_MASKS, kd_mask))
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    if teacher is not None:
        teacher.eval()
    net.train()
    t0 = time.time()
    first = last = float("nan")
    for it in range(iters):
        x, lab, keep = sampler.sample(bs, rng)
        out = net(x, T)
        loss = sparse_ce(out, lab)
        if teacher is not None:
            with torch.no_grad():
                tl = teacher(x, 1)
            loss = loss + kd * kd_loss(out, tl, _kd_mask(keep, lab, kd_mask), tau)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        last = loss.item() if (it % 10 == 0 or it == iters - 1) else last
        if it == 0:
            first = last
    if device_is_cuda(x):
        torch.cuda.synchronize()
    return dict(train_s=time.time() - t0, final_loss=float(last), loss_first=float(first))


def device_is_cuda(x):
    return x.is_cuda
