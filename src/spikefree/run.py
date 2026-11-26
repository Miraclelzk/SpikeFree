"""Single-experiment entry point: config -> train -> quantize -> evaluate -> one JSON per run.

    python -m spikefree.run --config configs/main.yaml --set dataset=WHLK seed=0 [--force]

The result goes to <out_root>/<exp>/<tag>.json, written atomically (<tag>.json.tmp, then os.replace) only after
the whole run has finished, so an existing JSON is always a complete result; an existing result is returned
without training unless force is set.

Methods are dispatched through METHODS: the whole-image methods on the SpikeFreeNet backbone (OWN: SpikeFree and its
ANN references) and the same-backbone patch-wise ablation (PATCH_OWN, run by patchwise.own_patch; its quant is null
and its int8 energy comes from the fp32 profile, flagged int8_from_fp32_profile). Further methods can be added with
register_method; an unknown method raises.
"""
import argparse
import datetime
import json
import os
import subprocess
import time

import numpy as np
import torch

from .patchwise import hooks
from .data import allowed_mask, cache_name, load_scene, official_split, random_split
from .energy import E_BIT, Profiler, counts_by_kind, energy
from . import mapcodec
from .infer import POST_K, metrics, post_filter_preds, predict_scene, scene_logits, scene_pass
from .model import SpikeFreeNet
from .quant import quantize
from .train import CropSampler, train_model

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULTS = dict(
    exp="main", dataset="PU", method="spikefree", T=2, split="random", n_per_class=30, seed=0,
    kd=1.0, tau=2.0, inductive="auto", ablation="none",
    iters=1500, bs=32, lr=1e-3, crop=64, jitter=16,
    D=64, depth=4, pool=11, shortcut="membrane", kd_mask="keep",
    tile=0, halo=32, calib_crops=4, data_root="data", out_root="outputs", force=False, save_pred=False,
    neuron="lif",  # "pact1" = PACT 1-bit unit with a straight-through gradient in a logic-merge SNN student at T=1
)
# optional keys: a stored cfg without them was produced with the default value
CFG_ADDED = {"neuron": "lif"}
# ablation -> config overrides (no_kd switches the method, see resolve)
ABLATIONS = {"none": {}, "no_box": dict(pool=0), "spike_shortcut": dict(shortcut="spike"), "no_kd": {},
             "kd_labeled_only": dict(kd_mask="labeled"),
             "kd_unlabeled_matched": dict(kd_mask="unlabeled_matched"),  # as many unlabeled pixels as labeled
             # student depth (the teacher keeps the full depth, see build_models); SNN students only
             "depth0": dict(depth=0), "depth1": dict(depth=1), "depth2": dict(depth=2)}
DEPTH_ABLATIONS = ("depth0", "depth1", "depth2")
# own methods: (student is an SNN, student is distilled from a same-structure ANN teacher)
OWN = {"spikefree": (True, True), "spikefree_nokd": (True, False), "ann": (False, False), "ann_selfkd": (False, True),
       "ann_a1": (False, True), "ann_a2": (False, True), "ann_a4": (False, True), "ann_a1r": (False, True)}
ABITS = {"ann_a1": 1, "ann_a2": 2, "ann_a4": 4, "ann_a1r": 1}  # post-activation k-bit QAT ANNs (activation bits), distilled from the ANN teacher
# the 1-bit ANN with the BNN recipe of Bi-Real Net / ReActNet that applies to a 1-bit residual
# stream: initialized from the trained full-precision teacher and trained with the ApproxSign gradient
FROM_TEACHER = ("ann_a1r",)
SHORTCUTS = ("membrane", "spike", "or", "iand")  # user-settable; "post" is internal to ann_a2 / ann_a4
BINRES = ("or", "iand")  # binary-preserving logic merges (SNN students only)
PATCH_OWN = ("spikefree_patch", "ann_patch")  # same-backbone patch-wise ablation (patchwise/own_patch.py)
PRECS, MEMS = ("fp32", "int8"), tuple(E_BIT)


def resolve(cfg):
    """Defaults + overrides, validated; derives T (1 for ANN methods), inductive, ablation overrides and
    effective_method. Unknown keys raise (catches --set typos)."""
    bad = set(cfg) - set(DEFAULTS)
    if bad:
        raise ValueError("unknown config keys: %s" % sorted(bad))
    c = dict(DEFAULTS, **cfg)
    for k in ("T", "n_per_class", "seed", "iters", "bs", "crop", "jitter", "D", "depth", "pool", "tile", "halo",
              "calib_crops"):
        if not isinstance(c[k], int) or isinstance(c[k], bool):
            raise ValueError("config %s must be an int, got %r" % (k, c[k]))
    if c["ablation"] not in ABLATIONS:
        raise ValueError("ablation must be one of %s, got %r" % (sorted(ABLATIONS), c["ablation"]))
    if c["split"] not in ("random", "official"):
        raise ValueError("split must be random or official, got %r" % (c["split"],))
    ind = c["split"] == "official"  # official split = inductive protocol, random split = transductive
    if c["inductive"] not in ("auto", None) and bool(c["inductive"]) != ind:
        raise ValueError("inductive=%r contradicts split=%s (official => inductive, random => transductive)"
                         % (c["inductive"], c["split"]))
    c["inductive"] = ind
    if ind:
        c["n_per_class"] = 0  # the official split fixes the training set; tag reads "official0"
    if c["shortcut"] not in SHORTCUTS:
        raise ValueError("shortcut must be one of %s, got %r" % (SHORTCUTS, c["shortcut"]))
    if c["shortcut"] in BINRES and c["ablation"] == "spike_shortcut":
        raise ValueError("shortcut=%s contradicts ablation spike_shortcut" % c["shortcut"])
    c.update(ABLATIONS[c["ablation"]])
    m = c["method"]
    if c["ablation"] == "no_kd":
        if m != "spikefree":
            raise ValueError("ablation no_kd applies to method spikefree, got %r" % m)
        m = "spikefree_nokd"
    c["effective_method"] = m
    if c["shortcut"] in BINRES and m not in ("spikefree", "spikefree_nokd", "spikefree_patch"):
        raise ValueError("shortcut=%s applies to spikefree / spikefree_nokd / spikefree_patch, got %r"
                         % (c["shortcut"], m))
    if c["neuron"] not in ("lif", "pact1"):
        raise ValueError("neuron must be lif or pact1, got %r" % (c["neuron"],))
    if c["neuron"] == "pact1" and (c["shortcut"] not in BINRES or m not in ("spikefree", "spikefree_nokd")
                                   or c["T"] != 1):
        raise ValueError("neuron=pact1 applies to spikefree / spikefree_nokd with shortcut or / iand at T=1")
    if m in ABITS and (c["shortcut"] != "membrane" or c["ablation"] != "none"):
        raise ValueError("%s has a fixed architecture: no shortcut override or ablation" % m)
    if m in PATCH_OWN:
        if c["ablation"] != "none":
            raise ValueError("ablations apply to the whole-image methods, got %r for %s" % (c["ablation"], m))
        if m == "ann_patch":
            c["T"] = 1
    if m in OWN:
        snn, kd = OWN[m]
        if not snn:
            c["T"] = 1
        if kd and not c["kd"] > 0:
            raise ValueError("method %s needs kd > 0" % m)
        if c["ablation"] in DEPTH_ABLATIONS and not snn:
            raise ValueError("depth ablations apply to the SNN students, got %r" % m)
        if c["ablation"] in ("kd_labeled_only", "kd_unlabeled_matched") and not kd:
            raise ValueError("ablation %s needs a distilled method, got %r" % (c["ablation"], m))
    return c


def make_tag(c):
    t = "%s_%s_T%d_%s%d_s%d" % (c["dataset"], c["method"], c["T"], c["split"], c["n_per_class"], c["seed"])
    if c["shortcut"] in BINRES:
        t += "_" + c["shortcut"]
    if c["neuron"] != DEFAULTS["neuron"]:
        t += "_" + c["neuron"]
    if c["D"] != DEFAULTS["D"]:  # non-default width / depth (default values add nothing to the tag)
        t += "_D%d" % c["D"]
    if c["depth"] != ABLATIONS[c["ablation"]].get("depth", DEFAULTS["depth"]):
        t += "_N%d" % c["depth"]
    for k in ("tau", "kd"):  # sensitivity runs; default values add nothing to the tag
        if float(c[k]) != float(DEFAULTS[k]):
            t += "_%s%g" % (k, c[k])
    return t if c["ablation"] == "none" else t + "_" + c["ablation"]


def git_commit():
    """HEAD sha (+ "-dirty") of the local checkout; "unknown" outside a git checkout."""
    try:
        top = subprocess.run(["git", "-C", ROOT, "rev-parse", "--show-toplevel"], capture_output=True,
                             text=True, timeout=10)
        if top.returncode == 0 and os.path.samefile(top.stdout.strip(), ROOT):
            sha = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True,
                                 timeout=10).stdout.strip()
            dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True, timeout=10).stdout.strip()
            return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


# ---------------------------------------------------------------- data context
def prepare(c, device="cuda"):
    """Scene, split, allowed region and training-label map shared by all methods."""
    # official split: features fitted on the allowed region only (strictly inductive); random: all pixels
    x, gt = load_scene(c["dataset"], c["data_root"], inductive=c["inductive"])
    if c["split"] == "official":
        tr, te = official_split(c["dataset"], c["data_root"], gt=gt)  # checks labels and disjointness
    else:
        tr, te = random_split(gt, c["n_per_class"], c["seed"])
    if (gt[te[:, 0], te[:, 1]] < 1).any() or (gt[tr[:, 0], tr[:, 1]] < 1).any():
        raise ValueError("unlabeled pixels in the train / test split")
    gt_train = np.zeros_like(gt)
    gt_train[tr[:, 0], tr[:, 1]] = gt[tr[:, 0], tr[:, 1]]
    allowed = allowed_mask(gt.shape, tr, te, c["inductive"])
    return dict(x=x, gt=gt, train_xy=tr, test_xy=te, gt_train=gt_train, allowed=allowed,
                ncls=int(gt.max()), device=device)


def make_sampler(c, ctx):
    return CropSampler(ctx["x"], ctx["gt_train"], ctx["allowed"], c["crop"], c["jitter"], ctx["device"])


# ---------------------------------------------------------------- evaluation
def profile_scene(net, snn, x, T, tile, halo, scaled_binary=False):
    """Operation / traffic counts of one full-scene inference (summed over tiles, halos included): layer counts,
    their per-kind breakdown, and the fused-dataflow counts (boundaries reported by SpikeFreeNet).
    scaled_binary: 1-bit ANN, {0, alpha} conv inputs charged as accumulates (see Profiler)."""
    with Profiler(net, snn, scaled_binary=scaled_binary) as prof, hooks.active(prof):
        scene_pass(net, x, T, tile, halo)
    return dict(prof.counts), counts_by_kind(prof.log), dict(prof.fused)


@torch.no_grad()
def conv_input_density(net, x, T, tile, halo):
    """Fraction of nonzero input elements of each block conv over one scene pass (halos included): the activation
    density an ANN accelerator that skips zeros would exploit (for an SNN, the spike rate of the conv input)."""
    sums = [[0.0, 0] for _ in net.convs]

    def hook(i):
        def f(mod, inp):
            sums[i][0] += float((inp[0] != 0).sum())
            sums[i][1] += inp[0].numel()
        return f

    hs = [conv.register_forward_pre_hook(hook(i)) for i, conv in enumerate(net.convs)]
    try:
        scene_pass(net, x, T, tile, halo)
    finally:
        for h in hs:
            h.remove()
    return [s / n for s, n in sums]


def evaluate_scene_model(net, snn, T, c, ctx, sampler):
    """fp32 and post-training-quantized accuracy, map time, firing rates and energy of a whole-image model."""
    x, gt, te = ctx["x"], ctx["gt"], ctx["test_xy"]
    tile, halo = c["tile"], c["halo"]
    net.eval()
    pred, rates = scene_pass(net, x, T, tile, halo)  # also warms up cuDNN before timing
    merge_fp32 = net.merge_rates()
    fp32 = metrics(pred.cpu().numpy(), gt, te)
    lg = scene_logits(net, x, T, tile, halo)  # post-hoc smoothing of the fp32 logits (no-box control)
    post = {name: metrics(p, gt, te) for name, p in post_filter_preds(lg).items()}
    post["k"] = POST_K
    del lg
    density = conv_input_density(net, x, T, tile, halo)
    torch.cuda.synchronize()
    t0 = time.time()
    predict_scene(net, x, T, tile, halo)
    torch.cuda.synchronize()
    map_s = time.time() - t0
    ab = ABITS.get(c["effective_method"])  # k-bit ANN: int8 activations priced at k bits
    sb = ab == 1  # 1-bit ANN: {0, alpha} conv inputs are accumulate-only, like spikes
    counts_fp32, kinds_fp32, fused_fp32 = profile_scene(net, snn, x, T, tile, halo, sb)

    calib = sampler.sample(c["calib_crops"], np.random.RandomState(c["seed"] + 7919))[0]
    q = quantize(net, calib, snn, T)
    qpred, qrates = scene_pass(q, x, T, tile, halo)
    merge_q = q.merge_rates()
    quant = metrics(qpred.cpu().numpy(), gt, te)
    counts_q, kinds_q, fused_q = profile_scene(q, snn, x, T, tile, halo, sb)
    en = {"fp32": {m: energy(counts_fp32, "fp32", m) for m in MEMS},
          "int8": {m: energy(counts_q, "int8", m, abits=ab) for m in MEMS}}
    en_f = {"fp32": {m: energy(fused_fp32, "fp32", m) for m in MEMS},
            "int8": {m: energy(fused_q, "int8", m, abits=ab) for m in MEMS}}
    return dict(pred_fp32=pred.cpu().numpy(),
                fp32=fp32, post_filter=post, conv_input_density_fp32=density, quant=quant, quant_drop_OA=fp32["OA"] - quant["OA"], energy=en,
                counts=dict(fp32=counts_fp32, int8=counts_q), counts_by_kind=dict(fp32=kinds_fp32, int8=kinds_q),
                energy_fused=en_f, counts_fused=dict(fp32=fused_fp32, int8=fused_q), act_bits=ab,
                merge_rates_fp32=merge_fp32, merge_rates_quant=merge_q,
                map_s=map_s,
                firing_rates_fp32=rates, firing_rates_quant=qrates,
                neuron_thresholds=[float(a.quant_threshold()) for a in getattr(net, "acts", []) if hasattr(a, "quant_threshold")],
                params=int(sum(p.numel() for p in net.parameters())))


def build_models(c, ctx):
    """(teacher or None, student). The student is built right after torch.manual_seed(seed) and the teacher
    under seed + 10000, so a student's init does not depend on whether a teacher exists (paired comparisons
    spikefree vs spikefree_nokd start from the same weights; train_model reseeds the crop stream too)."""
    snn, use_kd = OWN[c["effective_method"]]
    cin = ctx["x"].shape[-1]

    m = c["effective_method"]
    # the teacher is the standard pre-activation ANN for the binary-residual and k-bit students; the membrane and
    # spike_shortcut students are distilled from an ANN with their own shortcut
    student_arch = dict(shortcut="post", abits=ABITS[m]) if m in ABITS else dict(shortcut=c["shortcut"])
    if c["neuron"] != "lif":
        student_arch["neuron"] = c["neuron"]
    if m in FROM_TEACHER:
        student_arch["approx_sign"] = True
    new = m in ABITS or c["shortcut"] in BINRES
    teacher_arch = dict(shortcut="membrane") if new else dict(shortcut=c["shortcut"])

    def build(s, arch, depth):
        return SpikeFreeNet(cin, ctx["ncls"], c["D"], depth, c["pool"], snn=s, **arch).to(ctx["device"])

    # depth ablations shrink the student only: the teacher keeps the default depth, so the comparison isolates the
    # student's blocks (otherwise the teacher is the same structure as the student)
    t_depth = DEFAULTS["depth"] if c["ablation"] in DEPTH_ABLATIONS else c["depth"]
    teacher = None
    if use_kd:
        torch.manual_seed(c["seed"] + 10000)
        teacher = build(False, teacher_arch, t_depth)
    torch.manual_seed(c["seed"])
    return teacher, build(snn, student_arch, c["depth"])


@torch.no_grad()
def init_from_teacher(student, teacher):
    """Copy every parameter and buffer the two networks share by name and shape (stem, block convs and BNs, head);
    the student's own quantizers keep their initialization."""
    t = teacher.state_dict()
    s = student.state_dict()
    s.update({k: v.clone() for k, v in t.items() if k in s and s[k].shape == v.shape})
    student.load_state_dict(s)


def run_own(c, ctx):
    """spikefree / spikefree_nokd / ann / ann_selfkd / k-bit ANNs on the SpikeFreeNet backbone."""
    snn, use_kd = OWN[c["effective_method"]]
    dev = ctx["device"]
    sampler = make_sampler(c, ctx)
    teacher, net = build_models(c, ctx)
    out = {}
    train_s = 0.0
    if teacher is not None:
        r = train_model(teacher, sampler, 1, c["iters"], seed=c["seed"], lr=c["lr"], bs=c["bs"])
        train_s += r["train_s"]
        teacher.eval()
        out["teacher"] = dict(metrics(predict_scene(teacher, ctx["x"], 1, c["tile"], c["halo"]), ctx["gt"],
                                      ctx["test_xy"]), train=r)
        if c["effective_method"] in FROM_TEACHER:
            init_from_teacher(net, teacher)
    r = train_model(net, sampler, c["T"], c["iters"], teacher=teacher, kd=c["kd"], tau=c["tau"], seed=c["seed"],
                    lr=c["lr"], bs=c["bs"], kd_mask=c["kd_mask"])
    train_s += r["train_s"]
    out.update(evaluate_scene_model(net, snn, c["T"], c, ctx, sampler))
    out.update(train_s=train_s, train=r, snn=snn)
    return out


METHODS = {m: run_own for m in OWN}


def _run_own_patch(c, ctx):
    from .patchwise.own_patch import run_own_patch
    return run_own_patch(c, ctx)


METHODS.update({m: _run_own_patch for m in PATCH_OWN})


def register_method(name, fn):
    """fn(cfg, ctx) -> dict of results; run() adds the common fields and writes the JSON."""
    METHODS[name] = fn


# ---------------------------------------------------------------- run
def _atomic_write(path, obj):
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# do not change what a run computes (save_pred only adds the stored maps; a record without them is never reused
# for save_pred=true, see _check_stored)
CFG_IGNORED = ("force", "out_root", "save_pred")


def _stored_cfg(c):
    return json.loads(json.dumps({k: v for k, v in c.items() if k not in CFG_IGNORED}))


def _check_same_cfg(stored, c, path):
    """An existing result is reused only if it was produced by the same resolved config."""
    old = dict(CFG_ADDED, **{k: v for k, v in stored.get("cfg", {}).items() if k not in CFG_IGNORED})
    new = _stored_cfg(c)
    if old != new:
        diff = sorted(k for k in set(old) | set(new) if old.get(k, "<missing>") != new.get(k, "<missing>"))
        raise ValueError("%s exists but was produced by a different config (%s); pass --force to overwrite "
                         "or use another exp" % (path, ", ".join("%s: %r -> %r" % (k, old.get(k, "<missing>"),
                                                                                   new.get(k, "<missing>"))
                                                                for k in diff)))


def pca_fit(c):
    """Which pixels the input standardisation / PCA was fitted on (stored in every new record)."""
    return "allowed_region" if c["inductive"] else "all_pixels"


def _check_stored(stored, c, path):
    """Skip-done guard: same resolved config; a save_pred run needs a stored map; an official-split record must use
    the inductive features."""
    _check_same_cfg(stored, c, path)
    if c["save_pred"] and "pred_fp32" not in stored:
        raise ValueError("%s exists without a stored prediction map (pred_fp32) but save_pred is set; pass --force "
                         "to rerun or use another exp" % path)
    if c["inductive"] and stored.get("pca_fit") != pca_fit(c):
        raise ValueError("%s exists but its features were not fitted on the allowed region only (pca_fit=%r); "
                         "pass --force to overwrite or use another exp" % (path, stored.get("pca_fit")))


def run(cfg):
    c = resolve(cfg)
    fn = METHODS.get(c["effective_method"])
    if fn is None:
        raise NotImplementedError("unknown method %r (known: %s)" % (c["effective_method"], sorted(METHODS)))
    tag = make_tag(c)
    out_dir = os.path.join(c["out_root"], c["exp"])
    path = os.path.join(out_dir, tag + ".json")
    if os.path.exists(path) and not c["force"]:
        with open(path) as f:
            stored = json.load(f)
        _check_stored(stored, c, path)
        return stored
    t0 = time.time()
    ctx = prepare(c)
    res = fn(c, ctx)
    rec = dict(tag=tag, cfg=_stored_cfg(c), method=c["method"],
               effective_method=c["effective_method"], dataset=c["dataset"], T=c["T"], split=c["split"],
               seed=c["seed"], inductive=c["inductive"], ablation=c["ablation"], pca_fit=pca_fit(c),
               features=cache_name(c["dataset"], c["inductive"]),
               H=int(ctx["gt"].shape[0]), W=int(ctx["gt"].shape[1]), ncls=ctx["ncls"],
               n_train=int(len(ctx["train_xy"])), n_test=int(len(ctx["test_xy"])),
               git_commit=git_commit(), torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               finished=datetime.datetime.now().isoformat(timespec="seconds"))
    pred = res.pop("pred_fp32", None)  # full-scene fp32 class map; stored only with save_pred
    rec.update(res)
    if c["save_pred"]:
        if pred is None:
            raise RuntimeError("method %s returned no prediction map" % c["effective_method"])
        if tuple(pred.shape) != tuple(ctx["gt"].shape):
            raise ValueError("prediction map %s does not match the scene %s" % (pred.shape, ctx["gt"].shape))
        rec["pred_fp32"], rec["gt_map"] = mapcodec.encode(pred), mapcodec.encode(ctx["gt"])
    rec["wall_s"] = time.time() - t0
    rec = json.loads(json.dumps(rec))  # what is returned equals what a later skip_done load returns
    os.makedirs(out_dir, exist_ok=True)
    _atomic_write(path, rec)
    return rec


def parse_sets(items):
    """["key=value", ...] -> dict, values parsed as YAML scalars (2 -> int, 0.5 -> float, true -> bool)."""
    import yaml
    out = {}
    for it in items:
        if "=" not in it:
            raise ValueError("--set expects key=value, got %r" % it)
        k, v = it.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def main(argv=None):
    import yaml
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--force", action="store_true", help="rerun even if the result JSON exists")
    a = ap.parse_args(argv)
    cfg = {}
    if a.config:
        with open(a.config) as f:
            cfg = yaml.safe_load(f) or {}
    cfg.update(parse_sets(a.set))
    if a.force:
        cfg["force"] = True
    r = run(cfg)
    line = "%s | OA %.2f AA %.2f k %.2f" % (r["tag"], r["fp32"]["OA"], r["fp32"]["AA"], r["fp32"]["kappa"]) \
        if "fp32" in r else r["tag"]
    if r.get("quant"):
        line += " | int8 OA %.2f" % r["quant"]["OA"]
    if "energy" in r:
        line += " | E int8+sram %.3f mJ | map %.3f s" % (r["energy"]["int8"]["sram"]["total_mJ"], r["map_s"])
    print(line, flush=True)
    return r


if __name__ == "__main__":
    main()
