import json
import os

import numpy as np
import pytest
import torch

import spikefree.run as R

FIELDS = ["tag", "cfg", "method", "T", "inductive", "dataset", "H", "W", "ncls", "n_train", "n_test",
          "fp32", "quant", "quant_drop_OA", "energy", "counts", "map_s", "firing_rates_fp32",
          "firing_rates_quant", "params", "train_s", "git_commit"]


def _cfg(tmp_path, **kw):
    c = dict(dataset="PU", method="spikefree", T=2, seed=0, iters=2, out_root=str(tmp_path), exp="t")
    c.update(kw)
    return c


def test_run_smoke(tmp_path):
    res = R.run(_cfg(tmp_path, iters=20))
    path = os.path.join(str(tmp_path), "t", res["tag"] + ".json")
    assert os.path.exists(path)
    on_disk = json.load(open(path))
    for k in FIELDS:
        assert k in on_disk, k
    assert on_disk["tag"] == "PU_spikefree_T2_random30_s0"
    for part in ("fp32", "quant"):
        for k in ("OA", "AA", "kappa", "per_class", "boundary_acc", "interior_acc"):
            assert k in on_disk[part], (part, k)
        assert 0 <= on_disk[part]["OA"] <= 100 and len(on_disk[part]["per_class"]) == 9
    for prec in ("fp32", "int8"):
        for mem in ("none", "sram", "dram"):
            e = on_disk["energy"][prec][mem]
            assert e["total_mJ"] > 0
    assert on_disk["energy"]["int8"]["sram"]["total_mJ"] < on_disk["energy"]["fp32"]["sram"]["total_mJ"]
    assert len(on_disk["firing_rates_fp32"]) == 5 and len(on_disk["firing_rates_quant"]) == 5
    assert on_disk["teacher"]["OA"] >= 0 and on_disk["n_train"] == 9 * 30
    assert on_disk["map_s"] > 0 and on_disk["params"] > 0
    assert not os.path.exists(path + ".tmp")


@pytest.mark.parametrize("method", ["ann", "ann_selfkd", "spikefree_nokd"])
def test_run_other_methods(tmp_path, method):
    res = R.run(_cfg(tmp_path, method=method))
    snn = method.startswith("spikefree")
    assert res["T"] == (2 if snn else 1)
    assert res["tag"] == "PU_%s_T%d_random30_s0" % (method, res["T"])
    assert ("teacher" in res) == (method == "ann_selfkd")
    assert (len(res["firing_rates_fp32"]) > 0) == snn


def test_result_written_atomically(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("crash mid-run")

    monkeypatch.setattr(R, "quantize", boom)
    with pytest.raises(RuntimeError):
        R.run(_cfg(tmp_path))
    d = os.path.join(str(tmp_path), "t")
    assert not os.path.isdir(d) or os.listdir(d) == []
    monkeypatch.undo()

    real_dump = json.dump

    def dump_then_crash(obj, f, **k):
        real_dump(obj, f, **k)
        f.flush()
        raise OSError("disk full")

    monkeypatch.setattr(R.json, "dump", dump_then_crash)
    with pytest.raises(OSError):
        R.run(_cfg(tmp_path))
    assert os.listdir(d) == []  # neither the json nor a stale .tmp


def test_skip_done(tmp_path, monkeypatch):
    first = R.run(_cfg(tmp_path))

    def no_training(*a, **k):
        raise AssertionError("trained although the result exists")

    monkeypatch.setattr(R, "train_model", no_training)
    second = R.run(_cfg(tmp_path))
    assert second == first
    with pytest.raises(AssertionError):
        R.run(_cfg(tmp_path, force=True))


def test_skip_done_rejects_changed_cfg(tmp_path):
    first = R.run(_cfg(tmp_path, iters=2))
    with pytest.raises(ValueError, match="iters"):
        R.run(_cfg(tmp_path, iters=3))  # same tag, different config: never silently reuse
    again = R.run(_cfg(tmp_path, iters=3, force=True))
    assert again["cfg"]["iters"] == 3 and again["tag"] == first["tag"]
    assert R.run(_cfg(tmp_path, iters=3))["finished"] == again["finished"]  # now reusable
    assert R.run(_cfg(tmp_path, iters=3, out_root=str(tmp_path)))["cfg"]["iters"] == 3


def test_student_init_independent_of_teacher():
    """Paired spikefree vs spikefree_nokd runs start from the same student weights at the same seed."""
    ctx = dict(x=np.zeros((4, 4, 30), dtype=np.float32), ncls=9, device="cuda")
    t1, s1 = R.build_models(R.resolve(dict(method="spikefree", seed=0)), ctx)
    t2, s2 = R.build_models(R.resolve(dict(method="spikefree_nokd", seed=0)), ctx)
    assert t1 is not None and t2 is None
    a, b = s1.state_dict(), s2.state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    tw, sw = t1.stem[0].weight, s1.stem[0].weight
    assert not torch.equal(tw, sw)  # teacher init differs from the student's
    _, s3 = R.build_models(R.resolve(dict(method="spikefree_nokd", seed=1)), ctx)
    assert not torch.equal(s3.stem[0].weight, sw)


def test_tag_marks_nondefault_tau_and_kd():
    """tau / kd sensitivity runs get their own tags; default-valued runs keep the plain tag."""
    base = dict(dataset="PU", method="spikefree", T=1, shortcut="iand", seed=100)
    assert R.make_tag(R.resolve(base)) == "PU_spikefree_T1_random30_s100_iand"
    assert R.make_tag(R.resolve(dict(base, tau=4.0))) == "PU_spikefree_T1_random30_s100_iand_tau4"
    assert R.make_tag(R.resolve(dict(base, kd=0.5))) == "PU_spikefree_T1_random30_s100_iand_kd0.5"
    assert R.make_tag(R.resolve(dict(base, tau=1.0, kd=2.0))) == "PU_spikefree_T1_random30_s100_iand_tau1_kd2"
    assert R.make_tag(R.resolve(dict(base, tau=2, kd=1))) == "PU_spikefree_T1_random30_s100_iand"  # int == default
    a = R.make_tag(R.resolve(dict(base, kd=2.0, ablation="kd_labeled_only")))
    assert a == "PU_spikefree_T1_random30_s100_iand_kd2_kd_labeled_only"


def test_tag_and_ablation():
    c = R.resolve(dict(dataset="WHLK", method="spikefree", seed=3))
    assert R.make_tag(c) == "WHLK_spikefree_T2_random30_s3"
    c = R.resolve(dict(dataset="HU", method="ann", split="official", T=2, ablation="no_box"))
    assert c["inductive"] is True and c["T"] == 1 and c["pool"] == 0 and c["n_per_class"] == 0
    assert R.make_tag(c) == "HU_ann_T1_official0_s0_no_box"
    c = R.resolve(dict(dataset="PU", method="spikefree", ablation="no_kd"))
    assert c["effective_method"] == "spikefree_nokd"
    assert R.resolve(dict(dataset="PU", ablation="kd_labeled_only"))["kd_mask"] == "labeled"
    assert R.resolve(dict(dataset="PU", ablation="kd_unlabeled_matched"))["kd_mask"] == "unlabeled_matched"
    with pytest.raises(ValueError):
        R.resolve(dict(dataset="PU", method="spikefree_nokd", ablation="kd_unlabeled_matched"))
    assert R.resolve(dict(dataset="PU", ablation="spike_shortcut"))["shortcut"] == "spike"
    assert R.resolve(dict(dataset="PU"))["inductive"] is False
    with pytest.raises(ValueError):
        R.resolve(dict(dataset="PU", split="random", inductive=True))
    with pytest.raises(ValueError):
        R.resolve(dict(dataset="PU", ablation="bogus"))
    with pytest.raises(ValueError):
        R.resolve(dict(dataset="PU", seed="$s"))  # an unexpanded shell variable
    with pytest.raises(ValueError):
        R.resolve(dict(dataset="PU", sed=1))  # typo in a key


def test_unknown_method_dispatch(tmp_path):
    with pytest.raises(NotImplementedError):
        R.run(_cfg(tmp_path, method="no_such_method"))
    calls = []

    def fake(cfg, ctx):
        calls.append(cfg["method"])
        return dict(fake=True)

    R.register_method("fake_method", fake)
    try:
        res = R.run(_cfg(tmp_path, method="fake_method"))
        assert calls == ["fake_method"] and res["fake"] is True and "git_commit" in res
    finally:
        R.METHODS.pop("fake_method")


def test_cli_set_parsing():
    cfg = R.parse_sets(["dataset=WHLK", "seed=2", "kd=0.5", "tile=0", "exp=main"])
    assert cfg == dict(dataset="WHLK", seed=2, kd=0.5, tile=0, exp="main")


@pytest.mark.parametrize("method", ["spikefree_patch", "ann_patch"])
def test_run_own_patch(tmp_path, method):
    res = R.run(_cfg(tmp_path, method=method, T=1, iters=30))
    snn = method == "spikefree_patch"
    assert res["tag"] == "PU_%s_T1_random30_s0" % method and res["quant"] is None
    assert res["train"]["iters"] >= 30 and res["meta"]["patch"] == 11
    assert 0 <= res["fp32"]["OA"] <= 100 and res["energy"]["int8"]["sram"]["total_mJ"] > 0
    assert (len(res["firing_rates_fp32"]) == 5) == snn
    # patch-wise inference recomputes the convs for every pixel: far more MACs than the whole-image pass
    whole = R.run(_cfg(tmp_path, method="spikefree" if snn else "ann", T=1, exp="w"))
    assert res["counts"]["fp32"]["mac"] > 10 * whole["counts"]["fp32"]["mac"]
    with pytest.raises(ValueError):
        R.resolve(dict(method=method, ablation="no_box"))


# ---------------------------------------------------------------- skip-done guards, breakdown
def test_counts_by_kind_and_pca_fit(tmp_path):
    res = R.run(_cfg(tmp_path))
    assert res["pca_fit"] == "all_pixels" and res["features"] == "PU_pca30.npz"
    for prec in ("fp32", "int8"):
        kinds = res["counts_by_kind"][prec]
        assert {"conv", "lif", "box", "residual"} <= set(kinds), set(kinds)
        for k, v in res["counts"][prec].items():
            assert abs(sum(d[k] for d in kinds.values()) - v) <= 1e-6 * max(1.0, abs(v))


def test_check_stored_inductive_features():
    o = R.resolve(dict(dataset="HU", method="spikefree", split="official"))
    with pytest.raises(ValueError, match="allowed region"):
        R._check_stored(dict(cfg=R._stored_cfg(o)), o, "x.json")  # pre-fix official record (transductive PCA)
    R._check_stored(dict(cfg=R._stored_cfg(o), pca_fit="allowed_region"), o, "x.json")
    p = R.resolve(dict(dataset="PU", method="spikefree"))
    R._check_stored(dict(cfg=R._stored_cfg(p)), p, "x.json")  # random split: never checked


def test_prepare_official_uses_inductive_features():
    from spikefree.data import cache_dir, cache_name, load_scene
    if not os.path.exists(os.path.join(cache_dir(), cache_name("HU", True))):
        pytest.skip("HU inductive cache not built")
    c = R.resolve(dict(dataset="HU", method="spikefree", split="official"))
    ctx = R.prepare(c)
    assert np.array_equal(ctx["x"], load_scene("HU", inductive=True)[0])
    assert len(ctx["train_xy"]) == 2832 and len(ctx["test_xy"]) == 12197
    assert not ctx["allowed"][ctx["test_xy"][:, 0], ctx["test_xy"][:, 1]].any()


# ---- binary-preserving residual / k-bit ANN / fused dataflow
@pytest.mark.parametrize("kw,tag", [
    (dict(T=1, shortcut="or"), "PU_spikefree_T1_random30_s0_or"),
    (dict(T=1, shortcut="iand"), "PU_spikefree_T1_random30_s0_iand"),
    (dict(method="ann_a2"), "PU_ann_a2_T1_random30_s0"),
])
def test_new_methods_run(tmp_path, kw, tag):
    r = R.run(_cfg(tmp_path, **kw))
    assert r["tag"] == tag and "teacher" in r
    for p in ("fp32", "int8"):
        assert r["energy_fused"][p]["dram"]["total_mJ"] > 0
        assert r["counts_fused"][p]["mac"] == pytest.approx(r["counts"][p]["mac"])
    assert r["act_bits"] == (2 if kw.get("method") == "ann_a2" else None)
    assert (len(r["merge_rates_fp32"]) == 4) == ("shortcut" in kw)
    assert len(r["merge_rates_quant"]) == len(r["merge_rates_fp32"])


# ---- 1-bit ANN and depth ablation
def test_ann_a1_runs(tmp_path):
    r = R.run(_cfg(tmp_path, method="ann_a1"))
    assert r["tag"] == "PU_ann_a1_T1_random30_s0" and r["act_bits"] == 1 and "teacher" in r
    assert r["energy_fused"]["int8"]["dram"]["total_mJ"] > 0
    for p in ("fp32", "int8"):  # block convs read {0, alpha}: accumulates, like the spiking convs
        k = r["counts_by_kind"][p]["conv"]
        assert k["ac"] > 0 and k["mac"] < r["counts"][p]["mac"] + 1
    a2 = R.run(_cfg(tmp_path, method="ann_a2"))
    assert a2["counts_by_kind"]["int8"]["conv"]["ac"] == 0


@pytest.mark.parametrize("kw", [dict(method="ann"), dict(T=1, shortcut="iand")])
def test_conv_input_density(tmp_path, kw):
    r = R.run(_cfg(tmp_path, **kw))
    d = r["conv_input_density_fp32"]
    assert len(d) == 4 and all(0.0 <= v <= 1.0 for v in d)
    assert r["conv_input_density_fp32"] == json_roundtrip(d)
    if "shortcut" in kw:  # SNN block convs read the merged spike stream: its rates
        assert d[1:] == pytest.approx(r["merge_rates_fp32"][:3], abs=1e-6)


def json_roundtrip(v):
    return json.loads(json.dumps(v))


@pytest.mark.parametrize("d", [0, 1, 2])
def test_depth_ablation(tmp_path, d):
    c = R.resolve(_cfg(tmp_path, T=1, shortcut="iand", ablation="depth%d" % d))
    assert c["depth"] == d and R.make_tag(c) == "PU_spikefree_T1_random30_s0_iand_depth%d" % d
    ctx = dict(x=np.zeros((4, 4, 30), np.float32), ncls=9, device="cpu")
    teacher, student = R.build_models(c, ctx)
    assert student.depth == d and teacher.depth == 4  # only the student loses blocks; same full-depth teacher
    if d == 0:
        r = R.run(_cfg(tmp_path, T=1, shortcut="iand", ablation="depth0"))
        assert r["cfg"]["depth"] == 0 and len(r["firing_rates_fp32"]) == 1
    for kw in (dict(method="ann", ablation="depth0"), dict(method="ann_a1", ablation="depth1")):
        with pytest.raises(ValueError):
            R.resolve(_cfg(tmp_path, **kw))


def test_tags_distinct(tmp_path):
    tags = {R.make_tag(R.resolve(_cfg(tmp_path, T=1, **kw)))
            for kw in ({}, dict(shortcut="or"), dict(shortcut="iand"))}
    assert len(tags) == 3


def test_new_method_validation(tmp_path):
    for kw in (dict(method="ann", shortcut="or"), dict(shortcut="xor"), dict(method="ann_a2", shortcut="or"),
               dict(shortcut="or", ablation="spike_shortcut"), dict(method="ann_a4", ablation="no_box")):
        with pytest.raises(ValueError):
            R.resolve(_cfg(tmp_path, **kw))


def test_teacher_is_standard_ann(tmp_path):
    ctx = dict(x=np.zeros((4, 4, 30), np.float32), ncls=9, device="cpu")
    for kw in (dict(T=1, shortcut="or"), dict(method="ann_a2")):
        teacher, student = R.build_models(R.resolve(_cfg(tmp_path, **kw)), ctx)
        assert teacher.shortcut == "membrane" and not teacher.snn and teacher.abits == 0
        assert student.shortcut == kw.get("shortcut", "post")
    _, s4 = R.build_models(R.resolve(_cfg(tmp_path, method="ann_a4")), ctx)
    assert s4.abits == 4 and not s4.snn


def test_default_record_unchanged(tmp_path):
    r = R.run(_cfg(tmp_path))
    assert r["tag"] == "PU_spikefree_T2_random30_s0" and r["act_bits"] is None
    assert set(r["cfg"]) == (set(R.DEFAULTS) - set(R.CFG_IGNORED)) | {"effective_method"}  # no new cfg keys
    assert r["merge_rates_fp32"] == []


# ---------------------------------------------------------------- patch-wise binary residual
def test_patch_binres_tag_distinct():
    a = R.resolve(dict(method="spikefree_patch", T=1, shortcut="iand"))
    b = R.resolve(dict(method="spikefree_patch", T=1))
    assert R.make_tag(a) != R.make_tag(b) and R.make_tag(a).endswith("_iand")
    with pytest.raises(ValueError):
        R.resolve(dict(method="ann_patch", shortcut="iand"))


# ---------------------------------------------------------------- classification maps (save_pred)
def _map_oa(rec):
    from spikefree import mapcodec
    from spikefree.data import random_split
    pred, gt = mapcodec.decode(rec["pred_fp32"]), mapcodec.decode(rec["gt_map"])
    assert pred.shape == gt.shape == (rec["H"], rec["W"])
    _, te = random_split(gt, rec["cfg"]["n_per_class"], rec["seed"])
    return 100.0 * float((pred[te[:, 0], te[:, 1]] == gt[te[:, 0], te[:, 1]]).mean())


@pytest.mark.parametrize("kw", [dict(T=1, shortcut="iand"), dict(method="ann")])
def test_save_pred_roundtrip(tmp_path, kw):
    r = R.run(_cfg(tmp_path, save_pred=True, **kw))
    on_disk = json.load(open(os.path.join(str(tmp_path), "t", r["tag"] + ".json")))
    assert abs(_map_oa(on_disk) - on_disk["fp32"]["OA"]) < 1e-6
    assert "save_pred" not in on_disk["cfg"]
    assert R.run(_cfg(tmp_path, save_pred=True, **kw)) == on_disk  # skip-done keeps the map


def test_save_pred_patch(tmp_path):
    r = R.run(_cfg(tmp_path, save_pred=True, method="spikefree_patch", T=1, iters=30))
    assert abs(_map_oa(r) - r["fp32"]["OA"]) < 1e-6


def test_save_pred_off_no_fields(tmp_path):
    r = R.run(_cfg(tmp_path))
    assert "pred_fp32" not in r and "gt_map" not in r and "pred_fp32" not in json.dumps(r)


@pytest.mark.parametrize("kw", [dict(T=1, shortcut="iand", ablation="no_box"), dict(T=1, shortcut="iand")])
def test_post_filter_recorded(tmp_path, kw):
    r = R.run(_cfg(tmp_path, **kw))
    pf = r["post_filter"]
    assert pf["k"] == 11 and set(pf) == {"k", "logit_box", "majority"}
    for name in ("logit_box", "majority"):
        assert 0 <= pf[name]["OA"] <= 100 and len(pf[name]["per_class"]) == 9
    assert "post_filter" not in r["cfg"]


def test_save_pred_rejects_old_record(tmp_path):
    R.run(_cfg(tmp_path))
    with pytest.raises(ValueError, match="without a stored prediction map"):
        R.run(_cfg(tmp_path, save_pred=True))  # an existing record without a map is never silently reused
