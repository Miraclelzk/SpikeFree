# SpikeFree

Code for *Patch-Free Spiking Neural Networks for Memory-Aware and Energy-Efficient Hyperspectral Image
Classification*.

SpikeFree classifies a whole hyperspectral scene in one forward pass at a single time step and stores only 1-bit
spike maps between its blocks. The repository also contains the energy profiler used in the paper.

## Install

```bash
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Tested with Python 3.8 and a CUDA GPU.

## Data

Put the `.mat` files in `./data`:

| Key | Dataset | Files |
|---|---|---|
| `WHLK` | WHU-Hi-LongKou | `WHU_Hi_LongKou.mat`, `WHU_Hi_LongKou_gt.mat` |
| `WHHC` | WHU-Hi-HanChuan | `WHU_Hi_HanChuan.mat`, `WHU_Hi_HanChuan_gt.mat` |
| `HU` | Houston 2013 | `2013_IEEE_GRSS_DF_Contest_CASI.mat`, `2013_IEEE_GRSS_DF_Contest_GT.mat` |
| `PU` | Pavia University | `PaviaU.mat`, `PaviaU_gt.mat` |
| `IP` | Indian Pines | `Indian_pines_corrected.mat`, `Indian_pines_gt.mat` |
| `SA` | Salinas | `Salinas_corrected.mat`, `Salinas_gt.mat` |

The official Houston 2013 split also needs `Houston_train_gt.mat` and `Houston_test_gt.mat`.

## Usage

```bash
export PYTHONPATH=$PWD/src
python scripts/build_cache.py WHLK WHHC HU PU IP SA HU:inductive   # PCA-30 inputs, once
python -m spikefree.run --config configs/main.yaml --set dataset=WHLK seed=0
```

Each run trains the model, evaluates it on the whole scene in fp32 and int8, estimates its energy and writes
`outputs/<exp>/<tag>.json`. Override any setting with `--set key=value`, for example:

| Setting | Flags |
|---|---|
| SpikeFree (default) | none |
| Without distillation | `method=spikefree_nokd` |
| Reference ANN | `method=ann shortcut=membrane` |
| 1-bit / 2-bit / 4-bit ANN | `method=ann_a1` / `ann_a2` / `ann_a4` with `shortcut=membrane` |
| Houston official split | `dataset=HU split=official` |
| Labels per class | `n_per_class=5` |

All runs of the paper and a summary of the results:

```bash
bash scripts/reproduce.sh all        # or main | official | ablation | labels | factorial
python scripts/summarize.py --exp main
```

`summarize.py` prints mean ± std over seeds of the accuracy and of the int8 energy per scene (layer-wise SRAM,
layer-wise DRAM and fused DRAM).

## Energy profiler

`spikefree.energy.Profiler` counts the operations and the memory traffic of one forward pass over the scene, and
`spikefree.energy.energy` prices them with the constants of the paper. The counting rules are documented in
`src/spikefree/energy.py`. To profile your own patch-wise model:

```python
from spikefree.data import load_scene
from spikefree.energy import energy
from spikefree.patchwise.patch import profile_patch

x, gt = load_scene("PU")
model = MyPatchNet(cin=30, ncls=int(gt.max())).cuda().eval()   # [N, 30, P, P] -> [N, ncls]
counts = profile_patch(model, dict(patch=13, snn=False, T=1), x)
print(energy(counts, "int8", "sram")["total_mJ"], "mJ")
```

For spiking models with more than one time step, use `scripts/energy_constants.py` to apply the membrane rule.

## Baselines

The published comparison methods are not included. Please use their original code.
