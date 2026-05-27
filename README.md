# PD-MIL: Part-Discovery Multiple Instance Learning for Computational Pathology

PD-MIL adapts the part-discovery mechanism of **PDiscoFormer** (ECCV 2024) from natural
images to **whole-slide image (WSI) classification** under the Multiple Instance Learning
(MIL) setting. Instead of discovering object *parts* on a ViT patch grid, PD-MIL discovers
a fixed number of **prototypes** over a *bag* of pre-extracted patch features and aggregates
them for slide-level prediction.

It supports three pathology task families with a single model:

| Task | `--task_type` | Label format in manifest | Example |
|------|---------------|--------------------------|---------|
| Multi-class subtyping | `multiclass` | single int (`"3"`) | cancer subtype |
| Binary tumour present/absent | `binary` | single int in `{0,1}` (`--num_classes 2`) | tumour detection |
| Multi-label | `multilabel` | comma-separated multi-hot (`"0,1,1,0"`) | concurrent biomarkers |

## Method

```
feats [B, N, D_in]  ->  project -> x [B, N, D]
assign[b, n, k] = softmax_k( -||x[b,n] - w_k||^2 )            # K+1 prototypes (K + background)
proto[b, :, k]  = sum_n assign[b,n,k] * x[b,n] / sum_n assign  # masked weighted mean over patches
scores[b, c, j] = classifier_j(proto[b, :, j])                # j over the K foreground prototypes
logits[b, c]    = mean_j scores[b, c, j]                      # slide-level prediction
```

This is the same negative-squared-distance assignment + per-prototype pooling + per-prototype
classifier used by PDiscoFormer, with the 2D pixel grid replaced by an unordered,
variable-length bag of patches plus a validity mask.

### Discovery priors

PDiscoFormer's geometric priors are re-expressed for patch bags:

- **Presence** (`--l_presence`) — every foreground prototype must respond strongly on some
  patch (max over patches/batch → 1). Bag-space analogue of the spatial presence loss.
- **Orthogonality** (`--l_orth`) — prototype feature vectors are decorrelated so they capture
  distinct patterns. Identical to PDiscoFormer.
- **Assignment entropy** (`--l_entropy`, off by default) — sharpens per-patch assignments.
- **Graph total variation** (`--l_tv`) — *spatial TV mapped into patch space*: a k-NN graph is
  built over patch slide-coordinates and neighbouring patches are encouraged to share a
  prototype, yielding spatially coherent regions (e.g. contiguous tumour areas).
- **Spatial concentration** (`--l_conc`, off by default) — *concentration mapped into patch
  space*: each prototype's assignment mass is encouraged to be spatially compact (low weighted
  coordinate variance) on the slide.

The two spatial priors require patch coordinates; they are skipped automatically when
coordinates are unavailable (`--no_coords`, or features without a `coords` field).

## Data format

A manifest is a JSON file listing slides:

```json
{
  "samples": [
    {"id": "slide_001", "label": "3",     "feat_path": "slide_001.h5"},
    {"id": "slide_002", "label": "0,1,1", "feat_path": "slide_002.pt"}
  ]
}
```

Feature files (located under `--feat_dir`) may be:
- `.pt` — a tensor `[N, D]`, or a dict with `features`/`feats` (and optional `coords` `[N, 2]`).
- `.h5` — a dataset `features` `[N, D]` (and optional `coords` `[N, 2]`). Keys are configurable
  via `--feat_key` / `--coords_key`.

Three loading modes are available via `--preload_mode`: `lazy` (default, read per-item),
`preload` (hold all bags in RAM), and `mmap` (cache to numpy memmaps under `--mmap_cache_dir`).

## Setup

```bash
pip install -r requirements.txt
```

## Training

Multi-class subtyping:
```bash
python train_pdmil.py \
  --train_manifest train.json --test_manifest val.json --feat_dir /data/feats \
  --task_type multiclass --num_classes 5 --input_dim 1024 \
  --num_prototypes 8 --gumbel_softmax --modulation_type layer_norm \
  --l_tv 1.0 --l_presence 1.0 --l_orth 1.0 --balanced_sampling
```

Binary tumour detection:
```bash
python train_pdmil.py ... --task_type binary --num_classes 2
```

Multi-label:
```bash
python train_pdmil.py ... --task_type multilabel --num_classes 12
```

Evaluation only (from a snapshot):
```bash
python train_pdmil.py ... --eval_only --resume checkpoints/snapshot_best.pt
```

Run `python train_pdmil.py --help` for the full set of options.

## Repository layout

```
pd_mil/
  config.py            # CLI argument parser
  data/                # WSI bag dataset, padded/masked collate, label-balanced sampler
  models/              # PDMIL model + building blocks
  losses/              # task losses, discovery regularizers, patch-space spatial priors
  engine/              # training / evaluation loop
  metrics.py           # task-aware metric tracking (acc / AUROC / F1)
train_pdmil.py         # entrypoint
```

## Acknowledgement

PD-MIL builds directly on **PDiscoFormer** (Aniraj et al., *Relaxing Part Discovery Constraints
with Vision Transformers*, ECCV 2024).
```
@inproceedings{aniraj2024pdiscoformer,
  title={PDiscoFormer: Relaxing Part Discovery Constraints with Vision Transformers},
  author={Aniraj, Ananthu and Dantas, Cassio F and Ienco, Dino and Marcos, Diego},
  booktitle={European Conference on Computer Vision},
  pages={256--272}, year={2024}, organization={Springer}
}
```
