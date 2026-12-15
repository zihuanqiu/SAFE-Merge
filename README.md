<div align='center'>

# SAFE-Merge: Data-Free Continual Model Merging with General Knowledge Preservation

</div>

This repository contains the PyTorch implementation of the paper:

[SAFE-Merge: Data-Free Continual Model Merging with General Knowledge Preservation (AAAI 2027)](https://arxiv.org/pdf/2608.01184)

## Overview

![SAFE-Merge scores the incoming update, recovers task information within the selected mask and adds the result to the previous model.](assets/overview.png)

SAFE-Merge incorporates fine-tuned models one at a time without access to training examples. It first selects entries of the incoming task vector that carry task information and pose little risk to pretrained knowledge. It then learns a low-rank correction within the same mask. Adding the masked update and correction to the previous model leaves all other weights unchanged and adds no inference cost.

This repository contains the SAFE-Merge vision experiments from **Table 1** and **Table S.5**. Test images are used for evaluation only. The release excludes baselines, language experiments, checkpoints and datasets.

## Setup

Use Python 3.10 in a fresh environment on a CUDA machine. Run from the repository root.

```bash
python -m pip install -r requirements.txt
bash tab1.sh all --check
```

The check resolves all nine Hydra configurations without loading models or datasets. The script uses the local FusionBench modules directly. No separate FusionBench installation is needed.

The model and dataset configurations under `config/` specify Hugging Face IDs for the pretrained model, task checkpoints and downstream test sets. Provide access to these resources or a populated cache via `HF_HOME`. Obtain the three held-out datasets separately and set `SAFE_DATA_ROOT` to the directory containing the following paths.

```text
ImageNet/val/<class>/
imagenet-r/<class>/
objectnet-1.0/images/
objectnet-1.0/mappings/
```

## Run experiments

Set the data root once, then select a backbone. Running without an argument defaults to ViT-B/32.

```bash
export SAFE_DATA_ROOT=/path/to/data
CUDA_VISIBLE_DEVICES=0 bash tab1.sh b32
CUDA_VISIBLE_DEVICES=0 bash tab1.sh b16
CUDA_VISIBLE_DEVICES=0 bash tab1.sh l14
```

To run all three backbones sequentially, use `bash tab1.sh all`. Each backbone uses ten task orders (seeds 42–51) for each of the three suites, for 90 runs in total.

| Paper | Backbone | TA8 keep ratio | TALL14 keep ratio | TALL20 keep ratio | Output root |
| --- | --- | ---: | ---: | ---: | --- |
| Table 1 | ViT-B/32 | 0.5 | 0.3 | 0.3 | `outputs/table1` |
| Table S.5 | ViT-B/16 | 0.7 | 0.5 | 0.5 | `outputs/b16` |
| Table S.5 | ViT-L/14 | 0.7 | 0.5 | 0.5 | `outputs/l14` |

Following Table S.4, each merge uses 50 Adam steps at learning rate 0.001. The scoring, recovery and task ranks are 128, 64 and 8. The task-loss weight is 0.8 and the regularization coefficient is 0.1.

- [Continual merging](fusion_bench/method/safe_merge/safe_merge.py)
- [Risk masking and low-rank recovery](fusion_bench/models/safe_recovery.py)
- [Hyperparameters](config/method/safe_merge/safe_merge.yaml)

## Results

Reports are written to `<output root>/<suite>/version_<seed>/`. The version number is the seed. Each `report_<step>.json` covers the tasks seen through that zero-based step. The three held-out scores are in `report_post.json`.

```bash
bash tab1.sh all --summary
```

The summary shows the number of complete orders and mean ± population standard deviation in percentage points. ACC averages final task accuracies. Gen. averages ImageNet, ImageNet-R and ObjectNet accuracy. H-score is their harmonic mean **per order**. BWT averages the change from acquisition to the last step over all but the last task.

An order must have all incremental reports with the expected growing task set and all three probe results. The summary skips incomplete orders. On restart, completed runs are skipped. Move any incomplete run directory aside to rerun its seed. Use a fresh output directory after changing the experiment settings.

## Citation

If you use SAFE-Merge in your research, please cite our paper.

```bibtex
@inproceedings{qiu2027safemerge,
  title     = {{SAFE-Merge}: Data-Free Continual Model Merging with General Knowledge Preservation},
  author    = {Qiu, Zihuan and Liao, Zhiyang and He, Chiyuan and Xu, Yi and
               Meng, Fanman and Xu, Linfeng and Wu, Qingbo and Li, Hongliang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://arxiv.org/abs/2608.01184}
}
```

## Acknowledgments

The implementation builds on [FusionBench](https://github.com/tanganke/fusion_bench) and [NUFILT](https://github.com/zihuanqiu/NUFILT). The upstream FusionBench license is preserved in [LICENSE](LICENSE).
