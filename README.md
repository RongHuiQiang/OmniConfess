# OmniConfess

[![arXiv](https://img.shields.io/badge/arXiv-2610.02999-b31b1b.svg)](https://arxiv.org/abs/2610.02999)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-OmniGroundBench-yellow)](https://huggingface.co/datasets/Eric1231/OmniGroundBench)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**[OmniConfess: Eliciting Token Confessions to Mitigate Omni-Modal Hallucination](https://arxiv.org/abs/2610.02999)**  
Huiqiang Rong, Haoran Luo, Hui Feng, Zhonghong Ou, Kaiwen Xue, Guoxin Zhang, Yifan Zhu  
*arXiv, 2026*

## Overview

OmniConfess checks how each prediction changes when evidence is removed. It uses these changes to correct binary judgments and revise selected spans in generated answers without additional training.

<div align="center">
  <img src="./figs/figure4.png" width="90%"/>
</div>

## Dataset

[OmniGroundBench](https://huggingface.co/datasets/Eric1231/OmniGroundBench) contains **3,540 examples** across text, image, audio and video. The [dataset guide](OmniHalluBench/README.md) lists the six sources and media paths. Annotations are included.

## Quick Start

Run from the repository root. The second command prints media setup instructions.

```bash
pip install -r requirements.txt
python scripts/download_media.py --dataset all
```

The default model is Qwen2.5-Omni-7B. Set `MMHALU_MODEL_ROOT` to the parent directory of a local checkpoint.

```bash
python run_confess.py phd
python run_confess.py cmm
python run_confess.py pubmedqa
python run_confess.py ragtruth
python run_confess.py haloquest
python run_confess.py avhbench
```

Add `--dry_run` for up to three examples per shard. Predictions go to `outputs/omniconfess_<dataset>/`.

## Evaluation

See the [evaluation guide](evaluation/README.md) for Yes-F1, Idx, Token-F1, GAVIE-Acc, localization and threshold replay.

## Citation

```bibtex
@misc{rong2026omniconfess,
  title         = {OmniConfess: Eliciting Token Confessions to Mitigate Omni-Modal Hallucination},
  author        = {Huiqiang Rong and Haoran Luo and Hui Feng and Zhonghong Ou and Kaiwen Xue and Guoxin Zhang and Yifan Zhu},
  year          = {2026},
  eprint        = {2610.02999},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.02999}
}
```
