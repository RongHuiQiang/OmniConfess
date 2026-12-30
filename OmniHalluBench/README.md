# OmniGroundBench

Annotations are in `OmniHalluBench/<dataset>/annotations/<dataset>.json`.
Obtain media from the original sources under their licenses and place files in
`OmniHalluBench/<dataset>/media/`. Run from the repository root.

```bash
python scripts/download_media.py --dataset all
```

Replace `all` with a dataset name such as `haloquest` for individual instructions.
For a separate [Hugging Face](https://huggingface.co/datasets/Eric1231/OmniGroundBench) copy, use
`hf download Eric1231/OmniGroundBench --repo-type dataset --local-dir ../OmniGroundBench`.

PubMedQA retains the original `label` for every item. The eight `maybe` items also carry
an `evaluation_label` for binary scoring (five `yes` and three `no`).

| Dataset | Samples | Paper | Source | License |
|---|---:|---|---|---|
| PhD | 906 | [Liu et al., CVPR 2025](https://arxiv.org/abs/2403.11116) | [Hugging Face](https://huggingface.co/datasets/AIMClab-RUC/PhD) | See dataset and image terms |
| CMM | 721 | [NeurIPS 2025](https://arxiv.org/abs/2410.12787) | [GitHub](https://github.com/DAMO-NLP-SG/CMM) | See repo |
| PubMedQA | 468 | [EMNLP 2019](https://arxiv.org/abs/1909.06146) | [GitHub](https://github.com/pubmedqa/pubmedqa) | Public domain (PubMed) |
| RAGTruth | 435 | [ACL 2024](https://arxiv.org/abs/2401.00396) | [GitHub](https://github.com/ParticleMedia/RAGTruth) | Not specified |
| HaloQuest | 365 | [ECCV 2024](https://arxiv.org/abs/2407.15680) | [GitHub](https://github.com/google/haloquest) | CC BY 4.0 |
| AVHBench | 645 | [ICLR 2025](https://arxiv.org/abs/2410.18325) | [GitHub](https://github.com/kaist-ami/AVHBench) | See repo |
