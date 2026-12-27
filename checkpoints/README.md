# Trained Fusion Gate Checkpoints (`.pt`)

This directory stores the **23 trained PyTorch gate checkpoints** (total ~181 KB, verified byte-for-byte via SHA-256 against `archive/full-research-history`) directly on `main` for inspection and reproducibility.

## 1. Original QPAF vs. QARF on ViDoSeek (`vidoseek_original/`, Report Table 4.1 & Fig. 4.1)

PyTorch checkpoint dict (`format: "qpaf-m24-checkpoint-v1"`, keys: `method`, `feature_names`, `epoch`, `model_state` with `gate.weight` `[3, 13]` and `gate.bias` `[3]` = **42 parameters**).

| File | Method | Seed | Selected Epoch | Dev-171 nDCG@10 | SHA-256 (prefix) |
|---|---|---:|---:|---:|---|
| `vidoseek_original/qpaf_seed20260820_best.pt` | Original QPAF | `20260820` | 19 | `0.8663` | `e4b00ab49e18` |
| `vidoseek_original/qpaf_seed20260821_best.pt` | Original QPAF | `20260821` | 9 | `0.8663` | `6a379d5eea7f` |
| `vidoseek_original/qpaf_seed20260822_best.pt` | Original QPAF | `20260822` | 20 | `0.8679` | `6017e3f186dc` |
| `vidoseek_original/qarf_seed20260820_best.pt` | Original QARF | `20260820` | 1 | `0.7521` | `e44ac1a4f388` |
| `vidoseek_original/qarf_seed20260821_best.pt` | Original QARF | `20260821` | 1 | `0.7410` | `3924f3ef2040` |
| `vidoseek_original/qarf_seed20260822_best.pt` | Original QARF | `20260822` | 1 | `0.7511` | `33d8c3f279b7` |

## 2. ViDoSeek Feature-Group Ablation (`vidoseek_ablation/`, Report Table 4.1)

| File | Roster ID | Omitted Feature Group | Selected Epoch | SHA-256 (prefix) |
|---|---|---|---:|---|
| `vidoseek_ablation/r6_00_full_13_features_best.pt` | `R6-00` | None (control, all 13 features) | 19 | `ce733bca6aab` |
| `vidoseek_ablation/r6_01_no_rank_best.pt` | `R6-01` | Reciprocal ranks (`rr_*`) | 19 | `7e606e491399` |
| `vidoseek_ablation/r6_02_no_gap_best.pt` | `R6-02` | Top-2 margins (`gap_*`) | 11 | `95fce8b25753` |
| `vidoseek_ablation/r6_03_no_disagreement_best.pt` | `R6-03` | Pairwise disagreements | 7 | `01f90a4ae362` |
| `vidoseek_ablation/r6_04_no_query_length_best.pt` | `R6-04` | `query_length` | 19 | `19d63903074a` |

## 3. Static-Anchored QPAF-SA-v2 & QARF-SA-v2 on ViMDoc (`vimdoc_qpaf_sa_v2/`, Report §4.3.3)

PyTorch `state_dict` (`log_tau`, `log_anchor` for static anchor `[0.1, 0.2, 0.7]`, `delta.weight`, `delta.bias`), matching `AnchoredFusionGate.to_torch_module()` in `src/qpaf/fusion.py`.

| File | Method | Seed | Selected Epoch | Val-400 nDCG@10 | SHA-256 (prefix) |
|---|---|---:|---:|---:|---|
| `vimdoc_qpaf_sa_v2/qpaf_sa_v2_seed20260820.pt` | QPAF-SA-v2 | `20260820` | 19 | `0.9624` | `7b9ee5c6ee1f` |
| `vimdoc_qpaf_sa_v2/qpaf_sa_v2_seed20260821.pt` | QPAF-SA-v2 | `20260821` | 16 | `0.9619` | `511940809f5d` |
| `vimdoc_qpaf_sa_v2/qpaf_sa_v2_seed20260822.pt` | QPAF-SA-v2 | `20260822` | 17 | `0.9623` | `d80bba262231` |
| `vimdoc_qpaf_sa_v2/qarf_sa_v2_seed20260820.pt` | QARF-SA-v2 | `20260820` | 16 | `0.9610` | `fa7be54d9c48` |
| `vimdoc_qpaf_sa_v2/qarf_sa_v2_seed20260821.pt` | QARF-SA-v2 | `20260821` | 13 | `0.9604` | `1a31b0cb7fee` |
| `vimdoc_qpaf_sa_v2/qarf_sa_v2_seed20260822.pt` | QARF-SA-v2 | `20260822` | 15 | `0.9604` | `cd6e81d62f31` |

## 4. Post-Hoc Cosine-LR + Weight-Averaged QPAF-SA-R1 (`vimdoc_qpaf_sa_r1/`)

| File | Method | Seed | Notes | SHA-256 (prefix) |
|---|---|---:|---|---|
| `vimdoc_qpaf_sa_r1/qpaf_sa_r1_seed20260820_averaged.pt` | QPAF-SA-R1 | `20260820` | Mean of epochs 20–40 | `43fe64d9a1fb` |
| `vimdoc_qpaf_sa_r1/qpaf_sa_r1_seed20260821_averaged.pt` | QPAF-SA-R1 | `20260821` | Mean of epochs 20–40 | `85129aa77af8` |
| `vimdoc_qpaf_sa_r1/qpaf_sa_r1_seed20260822_averaged.pt` | QPAF-SA-R1 | `20260822` | Mean of epochs 20–40 | `9f45c6c9702b` |
| `vimdoc_qpaf_sa_r1/qarf_sa_r1_seed20260820_averaged.pt` | QARF-SA-R1 | `20260820` | Mean of epochs 20–40 | `f25420a8196a` |
| `vimdoc_qpaf_sa_r1/qarf_sa_r1_seed20260821_averaged.pt` | QARF-SA-R1 | `20260821` | Mean of epochs 20–40 | `a5fe06344fd1` |
| `vimdoc_qpaf_sa_r1/qarf_sa_r1_seed20260822_averaged.pt` | QARF-SA-R1 | `20260822` | Mean of epochs 20–40 | `492d32be0de4` |

## Quick Inspection in Python

```python
import torch

ckpt = torch.load("checkpoints/vidoseek_original/qpaf_seed20260822_best.pt", map_location="cpu", weights_only=False)
print(ckpt["method"], ckpt["epoch"], ckpt["model_state"]["gate.weight"].shape)

sa_state = torch.load("checkpoints/vimdoc_qpaf_sa_v2/qpaf_sa_v2_seed20260820.pt", map_location="cpu", weights_only=True)
print(list(sa_state.keys()), sa_state["delta.weight"].shape)
```

> **Note on large pretrained backbones:** Multi-gigabyte backbone checkpoints (`BAAI/bge-m3`, `vidore/colqwen2.5-v0.2`, `BAAI/bge-reranker-v2-m3`, `Qwen/Qwen3-Reranker-4B`) are downloaded from HuggingFace via the model IDs pinned in `experiments/modal/stage1_extract.py` and `src/qpaf/rerank.py` (`RERANKER_SPECS`). Intermediate `last.pt` snapshots remain preserved under tag `archive/full-research-history`.
