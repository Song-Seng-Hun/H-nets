# H-nets — Hierarchical Byte-Level LM (H-Net × Stable GDN-2)

Pure-PyTorch **N-level hierarchical UTF-8 byte-level language model** (tokenizer-free, `vocab=258`) combining dynamic chunking (**H-Net**) with **Stable Gated DeltaNet-2 (GDN-2)**, **GQA Gated Attention**, **Weight Programming (WP v7)**, and **NorMuon + WSD** — designed to train cleanly even on a single **6GB consumer GPU** via progressive growing (`L1 → 2L → 3L`).

---

## Key Architecture Highlights

- **Tokenizer-Free Multilingual UTF-8 (`vocab=258`)**: Raw UTF-8 bytes (`0..255`) + `256=BOS` + `257=MASK/PAD`, with byte-level UTF-8 boundary guard, script-transition prior, and Engram router prior strictly attached to Level 0.
- **Recursive N-Level U-Net Builder (`hnet_hierarchical.py`)**:
  - **`2L_110M` (115.17M, 1st Target)**: `L1 (d=384, 2+2L GDN-2, r=0.25)` → `Center (d=1024, GGGA×2 = G6+A2)`.
  - **`3L_150M_384` (150.49M, 3-Level Target)**: `L1 (384, r=1/4)` → `L2 (768, r=1/3)` → `L3 Center (1024, GGGA×2)`.
- **Verified Core Primitives**:
  - **Stable GDN-2**: Symmetric erasure, low-rank 3-gates (`decay`/`erase`/`write`), FP32 WY fixed-anchor island, Falcon `high_half` key shift on L1 encoder.
  - **Central Hybrid LM (`GGGA×2`)**: GQA `CausalAttnBlock` with `v_mode="vblend"`, `gate_mode="elem"` (Gated Attention), Q-Conv, QK-Norm, KV Sinks, **Center-only** `HorizontalLatticeStream` (`d=64`, Continuous-Time Liquid $\Delta t$ via causal `byte_pos`), and `DepthAttnRes` (D4) / `LDM` memory switch.
  - **Joint Weight Programming (`WP v7`)**: 100% plastic (0 frozen params) byte/Haar anchors + row-energy-preserving orthogonalization across all `rows <= cols` projections.
  - **Optimizer & Schedule**: Pure-PyTorch **`NorMuon + Momentum Warmup (0.85→0.95) + Cautious Weight Decay + WSD`** (with `cosine` toggle and FP16 `GradScaler` support).

---

## Current Training Status (2026-11-29, Local RTX 2060 6GB)

| Stage | Model | Steps | Data Seen | Best Held-out Eval (`mean`) | Peak VRAM | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Stage 1 (L1 Pre-align) | `L1_prealign_384` (17.46M) | 6,000 / 6,000 | 49.2 MB (`ko/en/ja` Wiki) | `2.0614` (`ko 1.49 / en 2.23 / ja 1.27 / code 3.26`) | 2.02 GB | Completed |
| Stage 2 (Progressive 2L) | `2L_110M` (115.17M) | 2,425 / 5,000 | +19.9 MB (unseen Wiki) | **`1.9646`** (@ step 2,250, WSD plateau) | 5.48 GB | Running |

### Live Multilingual Generation Samples + L1 Chunk Boundaries (`2L_110M` @ step 2,250, `temp=0.8`, tokenizer-free)
> `|` marks dynamic L1 chunk boundaries chosen by the router (target `r = 0.25`). Trailing `` on JA is simply the 56-byte generation length cutoff.

- **Korean (`23 chunks / 82 B = 0.28`)**
  - Text: `대한민국의 수도는 단싱 보직 가수가 검찰적으로 영쓰한 부무`
  - Chunks: `대|한|민|국|의 |수|도|는 |단|싱 |보|직 |가|수|가 |검찰|적|으로 |영|쓰|한 |부|무`
- **English (`16 chunks / 80 B = 0.20`)**
  - Text: `Artificial intelligence and Local Addieral Southern Endristment Scient Min-comme`
  - Chunks: `Ar|ti|ficial in|telligence an|d Local |Addieral |Sou|thern |En|dris|tmen|t |Scien|t |Min|-comme`
- **Japanese (`20 chunks / 78 B = 0.26`)**
  - Text: `日本語の文章は多い。なお、ノープマの弟は京阪に戦い`
  - Chunks: `日本語|の|文章|は|多|い|。|な|お、|ノ|ー|プ|マ|の|弟|は|京阪|に|戦|い`

---

## Repository Structure

| File | Purpose |
| :--- | :--- |
| `hnet_hierarchical.py` | Recursive N-level model builder, `PRESETS`, `WP v7`, progressive checkpoint expansion, and built-in self-tests (`--test`) |
| `02_hnet_hierarchical_train.ipynb` | All-in-one Colab / local progressive training notebook (hash-split streaming, WSD/SLW, FP16 `GradScaler`, W&B + chunk logging, WSM Soup) |
| `train_local_l1.py` | Local 6GB GPU Level-1 pre-alignment (`L1_prealign_384`, 17.46M) on 1:1:1 `ko/en/ja` Wikipedia streaming |
| `train_local_l2.py` | Local 6GB GPU progressive growing (`2L_110M`, 115.17M) transferring trained L1 outer weights + WP v7 center init |
| `merge_checkpoints.py` | WSM / Model Soup checkpoint weight averaging utility |
| `IDEA_BACKLOG.md` | Next-round architecture, optimization, and inference cache roadmap |

---

## Quick Start

### 1. Run Built-In Verification Suite
```bash
python hnet_hierarchical.py --test
```

### 2. Local Progressive Training (6GB GPU)
```bash
# Stage 1: Level-1 pre-alignment (17.46M, ~2.0 GB VRAM)
python -u train_local_l1.py --steps 6000 --warmup 200

# Stage 2: Progressive expansion to 2L_110M (115.17M, ~4.7 GB VRAM)
python -u train_local_l2.py --steps 5000 --warmup 200 --skip-articles 10000
```

### 3. Colab / Full 2L→3L Training
Open `02_hnet_hierarchical_train.ipynb` on Colab (T4 / L4 / A100), set `PRESET = "2L_110M"` (or `"3L_150M_384"` with `INIT_FROM_CKPT`), `DATA_SOURCE = "wiki_ko_en_ja"`, and run all cells.

### 4. WSM / Model Soup Averaging
```bash
python merge_checkpoints.py --inputs ckpt_a.pt ckpt_b.pt --output merged_soup.pt
```

---

## Notes
- Weights (`*.pt`), datasets, caches, and logs are excluded via `.gitignore`.
- No external custom CUDA/Triton kernels are required — runs in standard PyTorch 2.x.
