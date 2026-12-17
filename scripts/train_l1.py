"""
Overnight Local Level-1 Pre-alignment Training on RTX 2060 (6GB).

Model: L1_prealign_384 (17.46M params)
  - Embed + LM Head (d=384) + L1 Stage (d=384, 2+2L Stable GDN-2, Router r=0.25):
    100% shape-compatible with 2L_110M (384->1024) and 3L_150M_384 (384->768->1024)
    for direct progressive-growing weight transfer.
  - Lightweight temporary Center LM (d=384, GGGA) so L1 router learns real UTF-8
    multilingual chunking locally within 6GB VRAM.

Init:      Joint WP v7 (`apply_weight_programming(model, use_haar_v=True)`)
Optimizer: NorMuon + Momentum Warmup (0.85->0.95) + Cautious WD + WSD schedule
Data:      HuggingFace streaming `wikimedia/wikipedia` (ko / en / ja 1:1:1)
Cache/Out: Strictly on E: drive (`E:\AI-Assets\hf_cache`, `E:\dev\ml_proj\checkpoints\L1_prealign_384`)
"""

from __future__ import annotations

import os

# Protect C: drive BEFORE importing datasets / huggingface_hub
os.environ.setdefault("HF_HOME", r"E:\AI-Assets\hf_cache")
os.environ.setdefault("HF_DATASETS_CACHE", r"E:\AI-Assets\hf_cache\datasets")
os.environ.setdefault("HF_HUB_CACHE", r"E:\AI-Assets\hf_cache\hub")

import argparse
from array import array
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from hnets.model import (
    HierarchicalHNetLM,
    _run_gdn_stack,
    apply_weight_programming,
    inspect_hierarchical_chunks,
    make_config,
)
from hnets.optim import (
    NorMuonAdamW,
    amp_dtype_for,
    mom_warmup_val,
    wsd_lr_mult,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_utf8(text: str, bos_id: int = 256) -> List[int]:
    return [bos_id] + list(text.encode("utf-8"))


def decode_utf8(ids: List[int]) -> str:
    raw = bytes([i for i in ids if 0 <= i <= 255])
    return raw.decode("utf-8", errors="replace")


def build_optimizer(model: HierarchicalHNetLM, lr: float, muon_lr: float, wd: float) -> NorMuonAdamW:
    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_muon = (
            p.ndim == 2
            and not name.startswith("embed.")
            and not name.startswith("lm_head.")
            and "engram_prior" not in name
        )
        (muon_params if is_muon else adam_params).append(p)
    groups = [
        {"params": muon_params, "use_muon": True, "lr": lr, "muon_lr": muon_lr, "weight_decay": wd},
        {"params": adam_params, "use_muon": False, "lr": lr, "muon_lr": muon_lr, "weight_decay": wd},
    ]
    print(f"Optimizer=NorMuonAdamW | Muon 2D={len(muon_params)} / AdamW={len(adam_params)}")
    return NorMuonAdamW(groups, lr=lr, muon_lr=muon_lr, weight_decay=wd, use_normuon=True, use_cautious_wd=True)


class ResilientWikiByteStream:
    """1:1:1 Korean/English/Japanese Wikipedia UTF-8 byte stream with retry-on-network-error."""

    def __init__(
        self,
        seq_len: int,
        batch_size: int,
        bos_id: int = 256,
        seed: int = 42,
        skip_articles: int = 0,
    ):
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.bos_id = bos_id
        self.seed = seed
        self.skip_articles = skip_articles
        self.configs = ["20231101.ko", "20231101.en", "20231101.ja"]
        self._streams = [self._open_stream(c, seed + i) for i, c in enumerate(self.configs)]
        self._buf = self._token_buffer()
        self._buf_start = 0
        self._idx = 0

    def _open_stream(self, config: str, seed: int):
        from datasets import load_dataset
        ds = load_dataset("wikimedia/wikipedia", config, split="train", streaming=True)
        # Shuffle FIRST with fixed seed (deterministic stream order), THEN skip for strict 0% overlap
        ds = ds.shuffle(seed=seed, buffer_size=2000)
        if self.skip_articles > 0:
            ds = ds.skip(self.skip_articles)
        return iter(ds)

    def _next_text(self) -> str:
        for attempt in range(8):
            i = self._idx % len(self.configs)
            self._idx += 1
            cfg_name = self.configs[i]
            try:
                row = next(self._streams[i])
                txt = (row.get("text") or "").strip()
                if len(txt) >= 40:
                    return txt
            except StopIteration:
                self.seed += 17
                self._streams[i] = self._open_stream(cfg_name, self.seed + i)
            except Exception as exc:
                wait = min(30, 2 * (attempt + 1))
                print(f"[stream warn] {cfg_name} error ({type(exc).__name__}: {exc}) -> retry in {wait}s", flush=True)
                time.sleep(wait)
                try:
                    self.seed += 31
                    self._streams[i] = self._open_stream(cfg_name, self.seed + i)
                except Exception:
                    pass
        raise RuntimeError("Wikipedia streaming failed after 8 consecutive retries.")

    def _token_buffer(self, tokens=()):
        typecode = 'H' if 0 <= self.bos_id <= 65535 and all(0 <= t <= 65535 for t in tokens) else 'q'
        return array(typecode, tokens)

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        length = self.batch_size * self.seq_len
        dtype = np.uint16 if self._buf.typecode == 'H' else np.int64
        if len(self._buf) - self._buf_start < length + 1:
            self._buf = self._buf[self._buf_start:]
            self._buf_start = 0
            while len(self._buf) < length + 1:
                article = self._next_text().encode("utf-8")
                self._buf.append(self.bos_id)
                self._buf.frombytes(np.frombuffer(article, dtype=np.uint8).astype(dtype).tobytes())
                self._buf.append(10)
        tokens = np.frombuffer(self._buf, dtype=dtype, count=length + 1,
                               offset=self._buf_start * self._buf.itemsize)
        self._buf_start += length
        shape = (self.batch_size, self.seq_len)
        x = tokens[:-1].astype(np.int64).reshape(shape)
        y = tokens[1:].astype(np.int64).reshape(shape)
        return torch.from_numpy(x), torch.from_numpy(y)


EVAL_TEXTS = {
    "ko": (
        "대한민국의 수도 서울은 한강을 중심으로 오랜 역사와 현대적인 문화가 공존하는 도시이다. "
        "인공지능 언어 모델은 문맥을 이해하고 자연스러운 문장을 생성하기 위해 수많은 텍스트를 학습한다.\n"
    ),
    "en": (
        "Hierarchical language models compress raw UTF-8 byte streams into meaningful semantic chunks "
        "without relying on a fixed subword vocabulary, enabling balanced multilingual modeling.\n"
    ),
    "ja": (
        "日本語の文章はひらがな、カタカナ、漢字が混在しており、スペースによる分かち書きがないため、"
        "バイト列から自動的に単語や形態素の境界を見つける能力が重要になります。\n"
    ),
    "code": (
        "def cosine_decay(step: int, total: int, floor: float = 0.05) -> float:\n"
        "    prog = min(1.0, max(0.0, step / max(1, total)))\n"
        "    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))\n"
    ),
}


@torch.no_grad()
def evaluate_multilingual(
    model: HierarchicalHNetLM, device: torch.device, amp_dtype: torch.dtype
) -> Dict[str, float]:
    model.eval()
    res: Dict[str, float] = {}
    for lang, text in EVAL_TEXTS.items():
        ids = torch.tensor(encode_utf8(text, model.cfg.bos_id), dtype=torch.long, device=device)
        x = ids[:-1].unsqueeze(0)
        y = ids[1:].unsqueeze(0)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = model(x, y)
        res[lang] = float(out["lm_loss"].item())
        res[f"{lang}_r"] = float(out["L1_ratio"].item())
    res["mean"] = sum(res[k] for k in EVAL_TEXTS) / len(EVAL_TEXTS)
    model.train()
    return res


@torch.no_grad()
def preview_l1_chunks(model: HierarchicalHNetLM, text: str, device: torch.device, amp_dtype: torch.dtype) -> str:
    """Visualize dynamic chunk boundaries per level (single line for L1-only, separate L1/L2/L3 lines for multi-level)."""
    res = inspect_hierarchical_chunks(model, text, device=device, amp_dtype=amp_dtype)
    levels = res["levels"]
    if len(levels) <= 1:
        return str(levels[0]["text"]) if levels else text
    return "\n  " + "\n  ".join(str(res["formatted"]).splitlines())


def save_checkpoint_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--amp", choices=("auto", "bf16", "fp16"), default="auto")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--muon-lr", type=float, default=0.025)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--out-dir", type=str, default=r"E:\dev\ml_proj\checkpoints\L1_prealign_384")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = amp_dtype_for(args.amp, device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16), init_scale=256.0)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name(0)} | AMP: {amp_dtype}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "train_log.jsonl"

    cfg = make_config(
        name="L1_prealign_384",
        level_dims=[384, 384],
        stage_layers=[2],
        target_ratios=[0.25],
        center_pattern="GGGA",
        center_v_mode="vblend",
        center_attn_gate="elem",
        center_depth_mode="attnres",
        center_use_lattice=True,
        lattice_dim=64,
        head_dim=64,
        sigreg_num_slices=64,
    )
    cfg.use_grad_checkpoint = args.grad_checkpoint
    model = HierarchicalHNetLM(cfg).to(device)
    print(model.describe(), flush=True)

    wp_info = apply_weight_programming(model, use_haar_v=True)
    print(
        f"[WP v7 적용 완료] reserved={wp_info['reserved_channels']}ch ({wp_info['reserved_pct']:.2f}%), "
        f"stages={wp_info['stages_programmed']}, GDN2={wp_info['gdn_blocks_programmed']}, "
        f"Attn={wp_info['attn_blocks_programmed']}",
        flush=True,
    )

    optimizer = build_optimizer(model, lr=args.lr, muon_lr=args.muon_lr, wd=args.wd)

    start_step = 0
    best_eval = float("inf")
    latest_path = out_dir / "latest.pt"
    if args.resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler.is_enabled() and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"])
        best_eval = float(ckpt.get("best_eval", float("inf")))
        print(f"[Resumed] from {latest_path} @ step {start_step} (best_eval={best_eval:.4f})", flush=True)

    print(
        f"Connecting to HuggingFace Wikipedia streaming (ko/en/ja 1:1:1) | HF_HOME={os.environ['HF_HOME']}",
        flush=True,
    )
    stream = ResilientWikiByteStream(seq_len=args.seq_len, batch_size=args.batch_size, bos_id=cfg.bos_id, seed=42 + start_step)

    bytes_per_step = args.seq_len * args.batch_size * args.grad_accum
    print(
        f"Training Plan: steps={start_step + 1}..{args.steps} | eff_batch={bytes_per_step:,} B/step | "
        f"total={args.steps * bytes_per_step / 1e6:.1f} MB UTF-8 | WSD warmup={args.warmup} decay=last 25%",
        flush=True,
    )

    t0 = time.perf_counter()
    skipped_nan = 0
    model.train()

    for step in range(start_step + 1, args.steps + 1):
        mult = wsd_lr_mult(step, args.steps, args.warmup, decay_frac=0.25)
        mom = mom_warmup_val(step, args.warmup)
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr * mult
            pg["muon_lr"] = args.muon_lr * mult
            if pg.get("use_muon", False):
                pg["momentum"] = mom

        optimizer.zero_grad(set_to_none=True)
        lm_acc, sig_acc, rat_acc = 0.0, 0.0, 0.0
        bad_batch = False

        for _ in range(args.grad_accum):
            x, y = stream.next_batch()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(x, y)
                loss = out["loss"] / args.grad_accum
            if not torch.isfinite(loss):
                bad_batch = True
                break
            scaler.scale(loss).backward()
            lm_acc += out["lm_loss"].item() / args.grad_accum
            sig_acc += out["sigreg_loss"].item() / args.grad_accum
            rat_acc += out["L1_ratio"].item() / args.grad_accum

        if bad_batch:
            skipped_nan += 1
            optimizer.zero_grad(set_to_none=True)
            print(f"[warn] step {step}: non-finite loss, skipped (total skipped={skipped_nan})", flush=True)
            continue

        scaler.unscale_(optimizer)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(gn):
            # Unscale recorded overflow; update once at this skipped optimizer boundary.
            scaler.update()
            skipped_nan += 1
            optimizer.zero_grad(set_to_none=True)
            print(f"[warn] step {step}: non-finite grad_norm={gn}, skipped (total skipped={skipped_nan})", flush=True)
            continue

        scaler.step(optimizer)
        scaler.update()

        if step == start_step + 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = time.perf_counter() - t0
            done = step - start_step
            sec_per_step = elapsed / max(1, done)
            eta_min = (args.steps - step) * sec_per_step / 60.0
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
            seen_mb = step * bytes_per_step / 1e6
            print(
                f"step {step:5d}/{args.steps} | lm={lm_acc:.4f} | sig={sig_acc:.4f} | L1_r={rat_acc:.3f} | "
                f"gn={gn:.2f} | lr_m={mult:.3f} | {seen_mb:.1f}MB | {sec_per_step:.2f}s/st | "
                f"VRAM={peak_mb:.0f}MB | ETA={eta_min:.0f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_multilingual(model, device, amp_dtype)
            print(
                f"  [Eval @ {step}] mean={ev['mean']:.4f} | ko={ev['ko']:.4f}(r={ev['ko_r']:.2f}) "
                f"en={ev['en']:.4f}(r={ev['en_r']:.2f}) ja={ev['ja']:.4f}(r={ev['ja_r']:.2f}) "
                f"code={ev['code']:.4f}(r={ev['code_r']:.2f})",
                flush=True,
            )
            print("  [L1 Chunks KO]", preview_l1_chunks(model, "대한민국의 수도 서울은 한강을 중심으로 발전했다.", device, amp_dtype), flush=True)
            print("  [L1 Chunks EN]", preview_l1_chunks(model, "Hierarchical models learn dynamic byte boundaries.", device, amp_dtype), flush=True)
            print("  [L1 Chunks JA]", preview_l1_chunks(model, "日本語の文章から単語の境界を自動的に見つける。", device, amp_dtype), flush=True)

            if not args.no_save:
                with log_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "train_lm": lm_acc, "L1_r": rat_acc, "eval": ev}, ensure_ascii=False) + "\n")
                if ev["mean"] < best_eval:
                    best_eval = ev["mean"]
                    save_checkpoint_atomic(
                        out_dir / "best.pt",
                        {"step": step, "preset": "L1_prealign_384", "best_eval": best_eval, "model": model.state_dict()},
                    )
                    print(f"  -> New BEST eval={best_eval:.4f} saved to {out_dir / 'best.pt'}", flush=True)

        if (not args.no_save) and (step % args.save_every == 0 or step == args.steps):
            payload = {
                "step": step,
                "preset": "L1_prealign_384",
                "best_eval": best_eval,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
            }
            save_checkpoint_atomic(latest_path, payload)
            # Keep periodic milestones every 2000 steps (lightweight: weights only)
            if step % 2000 == 0 or step == args.steps:
                save_checkpoint_atomic(
                    out_dir / f"step_{step:05d}.pt",
                    {"step": step, "preset": "L1_prealign_384", "best_eval": best_eval, "model": model.state_dict()},
                )
            print(f"  -> Saved latest checkpoint @ step {step}", flush=True)

    # Final generation showcase
    print("\n=== Final Generation Samples ===", flush=True)
    model.eval()
    for prompt in ("대한민국의 수도는 ", "Artificial intelligence ", "日本語の文章は"):
        ids = torch.tensor([encode_utf8(prompt, cfg.bos_id)], dtype=torch.long, device=device)
        gen = model.generate(ids, max_new_tokens=80, temperature=0.8)
        print(f"[Prompt] {prompt}\n[Output] {decode_utf8(gen[0].tolist())}\n", flush=True)


if __name__ == "__main__":
    main()
