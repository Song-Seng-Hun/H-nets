"""
Local Level-2 Progressive-Growing Training: 2L_110M (384 -> 1024, 115.17M) on RTX 2060 (6GB).

Progressive transfer from L1_prealign_384/best.pt:
  1. Build full 2L_110M (L1 d=384 2+2L GDN-2 r=0.25 + Center d=1024 GGGA*2, 115.17M).
  2. Apply Joint WP v7 (`apply_weight_programming(model, use_haar_v=True)`) to the entire
     model so the new 1024-dim Center LM + up/down projections start with WP v7.
  3. Copy all 140 shape-matching outer L1 weights (embed, lm_head, L1 encoder/router/
     dechunk/skip/decoder/attnres) from `L1_prealign_384/best.pt`.
  4. Train with differential LR (`outer_lr_mult=0.25` on L1, `1.0` on Center 1024) using
     verified NorMuon + MomWU (0.85->0.95) + Cautious WD + WSD schedule on 1:1:1
     Korean/English/Japanese Wikipedia streaming.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HOME", r"E:\AI-Assets\hf_cache")
os.environ.setdefault("HF_DATASETS_CACHE", r"E:\AI-Assets\hf_cache\datasets")
os.environ.setdefault("HF_HUB_CACHE", r"E:\AI-Assets\hf_cache\hub")

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from hnets.model import (
    HierarchicalHNetLM,
    PRESETS,
    apply_weight_programming,
)
from hnets.optim import (
    NorMuonAdamW,
    amp_dtype_for,
    mom_warmup_val,
    wsd_lr_mult,
)
from scripts.train_l1 import (
    ResilientWikiByteStream,
    decode_utf8,
    encode_utf8,
    evaluate_multilingual,
    preview_l1_chunks,
    save_checkpoint_atomic,
    set_seed,
)


def build_diff_optimizer(
    model: HierarchicalHNetLM,
    lr: float,
    muon_lr: float,
    wd: float,
    outer_lr_mult: float,
) -> NorMuonAdamW:
    groups = {"muon_in": [], "muon_out": [], "adam_in": [], "adam_out": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_outer = (
            name.startswith("embed.")
            or name.startswith("lm_head.")
            or (name.startswith("body.") and not name.startswith("body.inner."))
        )
        is_muon = (
            p.ndim == 2
            and not name.startswith("embed.")
            and not name.startswith("lm_head.")
            and "engram_prior" not in name
        )
        key = ("muon_" if is_muon else "adam_") + ("out" if is_outer else "in")
        groups[key].append(p)

    param_groups = []
    for k, plist in groups.items():
        if not plist:
            continue
        param_groups.append({
            "params": plist,
            "use_muon": k.startswith("muon_"),
            "lr_mult": outer_lr_mult if k.endswith("_out") else 1.0,
            "lr": lr,
            "muon_lr": muon_lr,
            "weight_decay": wd,
        })
    n_m = len(groups["muon_in"]) + len(groups["muon_out"])
    n_a = len(groups["adam_in"]) + len(groups["adam_out"])
    print(f"Optimizer=NorMuonAdamW | Muon 2D={n_m} / AdamW={n_a} | outer_lr_mult={outer_lr_mult}", flush=True)
    return NorMuonAdamW(param_groups, lr=lr, muon_lr=muon_lr, weight_decay=wd, use_normuon=True, use_cautious_wd=True)


@torch.no_grad()
def load_l1_outer_weights(model: HierarchicalHNetLM, ckpt_path: Path, device: torch.device) -> Dict[str, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    dst_sd = model.state_dict()
    loaded, skipped = 0, 0
    for k, v in src_sd.items():
        if k.startswith("body.inner."):
            skipped += 1
            continue
        if k in dst_sd and dst_sd[k].shape == v.shape:
            dst_sd[k].copy_(v.to(device, dtype=dst_sd[k].dtype))
            loaded += 1
        else:
            skipped += 1
    return {"loaded": loaded, "skipped": skipped, "src_step": int(ckpt.get("step", -1))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", type=str, default="2L_110M")
    ap.add_argument("--l1-ckpt", type=str, default=r"E:\dev\ml_proj\checkpoints\L1_prealign_384\best.pt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--amp", choices=("auto", "bf16", "fp16"), default="auto")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--outer-lr-mult", type=float, default=0.25)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--out-dir", type=str, default=r"E:\dev\ml_proj\checkpoints\2L_110M_local")
    ap.add_argument("--skip-articles", type=int, default=10000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    set_seed(1024)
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

    cfg = copy.deepcopy(PRESETS[args.preset])
    cfg.sigreg_num_slices = 64
    cfg.use_grad_checkpoint = args.grad_checkpoint
    model = HierarchicalHNetLM(cfg).to(device)
    print(model.describe(), flush=True)

    # Step 1: WP v7 initialization for the entire 2L_110M model (including brand-new 1024 Center LM)
    wp_info = apply_weight_programming(model, use_haar_v=True)
    print(
        f"[WP v7 적용 완료] reserved={wp_info['reserved_channels']}ch ({wp_info['reserved_pct']:.2f}%), "
        f"stages={wp_info['stages_programmed']}, GDN2={wp_info['gdn_blocks_programmed']}, "
        f"Attn={wp_info['attn_blocks_programmed']}",
        flush=True,
    )

    optimizer = build_diff_optimizer(
        model, lr=args.lr, muon_lr=args.muon_lr, wd=args.wd, outer_lr_mult=args.outer_lr_mult
    )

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
    else:
        l1_path = Path(args.l1_ckpt)
        if not l1_path.exists():
            raise FileNotFoundError(f"L1 checkpoint not found: {l1_path}")
        rep = load_l1_outer_weights(model, l1_path, device)
        print(
            f"[L1 점진 이식 완료] from {l1_path.name} (step {rep['src_step']}) | "
            f"loaded={rep['loaded']} tensors, new_center_wp7={rep['skipped']}",
            flush=True,
        )

    # Exact same base seed=42 as L1, with skip_articles AFTER shuffle -> strict 0% overlap
    stream = ResilientWikiByteStream(
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        bos_id=cfg.bos_id,
        seed=42,
        skip_articles=args.skip_articles,
    )
    print(f"[Data Stream] fixed seed=42 (same order as L1) -> skip({args.skip_articles}) per language", flush=True)
    bytes_per_step = args.seq_len * args.batch_size * args.grad_accum
    print(
        f"Training Plan ({args.preset}): steps={start_step + 1}..{args.steps} | "
        f"eff_batch={bytes_per_step:,} B/step | total={args.steps * bytes_per_step / 1e6:.1f} MB UTF-8 | "
        f"WSD warmup={args.warmup} decay=last 25%",
        flush=True,
    )

    t0 = time.perf_counter()
    skipped_nan = 0
    model.train()

    for step in range(start_step + 1, args.steps + 1):
        mult = wsd_lr_mult(step, args.steps, args.warmup, decay_frac=0.25)
        mom = mom_warmup_val(step, args.warmup)
        for pg in optimizer.param_groups:
            lm = pg.get("lr_mult", 1.0)
            pg["lr"] = args.lr * mult * lm
            pg["muon_lr"] = args.muon_lr * mult * lm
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
            print(f"[warn] step {step}: non-finite loss, skipped (total={skipped_nan})", flush=True)
            continue

        scaler.unscale_(optimizer)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(gn):
            # Unscale recorded overflow; update once at this skipped optimizer boundary.
            scaler.update()
            skipped_nan += 1
            optimizer.zero_grad(set_to_none=True)
            print(f"[warn] step {step}: non-finite grad_norm={gn}, skipped (total={skipped_nan})", flush=True)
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
                        {"step": step, "preset": args.preset, "best_eval": best_eval, "model": model.state_dict()},
                    )
                    print(f"  -> New BEST eval={best_eval:.4f} saved to {out_dir / 'best.pt'}", flush=True)

        if (not args.no_save) and (step % args.save_every == 0 or step == args.steps):
            payload = {
                "step": step,
                "preset": args.preset,
                "best_eval": best_eval,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
            }
            save_checkpoint_atomic(latest_path, payload)
            if step % 1000 == 0 or step == args.steps:
                save_checkpoint_atomic(
                    out_dir / f"step_{step:05d}.pt",
                    {"step": step, "preset": args.preset, "best_eval": best_eval, "model": model.state_dict()},
                )
            print(f"  -> Saved latest checkpoint @ step {step}", flush=True)

    print("\n=== Final Generation Samples (2L_110M) ===", flush=True)
    model.eval()
    for prompt in ("대한민국의 수도는 ", "Artificial intelligence ", "日本語の文章は"):
        ids = torch.tensor([encode_utf8(prompt, cfg.bos_id)], dtype=torch.long, device=device)
        gen = model.generate(ids, max_new_tokens=96, temperature=0.8)
        print(f"[Prompt] {prompt}\n[Output] {decode_utf8(gen[0].tolist())}\n", flush=True)


if __name__ == "__main__":
    main()
