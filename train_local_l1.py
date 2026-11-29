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
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import torch

sys.path.insert(0, r"E:\dev\ml_proj")
from exp_hparam_opt import zeropower_via_newtonschulz5
from hnet_hierarchical import (
    HierarchicalHNetLM,
    apply_weight_programming,
    make_config,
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


class NorMuonAdamW(torch.optim.Optimizer):
    """Verified Opt v2: NorMuon (row EMA norm) + Cautious WD + AdamW (momentum set via schedule)."""

    def __init__(
        self,
        param_groups,
        lr: float = 6e-4,
        muon_lr: float = 0.025,
        weight_decay: float = 0.05,
        use_normuon: bool = True,
        use_cautious_wd: bool = True,
    ):
        defaults = dict(
            lr=lr,
            muon_lr=muon_lr,
            weight_decay=weight_decay,
            momentum=0.95,
            row_beta=0.95,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        super().__init__(param_groups, defaults)
        self.use_normuon = use_normuon
        self.use_cautious_wd = use_cautious_wd

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            use_muon = group.get("use_muon", False)
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if use_muon:
                    lr = group["muon_lr"]
                    mom = group["momentum"]
                    if "buf" not in state:
                        state["buf"] = torch.zeros_like(p)
                        if self.use_normuon:
                            state["row_v"] = torch.ones((p.size(0), 1), device=p.device, dtype=torch.float32)
                            state["n_steps"] = 0
                    buf = state["buf"]
                    buf.mul_(mom).add_(g)
                    u = zeropower_via_newtonschulz5(g + mom * buf)
                    if self.use_normuon:
                        state["n_steps"] += 1
                        rb = group["row_beta"]
                        row_e = u.float().pow(2).mean(dim=-1, keepdim=True)
                        if state["n_steps"] == 1:
                            state["row_v"].copy_(row_e.clamp_min(1e-8))
                        else:
                            state["row_v"].mul_(rb).add_(row_e, alpha=1.0 - rb)
                        rv = state["row_v"].clamp_min(1e-8)
                        row_scale = (rv.mean().sqrt() / rv.sqrt()).clamp(0.5, 2.0).to(u.dtype)
                        u = u * row_scale
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd > 0.0:
                        if self.use_cautious_wd:
                            p.addcmul_(p, (u * p >= 0).to(p.dtype), value=-lr * wd)
                        else:
                            p.mul_(1.0 - lr * wd)
                    p.add_(u, alpha=-lr * scale)
                else:
                    lr = group["lr"]
                    if "step" not in state:
                        state["step"] = 0
                        state["m"] = torch.zeros_like(p)
                        state["v"] = torch.zeros_like(p)
                    state["step"] += 1
                    b1, b2 = group["betas"]
                    state["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                    state["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m_hat = state["m"] / (1.0 - b1 ** state["step"])
                    v_hat = state["v"] / (1.0 - b2 ** state["step"])
                    u = m_hat / v_hat.sqrt().add_(group["eps"])
                    if wd > 0.0 and p.ndim >= 2:
                        if self.use_cautious_wd:
                            p.addcmul_(p, (u * p >= 0).to(p.dtype), value=-lr * wd)
                        else:
                            p.mul_(1.0 - lr * wd)
                    p.add_(u, alpha=-lr)
        return loss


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


def wsd_lr_mult(step: int, total_steps: int, warmup: int, decay_frac: float = 0.25) -> float:
    """1-based step WSD schedule: linear warmup -> 1.0 plateau -> cosine decay to 0.05."""
    if step <= warmup:
        return step / max(1, warmup)
    decay_start = max(warmup + 1, int(round(total_steps * (1.0 - decay_frac))))
    if step <= decay_start:
        return 1.0
    prog = (step - decay_start) / max(1, total_steps - decay_start)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))


def mom_warmup_val(step: int, warmup: int) -> float:
    return 0.85 + 0.10 * min(1.0, (step - 1) / max(1, warmup - 1))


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
        self._buf: List[int] = []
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

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        need = self.seq_len + 1
        xs, ys = [], []
        for _ in range(self.batch_size):
            while len(self._buf) < need:
                self._buf.extend(encode_utf8(self._next_text() + "\n", bos_id=self.bos_id))
            chunk = self._buf[:need]
            self._buf = self._buf[self.seq_len:]
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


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
    """Visualize where L1 router places chunk boundaries '|' on a sample sentence."""
    model.eval()
    ids = torch.tensor(encode_utf8(text, model.cfg.bos_id), dtype=torch.long, device=device).unsqueeze(0)
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        x = model.embed(ids)
        stage = model.body
        # Run L1 encoder + router to inspect actual boundaries
        from hnet_hierarchical import _run_gdn_stack
        h = _run_gdn_stack(x, stage.encoder, stage.enc_attnres, valid=valid)
        h = stage.enc_norm(h) * valid.unsqueeze(-1).to(h.dtype)
        _, b = stage.router(h, valid=valid, observed_ids=ids)
    b_list = b[0].cpu().tolist()
    id_list = ids[0].cpu().tolist()
    chunks: List[str] = []
    cur: List[int] = []
    for idx in range(1, len(id_list)):
        if b_list[idx] > 0.5 and cur:
            chunks.append(bytes(cur).decode("utf-8", errors="replace"))
            cur = []
        if 0 <= id_list[idx] <= 255:
            cur.append(id_list[idx])
    if cur:
        chunks.append(bytes(cur).decode("utf-8", errors="replace"))
    model.train()
    return "|".join(chunks)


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
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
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
            loss.backward()
            lm_acc += out["lm_loss"].item() / args.grad_accum
            sig_acc += out["sigreg_loss"].item() / args.grad_accum
            rat_acc += out["L1_ratio"].item() / args.grad_accum

        if bad_batch:
            skipped_nan += 1
            optimizer.zero_grad(set_to_none=True)
            print(f"[warn] step {step}: non-finite loss, skipped (total skipped={skipped_nan})", flush=True)
            continue

        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(gn):
            skipped_nan += 1
            optimizer.zero_grad(set_to_none=True)
            print(f"[warn] step {step}: non-finite grad_norm={gn}, skipped (total skipped={skipped_nan})", flush=True)
            continue

        optimizer.step()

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
