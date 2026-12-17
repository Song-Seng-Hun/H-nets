"""Two-phase Qwen3.5-center continuation. Frozen recipe; explicit resumable stream."""
from __future__ import annotations
import os
os.environ.setdefault("HF_HOME", r"E:\AI-Assets\hf_cache")
os.environ.setdefault("HF_DATASETS_CACHE", r"E:\AI-Assets\hf_cache\datasets")
os.environ.setdefault("HF_HUB_CACHE", r"E:\AI-Assets\hf_cache\hub")
import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hnets.model import HierarchicalHNetLM, PRESETS, apply_weight_programming
from hnets.qwen35_center import Qwen35CenterConfig, load_qwen35_center_from_safetensors
from hnets.optim import NorMuonAdamW, amp_dtype_for, mom_warmup_val, wsd_lr_mult
from scripts.train_l1 import ResilientWikiByteStream, evaluate_multilingual, preview_l1_chunks, save_checkpoint_atomic, set_seed, encode_utf8, decode_utf8
from scripts.train_l2 import load_l1_outer_weights


class CheckpointWikiStream(ResilientWikiByteStream):
    """Same shuffle/skip recipe; reopen at consumed rows, never reseed on I/O retry."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rows = [0] * len(self.configs)
        self.epochs = [0] * len(self.configs)
        self.batches = 0

    def _reopen(self, i):
        from datasets import load_dataset
        ds = load_dataset("wikimedia/wikipedia", self.configs[i], split="train", streaming=True)
        ds = ds.shuffle(seed=self.seed + i + 100003 * self.epochs[i], buffer_size=2000)
        return iter(ds.skip(self.skip_articles + self.rows[i]))

    def _next_text(self):
        for attempt in range(8):
            i = self._idx % len(self.configs)
            try:
                row = next(self._streams[i])
            except StopIteration:
                self.epochs[i] += 1
                self.rows[i] = 0
                self._streams[i] = self._reopen(i)
                continue
            except Exception as exc:
                print(f"STREAM_RETRY language={self.configs[i]} rows={self.rows[i]} error={exc!r}", flush=True)
                if attempt == 7:
                    raise RuntimeError("Stream unavailable; stopped without reseeding") from exc
                time.sleep(min(10, 2 * (attempt + 1)))
                self._streams[i] = self._reopen(i)
                continue
            self.rows[i] += 1
            self._idx += 1
            text = (row.get("text") or "").strip()
            if len(text) >= 40:
                return text
        raise RuntimeError("No usable article in 8 rows/retries")

    def next_batch(self):
        result = super().next_batch()
        self.batches += 1
        return result

    def state_dict(self):
        return dict(rows=self.rows.copy(), epochs=self.epochs.copy(), buffer=self._buf[self._buf_start:].tolist(),
                    index=self._idx, batches=self.batches, seed=self.seed,
                    skip_articles=self.skip_articles, seq_len=self.seq_len, batch_size=self.batch_size,
                    configs=self.configs.copy())

    def load_state_dict(self, state):
        for key in ("seed", "skip_articles", "seq_len", "batch_size", "configs"):
            if state[key] != getattr(self, key):
                raise ValueError(f"Stream recipe mismatch: {key}")
        self.rows, self.epochs = state["rows"].copy(), state["epochs"].copy()
        self._buf, self._idx, self.batches = self._token_buffer(state["buffer"]), state["index"], state["batches"]
        self._buf_start = 0
        self._streams = [self._reopen(i) for i in range(len(self.configs))]


def build_model(args):
    cfg = copy.deepcopy(PRESETS["2L_110M"])
    cfg.use_grad_checkpoint = args.grad_checkpoint
    cfg.sigreg_num_slices = 64
    model = HierarchicalHNetLM(cfg)  # CPU WP must precede Qwen loading.
    apply_weight_programming(model, use_haar_v=True)
    transfer = load_l1_outer_weights(model, Path(args.l1_ckpt), torch.device("cpu"))
    if transfer["loaded"] != 137:
        raise RuntimeError(f"Unexpected L1 transfer: {transfer}")
    model.body.inner = None
    gc.collect()
    qc = Qwen35CenterConfig(layer_indices=(0,1,2,3,20,21,22,23), use_grad_checkpoint=args.grad_checkpoint,
                           use_lattice=True, lattice_dim=64)
    center, loaded = load_qwen35_center_from_safetensors(args.qwen_weights, qc, dtype=torch.float32)
    model.body.inner = center
    print("MODEL", json.dumps(dict(params=sum(p.numel() for p in model.parameters()), transfer=transfer,
                                  qwen=loaded, center=asdict(qc))), flush=True)
    return model.cuda()


def build_optimizer(model, args, phase):
    model.body.inner.freeze_backbone(phase == 1, keep_gdn2_gamma_trainable=True, keep_lattice_trainable=True)
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        center = name.startswith("body.inner.")
        adapter = center and ("delta_gamma" in name or ".lattice." in name)
        bridge = name.startswith(("body.up_proj.", "body.down_proj.", "body.bottleneck_lift.", "body.bottleneck_norm."))
        mult = (1.0 if adapter else 0.15) if center else (1.0 if bridge else 0.25)
        muon = (p.ndim == 2 and not adapter and not name.startswith(("embed.", "lm_head."))
                and "engram_prior" not in name)
        groups.setdefault((muon, mult), []).append(p)
    pg = [dict(params=ps, use_muon=m, lr_mult=scale, lr=args.lr * scale,
               muon_lr=args.muon_lr * scale, weight_decay=args.wd) for (m, scale), ps in groups.items()]
    opt = NorMuonAdamW(pg, lr=args.lr, muon_lr=args.muon_lr, weight_decay=args.wd)
    print("OPTIMIZER", json.dumps(dict(phase=phase, groups=[dict(muon=g["use_muon"], lr_mult=g["lr_mult"],
        params=sum(p.numel() for p in g["params"])) for g in opt.param_groups])), flush=True)
    return opt


def schedule(step, args):
    phase = 1 if step <= args.phase1_steps else 2
    local = step if phase == 1 else step - args.phase1_steps
    warmup = args.warmup if phase == 1 else args.phase2_warmup
    mult = min(1.0, local / max(1, warmup))
    decay_start = int(round(args.steps * .75))
    if phase == 2 and step > decay_start:
        progress = (step - decay_start) / max(1, args.steps - decay_start)
        mult *= .05 + .95 * .5 * (1 + math.cos(math.pi * progress))
    return mult, mom_warmup_val(local, warmup)


def rng_state():
    return dict(python=random.getstate(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--phase1-steps", type=int, default=1200)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--phase2-warmup", type=int, default=150)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--amp", choices=("auto", "fp16", "bf16"), default="auto")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--muon-lr", type=float, default=.02)
    ap.add_argument("--wd", type=float, default=.05)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--skip-articles", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--l1-ckpt", default=r"E:\dev\ml_proj\checkpoints\L1_prealign_384\best.pt")
    ap.add_argument("--qwen-weights", default=r"E:\AI-Assets\hf_cache\hub\models--Qwen--Qwen3.5-0.8B-Base\snapshots\dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68\model.safetensors-00001-of-00001.safetensors")
    ap.add_argument("--out-dir", default=r"E:\dev\ml_proj\checkpoints\2L_Qwen35_8L_split")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="Fail unless 20 steps, both phases, zero skips, peak<4.5GiB")
    args = ap.parse_args()
    if not (0 < args.phase1_steps < args.steps) or min(args.seq_len, args.batch_size, args.grad_accum, args.eval_every, args.save_every, args.log_every) < 1:
        ap.error("Positive sizes/intervals and 0<phase1_steps<steps required")
    if args.smoke and (args.steps != 20 or args.phase1_steps != 10):
        ap.error("Smoke requires --steps20 --phase1-steps10")
    out_dir = Path(args.out_dir).resolve()
    if out_dir in (Path(args.l1_ckpt).resolve().parent, Path(r"E:\dev\ml_proj\checkpoints\2L_110M_local").resolve()):
        raise ValueError("Protected old checkpoint directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(out_dir.glob("*.pt")):
        raise FileExistsError("Output already has checkpoints; use explicit --resume or a new directory")
    torch.set_num_threads(4)
    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("This recipe requires CUDA")
    device = torch.device("cuda")
    amp = amp_dtype_for(args.amp, device)
    model = build_model(args)
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16, init_scale=256.)
    phase, start, best, updates, skipped = 1, 0, float("inf"), 0, 0
    ckpt = None
    if args.resume:
        ckpt = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=False)
        for key, value in ckpt["args"].items():
            if key not in ("resume", "out_dir") and value != vars(args)[key]:
                raise ValueError(f"Resume recipe changed: {key}")
        model.load_state_dict(ckpt["model"], strict=True)
        phase, start, best, updates, skipped = (ckpt[k] for k in ("phase", "step", "best_eval", "updates", "skipped"))
    opt = build_optimizer(model, args, phase)
    if ckpt is not None:
        opt.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
    stream = CheckpointWikiStream(seq_len=args.seq_len, batch_size=args.batch_size, bos_id=model.cfg.bos_id,
                                  seed=42, skip_articles=args.skip_articles)
    if ckpt is not None:
        stream.load_state_dict(ckpt["stream"])
        restore_rng(ckpt["rng"])
    del ckpt
    log = out_dir / "train_log.jsonl"
    def emit(row):
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)
    def save(name, step):
        payload = dict(step=step, phase=phase, best_eval=best, updates=updates, skipped=skipped,
                       model=model.state_dict(), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                       rng=rng_state(), stream=stream.state_dict(), args=vars(args),
                       preset="2L_Qwen35_8L_split", hnet_config=asdict(model.cfg),
                       qwen_config=asdict(model.body.inner.cfg))
        save_checkpoint_atomic(out_dir / name, payload)
        emit(dict(event="checkpoint", step=step, file=name, phase=phase, stream_batches=stream.batches))
    emit(dict(event="start", pid=os.getpid(), args=vars(args), start_step=start, amp=str(amp), scale=scaler.get_scale()))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for step in range(start + 1, args.steps + 1):
        if step == args.phase1_steps + 1:
            opt.zero_grad(set_to_none=True)
            del opt
            gc.collect()
            torch.cuda.empty_cache()
            phase = 2
            opt = build_optimizer(model, args, phase)
            emit(dict(event="phase_transition", step=step, phase=2, optimizer_reset=True))
        mult, momentum = schedule(step, args)
        for group in opt.param_groups:
            group["lr"] = args.lr * mult * group["lr_mult"]
            group["muon_lr"] = args.muon_lr * mult * group["lr_mult"]
            if group["use_muon"]:
                group["momentum"] = momentum
        opt.zero_grad(set_to_none=True)
        bad_loss = False
        train_lm = ratio = 0.
        for micro in range(args.grad_accum):
            x, y = stream.next_batch()
            with torch.autocast("cuda", dtype=amp):
                out = model(x.cuda(), y.cuda())
                loss = out["loss"] / args.grad_accum
            if not bool(torch.isfinite(loss)):
                bad_loss = True
                break
            scaler.scale(loss).backward()
            train_lm += float(out["lm_loss"].detach()) / args.grad_accum
            ratio += float(out["L1_ratio"].detach()) / args.grad_accum
            del out, loss
        gn = float("nan")
        if bad_loss:
            skipped += 1
        else:
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
            if math.isfinite(gn):
                scaler.step(opt)
                updates += 1
            else:
                skipped += 1
            scaler.update()
        opt.zero_grad(set_to_none=True)
        if step == start + 1 or step % args.log_every == 0 or step == args.steps or bad_loss or not math.isfinite(gn):
            elapsed = time.perf_counter() - t0
            emit(dict(event="train", step=step, phase=phase, updates=updates, skipped=skipped,
                      train_lm=train_lm, L1_ratio=ratio, grad_norm=gn, lr_mult=mult, scale=scaler.get_scale(),
                      peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                      seconds_per_step=elapsed/(step-start), eta_minutes=(args.steps-step)*elapsed/(step-start)/60))
        if step % args.eval_every == 0 or step == args.steps:
            saved_rng = rng_state()
            ev = evaluate_multilingual(model, device, amp)
            chunks = {lang:preview_l1_chunks(model, text, device, amp) for lang,text in
                      (("ko","대한민국의 수도 서울은 한강을 중심으로 발전했다."),
                       ("en","Hierarchical models learn dynamic byte boundaries."),
                       ("ja","日本語の文章から単語の境界を見つける。"))}
            restore_rng(saved_rng)
            emit(dict(event="eval", step=step, phase=phase, eval=ev, chunks=chunks))
            if not math.isfinite(ev["mean"]):
                raise FloatingPointError("Nonfinite evaluation")
            if ev["mean"] < best:
                best = ev["mean"]
                save("best.pt", step)
        if step == args.phase1_steps:
            save("phase1_end.pt", step)
        if step == int(round(args.steps * .75)):
            save("stable.pt", step)
        if step % args.save_every == 0 or step in (args.phase1_steps, int(round(args.steps*.75)), args.steps):
            save("latest.pt", step)
        if step % 1000 == 0:
            save(f"step_{step:05d}.pt", step)
    peak = torch.cuda.max_memory_allocated()/2**20
    if args.smoke:
        assert updates == 20 and skipped == 0 and peak < 4.5*1024, (updates, skipped, peak)
        for name in ("phase1_end.pt", "stable.pt", "best.pt", "latest.pt"):
            assert (out_dir / name).is_file(), name
    emit(dict(event="complete", step=args.steps, updates=updates, skipped=skipped, best_eval=best, peak_MiB=peak))
    if not args.smoke:
        model.eval()
        for prompt in ("대한민국의 수도는 ", "Artificial intelligence ", "日本語の文章は"):
            x = torch.tensor([encode_utf8(prompt, model.cfg.bos_id)], device=device)
            with torch.autocast("cuda", dtype=amp):
                ids = model.generate(x, max_new_tokens=96, temperature=.8, use_cache=False)
            emit(dict(event="sample", prompt=prompt, text=decode_utf8(ids[0].tolist()),
                      chunks=preview_l1_chunks(model, decode_utf8(ids[0].tolist()), device, amp)))


if __name__ == "__main__":
    main()
