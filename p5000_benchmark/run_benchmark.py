"""
P5000 Small-Data Benchmark & Comparison Runner for SEN12MS-CR (ROIs1158_spring).

Trains and evaluates:
  - optical_unet (Phase 2 baseline)
  - sar_opt_unet (Phase 3 multimodal baseline)
  - proposed_swin_cgan (Phase 3/4 hybrid SAR+Optical + Transformer + cGAN + Uncertainty)

Compares your P5000 results directly against published SEN12MS-CR benchmarks.
"""

import argparse
import csv
import json
import os
import shutil
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import SEN12MSCRTorchDataset, build_scene_splits
from metrics import compute_ndvi_error, compute_sam, compute_ssim, evaluate_batch
from models import PatchDiscriminator, build_model

# Published SEN12MS-CR benchmark results (full dataset, from PatrickTUM/SEN12MS-CR)
PUBLISHED_BENCHMARKS = [
    {"Method": "McGAN (Enomoto et al., 2017)", "MAE": 0.048, "SAM": 15.676, "PSNR": 25.14, "SSIM": 0.744, "Scope": "Published (Full)"},
    {"Method": "SAR-Opt-cGAN (Grohnfeldt et al., 2018)", "MAE": 0.043, "SAM": 15.494, "PSNR": 25.59, "SSIM": 0.764, "Scope": "Published (Full)"},
    {"Method": "SAR2OPT (Bermudez et al., 2018)", "MAE": 0.042, "SAM": 14.788, "PSNR": 25.87, "SSIM": 0.793, "Scope": "Published (Full)"},
    {"Method": "SpA GAN (Pan, 2020)", "MAE": 0.045, "SAM": 18.085, "PSNR": 24.78, "SSIM": 0.754, "Scope": "Published (Full)"},
    {"Method": "Simulation-Fusion GAN (Gao et al., 2020)", "MAE": 0.045, "SAM": 16.633, "PSNR": 24.73, "SSIM": 0.701, "Scope": "Published (Full)"},
    {"Method": "DSen2-CR (Meraner et al., 2020)", "MAE": 0.031, "SAM": 9.472, "PSNR": 27.76, "SSIM": 0.874, "Scope": "Published (Full)"},
    {"Method": "GLF-CR (Xu et al., 2022)", "MAE": 0.028, "SAM": 8.981, "PSNR": 28.64, "SSIM": 0.885, "Scope": "Published (Full)"},
    {"Method": "UnCRtainTS L2 (Ebel et al., 2023)", "MAE": 0.027, "SAM": 8.320, "PSNR": 28.90, "SSIM": 0.880, "Scope": "Published (Full)"},
    {"Method": "ACA-Net (Huang et al., 2024)", "MAE": 0.025, "SAM": 7.770, "PSNR": 29.78, "SSIM": 0.896, "Scope": "Published (Full)"},
    {"Method": "DiffCR (Zou et al., 2024)", "MAE": 0.019, "SAM": 5.821, "PSNR": 31.77, "SSIM": 0.902, "Scope": "Published (Full)"},
    {"Method": "EMRDM (Liu et al., 2025)", "MAE": 0.018, "SAM": 5.267, "PSNR": 32.14, "SSIM": 0.924, "Scope": "Published (Full)"},
    {"Method": "ECRformer-Light (Zhang et al., 2026)", "MAE": 0.018, "SAM": 5.026, "PSNR": 32.75, "SSIM": 0.920, "Scope": "Published (Full)"},
    {"Method": "ECRformer (Zhang et al., 2026)", "MAE": 0.016, "SAM": 4.693, "PSNR": 33.37, "SSIM": 0.932, "Scope": "Published (Full)"},
]


def _save_visual_sample(
    out_path: str,
    s1: torch.Tensor,
    s2_cloudy: torch.Tensor,
    pred: torch.Tensor,
    s2_clear: torch.Tensor,
    unc: torch.Tensor = None,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    def to_rgb(t: torch.Tensor) -> np.ndarray:
        # Sentinel-2 RGB = B04 (3), B03 (2), B02 (1)
        rgb = t[[3, 2, 1]].cpu().numpy().transpose(1, 2, 0)
        return np.clip(rgb * 3.0, 0.0, 1.0)

    cols = 6 if unc is not None else 5
    fig, axes = plt.subplots(1, cols, figsize=(3.4 * cols, 3.6))
    axes[0].imshow(s1[0].cpu().numpy(), cmap="gray")
    axes[0].set_title("Sentinel-1 VV")
    axes[1].imshow(to_rgb(s2_cloudy))
    axes[1].set_title("Cloudy Input")
    axes[2].imshow(to_rgb(pred))
    axes[2].set_title("AI Reconstructed")
    axes[3].imshow(to_rgb(s2_clear))
    axes[3].set_title("Clear Ground Truth")
    err = torch.mean(torch.abs(pred - s2_clear), dim=0).cpu().numpy()
    axes[4].imshow(err, cmap="inferno", vmin=0.0, vmax=0.15)
    axes[4].set_title("Abs Error Heatmap")
    if unc is not None:
        axes[5].imshow(unc[0].cpu().numpy(), cmap="viridis")
        axes[5].set_title("Uncertainty Map")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, scene_path=None) -> Dict[str, float]:
    model.eval()
    totals = {"MAE": 0.0, "SAM": 0.0, "PSNR": 0.0, "SSIM": 0.0, "NDVI_Err": 0.0}
    n_samples = 0
    per_scene = {}
    for batch in loader:
        s1 = batch["s1"].to(device, non_blocking=True)
        s2_cloudy = batch["s2_cloudy"].to(device, non_blocking=True)
        s2_clear = batch["s2_clear"].to(device, non_blocking=True)
        pred, _ = model(s2_cloudy, s1)
        if scene_path is None:
            metrics = evaluate_batch(pred, s2_clear)
            for key in totals:
                totals[key] += metrics[key] * len(pred)
            n_samples += len(pred)
            continue
        for scene, output, target in zip(batch["scene_id"], pred.split(1), s2_clear.split(1)):
            metrics = evaluate_batch(output, target)
            rows = per_scene.setdefault(scene, [])
            rows.append(metrics)
            for key in totals:
                totals[key] += metrics[key]
            n_samples += 1
    if scene_path:
        with open(scene_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["scene_id", "patches", *totals])
            writer.writeheader()
            for scene, rows in sorted(per_scene.items()):
                means = {key: np.mean([row[key] for row in rows]) for key in totals}
                writer.writerow({"scene_id": scene, "patches": len(rows), **means})
    return {key: value / n_samples for key, value in totals.items()}


def train_and_eval_model(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    base_ch: int,
    out_dir: str,
    resume: bool = True,
    edge_weight: float = 0.0,
) -> Dict[str, float]:
    print(f"\n=== Training {model_name} on {device} (epochs={epochs}, base_ch={base_ch}) ===")
    model = build_model(model_name, base_ch=base_ch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_gate = model_name in {"cloud_gated_v4", "cloud_gated_v5"}
    use_v2_loss = use_gate or model_name in {"proposed_swin_cgan_v2", "proposed_swin_cgan_v3"}
    ndvi_weight = 0.30 if model_name == "proposed_swin_cgan_v3" else 0.15
    if use_v2_loss:
        warmup_epochs = 1
        def _lr_lambda(ep: int) -> float:
            if ep < warmup_epochs:
                return float(ep + 1) / float(warmup_epochs + 1)
            progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
            return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * progress))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    use_gan = model_name in {"proposed_swin_cgan", "sar_opt_cgan", "spa_gan"}
    gan_warmup_epochs = min(2, max(0, epochs // 3)) if use_gan else 0
    disc = PatchDiscriminator().to(device) if use_gan else None
    disc_opt = torch.optim.AdamW(disc.parameters(), lr=lr * 0.5, betas=(0.5, 0.999)) if disc is not None else None
    bce = nn.BCEWithLogitsLoss()

    best_psnr = -1.0
    start_epoch = 1
    ckpt_path = os.path.join(out_dir, f"{model_name}_best.pt")
    last_ckpt_path = os.path.join(out_dir, f"{model_name}_last.pt")
    history: List[Dict[str, float]] = []

    if model_name == "proposed_swin_cgan_v3" and not (resume and os.path.isfile(last_ckpt_path)):
        init_v2 = os.path.join(out_dir, "proposed_swin_cgan_v2_best.pt")
        if os.path.isfile(init_v2):
            model.load_state_dict(torch.load(init_v2, map_location=device, weights_only=False))
            print(f"  Initialized {model_name} weights from {init_v2} for NDVI-balanced fine-tuning")

    if resume and os.path.isfile(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_amp and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if disc is not None and ckpt.get("disc_state_dict") is not None:
            disc.load_state_dict(ckpt["disc_state_dict"])
        if disc_opt is not None and ckpt.get("disc_opt_state_dict") is not None:
            disc_opt.load_state_dict(ckpt["disc_opt_state_dict"])
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        history = list(ckpt.get("history", []))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"  Resuming {model_name} from epoch {start_epoch}/{epochs} (best Val PSNR={best_psnr:.2f} dB)")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(device)

    import sys
    try:
        from tqdm.auto import tqdm as _tqdm
    except ImportError:
        _tqdm = None
    if not sys.stdout.isatty():
        _tqdm = None

    total_batches = len(train_loader)
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        gan_active = disc is not None and epoch > gan_warmup_epochs
        batch_iter = (
            _tqdm(train_loader, desc=f"{model_name} E{epoch:02d}/{epochs:02d}", leave=False)
            if _tqdm is not None
            else train_loader
        )
        for step, batch in enumerate(batch_iter, start=1):
            s1 = batch["s1"].to(device, non_blocking=True)
            s2_cloudy = batch["s2_cloudy"].to(device, non_blocking=True)
            s2_clear = batch["s2_clear"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if use_gate:
                    pred, unc, logits = model(s2_cloudy, s1, return_logits=True)
                else:
                    pred, unc = model(s2_cloudy, s1)
            if use_v2_loss:
                # Compute restoration losses in FP32 to prevent FP16 underflow/NaN in sqrt, acos(SAM), and SSIM
                with torch.amp.autocast("cuda", enabled=False):
                    pred_f = pred.float()
                    tgt_f = s2_clear.float()
                    diff = pred_f - tgt_f
                    charb = torch.mean(torch.sqrt(diff * diff + 1e-6))
                    # Smooth spectral angle loss (bounded gradients under AMP/GradScaler)
                    dot = torch.sum(pred_f * tgt_f, dim=1)
                    norm_p = torch.norm(pred_f, dim=1)
                    norm_t = torch.norm(tgt_f, dim=1)
                    cos_sim = dot / (norm_p * norm_t + 1e-6)
                    sam_loss = torch.mean(1.0 - torch.clamp(cos_sim, -1.0, 1.0)) * 2.0
                    ndvi = compute_ndvi_error(pred_f, tgt_f) * ndvi_weight
                    ssim_loss = (1.0 - compute_ssim(pred_f, tgt_f)) * 0.25
                    loss = charb + sam_loss + ndvi + ssim_loss
                    if use_gate:
                        # Weak change supervision, including shadows and acquisition differences.
                        # The clear reference is used only to compute the training loss.
                        delta = (s2_cloudy.float() - tgt_f).abs().mean(dim=1, keepdim=True)
                        change = (delta / 0.15).clamp(0, 1)
                        loss = loss + 0.05 * F.binary_cross_entropy_with_logits(logits.float(), change)
                    if unc is not None:
                        err_map = torch.mean(torch.abs(pred_f.detach() - tgt_f), dim=1, keepdim=True)
                        loss = loss + 0.02 * F.l1_loss(unc.float(), err_map)
            else:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    l1 = F.l1_loss(pred, s2_clear)
                    sam = compute_sam(pred, s2_clear) * 0.01
                    ndvi = compute_ndvi_error(pred, s2_clear) * 0.2
                    ssim_loss = (1.0 - compute_ssim(pred, s2_clear)) * 0.1
                    loss = l1 + sam + ndvi + ssim_loss
                    if unc is not None:
                        # Aleatoric uncertainty regularization: NLL-like weighting
                        err_map = torch.mean(torch.abs(pred.detach() - s2_clear), dim=1, keepdim=True)
                        loss = loss + 0.05 * F.l1_loss(unc, err_map)
                    if gan_active:
                        d_fake = disc(s2_cloudy, s1, pred)
                        loss = loss + 0.01 * bce(d_fake, torch.ones_like(d_fake))

            if edge_weight:
                # Match spatial changes in all bands, including the direction of edges.
                residual = pred.float() - s2_clear.float()
                horizontal = residual.diff(dim=-1).abs().mean()
                vertical = residual.diff(dim=-2).abs().mean()
                loss = loss + edge_weight * (horizontal + vertical) / 2

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            if gan_active and disc_opt is not None:
                disc_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    d_real = disc(s2_cloudy, s1, s2_clear)
                    d_fake_d = disc(s2_cloudy, s1, pred.detach())
                    d_loss = 0.5 * (bce(d_real, torch.ones_like(d_real)) + bce(d_fake_d, torch.zeros_like(d_fake_d)))
                scaler.scale(d_loss).backward()
                scaler.step(disc_opt)
                scaler.update()

            running_loss += float(loss.item())
            if _tqdm is not None:
                batch_iter.set_postfix(loss=f"{running_loss / step:.4f}")
            elif step % 50 == 0 or step == total_batches:
                elapsed = time.time() - t0
                rate = step / max(elapsed, 1e-6)
                eta = (total_batches - step) / max(rate, 1e-6)
                pct = (step / max(1, total_batches)) * 100.0
                print(
                    f"    [{model_name}] E{epoch:02d}/{epochs:02d} | {pct:5.1f}% | "
                    f"batch {step}/{total_batches} | loss={running_loss / step:.4f} | ETA={eta:.0f}s",
                    flush=True,
                )

        scheduler.step()
        val_metrics = evaluate_loader(model, val_loader, device)
        dt = time.time() - t0
        avg_loss = running_loss / max(1, len(train_loader))
        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_loss,
                "val_psnr": val_metrics["PSNR"],
                "val_ssim": val_metrics["SSIM"],
                "val_sam": val_metrics["SAM"],
                "val_mae": val_metrics["MAE"],
                "val_ndvi_err": val_metrics["NDVI_Err"],
            }
        )
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} ({dt:.1f}s) | "
            f"Loss: {avg_loss:.4f} | "
            f"Val PSNR: {val_metrics['PSNR']:.2f} dB | SSIM: {val_metrics['SSIM']:.3f} | "
            f"SAM: {val_metrics['SAM']:.2f} | MAE: {val_metrics['MAE']:.4f}"
        )
        if val_metrics["PSNR"] > best_psnr:
            best_psnr = val_metrics["PSNR"]
            torch.save(model.state_dict(), ckpt_path)

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_amp else None,
                "disc_state_dict": disc.state_dict() if disc is not None else None,
                "disc_opt_state_dict": disc_opt.state_dict() if disc_opt is not None else None,
                "best_psnr": best_psnr,
                "history": history,
            },
            last_ckpt_path,
        )

    hist_path = os.path.join(out_dir, f"{model_name}_history.csv")
    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    )
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    scene_path = os.path.join(out_dir, f"{model_name}_test_scenes.csv")
    test_metrics = evaluate_loader(model, test_loader, device, scene_path)

    # Save 1 visual comparison sample & measure per-patch inference latency
    model.eval()
    sample = next(iter(test_loader))
    with torch.no_grad():
        s1_v = sample["s1"][:1].to(device)
        s2c_v = sample["s2_cloudy"][:1].to(device)
        s2_v = sample["s2_clear"][:1].to(device)
        # Warm up 2 passes to avoid one-time cuDNN/alloc spikes in latency measurement
        for _ in range(2):
            _ = model(s2c_v, s1_v)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_inf = time.time()
        pred_v, unc_v = model(s2c_v, s1_v)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        infer_ms = (time.time() - t_inf) * 1000.0
    _save_visual_sample(
        os.path.join(out_dir, f"{model_name}_sample.png"),
        s1_v[0],
        s2c_v[0],
        pred_v[0],
        s2_v[0],
        unc_v[0] if unc_v is not None else None,
    )

    test_metrics["Params_M"] = params_m
    test_metrics["Peak_VRAM_GB"] = peak_vram_gb
    test_metrics["Infer_ms"] = infer_ms
    test_metrics["_history"] = history
    return test_metrics


def _save_training_curves(histories: Dict[str, List[Dict[str, float]]], out_dir: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if not histories:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for label, hist in histories.items():
        epochs = [h["epoch"] for h in hist]
        axes[0].plot(epochs, [h["val_psnr"] for h in hist], marker="o", label=label)
        axes[1].plot(epochs, [h["val_ssim"] for h in hist], marker="o", label=label)
        axes[2].plot(epochs, [h["val_sam"] for h in hist], marker="o", label=label)
    axes[0].set_title("Validation PSNR (dB) ↑")
    axes[1].set_title("Validation SSIM ↑")
    axes[2].set_title("Validation SAM (°) ↓")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_curves.png"), dpi=150)
    plt.close(fig)


def write_comparison_reports(our_results: List[Dict], out_dir: str) -> None:
    all_rows = PUBLISHED_BENCHMARKS + our_results
    csv_path = os.path.join(out_dir, "benchmark_comparison.csv")
    md_path = os.path.join(out_dir, "benchmark_comparison.md")

    fieldnames = ["Method", "MAE", "SAM", "PSNR", "SSIM", "NDVI_Err", "Params_M", "Peak_VRAM_GB", "Infer_ms", "Scope"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            writer.writerow({k: r.get(k, "-") for k in fieldnames})

    lines = [
        "# SEN12MS-CR benchmark\n",
        "Compare local runs on the same split. Published rows use separate protocols.\n",
        "| Method | MAE (down) | SAM (down) | PSNR (up) | SSIM (up) | NDVI Err | Params (M) | Peak VRAM (GB) | Infer (ms) | Scope |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in all_rows:
        ndvi = f"{r['NDVI_Err']:.4f}" if isinstance(r.get("NDVI_Err"), float) else "-"
        prm = f"{r['Params_M']:.2f}" if isinstance(r.get("Params_M"), float) else "-"
        vram = f"{r['Peak_VRAM_GB']:.2f}" if isinstance(r.get("Peak_VRAM_GB"), float) else "-"
        inf = f"{r['Infer_ms']:.1f}" if isinstance(r.get("Infer_ms"), float) else "-"
        lines.append(
            f"| {r['Method']} | {r['MAE']:.4f} | {r['SAM']:.3f} | {r['PSNR']:.2f} | {r['SSIM']:.3f} | {ndvi} | {prm} | {vram} | {inf} | {r['Scope']} |"
        )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved Markdown: {md_path}")


def main():
    parser = argparse.ArgumentParser(description="P5000 SEN12MS-CR Benchmark Runner")
    parser.add_argument("--data-dir", type=str, default="..", help="Root containing ROIs1158_spring_* folders")
    parser.add_argument("--season", type=str, default="ROIs1158_spring")
    parser.add_argument("--max-scenes", type=int, default=10, help="Number of scenes for fast P5000 small-data run")
    parser.add_argument("--max-patches", type=int, default=600, help="Max training patches (val/test scaled to 1/4)")
    parser.add_argument("--crop-size", type=int, default=256, help="256 for full patch or 128 for faster runs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size tuned for 16GB P5000")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--base-ch", type=int, default=48)
    parser.add_argument("--models", nargs="+", default=["optical_unet", "sar_opt_unet", "sar_opt_cgan", "spa_gan", "dsen2_cr", "proposed_swin_cgan"])
    parser.add_argument("--max-vram-gb", type=float, default=0.0, help="Optional GPU memory cap in GB (0 = use full 16 GB P5000)")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming from *_last.pt checkpoints")
    parser.add_argument("--synthetic-cloud", action="store_true", help="Fallback if s2_cloudy is not yet extracted")
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--workers", type=int, default=2 if os.name == "nt" else 4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true", help="Flip aligned training triplets together")
    parser.add_argument("--edge-weight", type=float, default=0.0, help="Weight for 13-band gradient matching")
    parser.add_argument("--check-hardware", action="store_true", help="Report CPU, CUDA and dataset disk availability and exit")
    args = parser.parse_args()
    if not np.isfinite(args.edge_weight) or args.edge_weight < 0:
        parser.error("--edge-weight must be finite and nonnegative")

    if args.check_hardware:
        print(f"Logical CPUs: {os.cpu_count()} | PyTorch: {torch.__version__} | CUDA build: {torch.version.cuda}")
        print(f"Dataset disk free: {shutil.disk_usage(args.data_dir).free / 2**30:.1f} GiB")
        if not torch.cuda.is_available():
            print("CUDA unavailable in this Python environment.")
            return
        for index in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(index)
            print(f"GPU {index}: {torch.cuda.get_device_name(index)} | {free / 2**30:.2f} of {total / 2**30:.2f} GiB free")
            # A real operation catches builds without kernels for the installed GPU.
            probe = torch.ones((32, 32), device=f"cuda:{index}")
            if (probe @ probe).mean().item() != 32:
                raise RuntimeError(f"GPU {index} failed the CUDA matrix test")
            print("CUDA matrix test passed.")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and args.max_vram_gb > 0:
        total_bytes = torch.cuda.get_device_properties(device).total_memory
        cap_bytes = int(args.max_vram_gb * (1024 ** 3))
        if cap_bytes < total_bytes:
            frac = cap_bytes / float(total_bytes)
            torch.cuda.set_per_process_memory_fraction(frac, device=0)
            print(f"GPU VRAM capped at {args.max_vram_gb:.1f} GB ({frac * 100:.1f}% of {total_bytes / (1024**3):.1f} GB)")
    print(f"Using device: {device}")

    train_s, val_s, test_s, has_real_cloudy = build_scene_splits(
        base_dir=args.data_dir,
        season=args.season,
        max_scenes=args.max_scenes,
        max_patches_per_split=args.max_patches,
        allow_synthetic_cloudy=args.synthetic_cloud,
        seed=args.seed,
    )
    print(
        f"Loaded splits -> train: {len(train_s)}, val: {len(val_s)}, test: {len(test_s)} | "
        f"real_cloudy={has_real_cloudy}"
    )

    train_ds = SEN12MSCRTorchDataset(train_s, has_real_cloudy=has_real_cloudy, crop_size=args.crop_size,
                                     is_train=True, augment=args.augment)
    val_ds = SEN12MSCRTorchDataset(val_s, has_real_cloudy=has_real_cloudy, crop_size=args.crop_size, is_train=False)
    test_ds = SEN12MSCRTorchDataset(test_s, has_real_cloudy=has_real_cloudy, crop_size=args.crop_size, is_train=False)

    num_workers = args.workers
    loader_options = dict(batch_size=args.batch_size, num_workers=num_workers, pin_memory=device.type == "cuda")
    train_generator = torch.Generator()
    train_loader = DataLoader(train_ds, shuffle=True, generator=train_generator, **loader_options)
    val_loader = DataLoader(val_ds, **loader_options)
    test_loader = DataLoader(test_ds, **loader_options)

    resume = not args.no_resume
    progress_path = os.path.join(args.out_dir, "completed_models.json")
    manifest_path = os.path.join(args.out_dir, "split_manifest.json")
    manifest = {
        "settings": {key: value for key, value in vars(args).items()
                     if key not in {"models", "out_dir", "no_resume", "workers", "max_vram_gb"}},
        "real_cloudy": has_real_cloudy,
        "splits": {},
    }
    for split, samples in (("train", train_s), ("validation", val_s), ("test", test_s)):
        scenes = {}
        for sample in samples:
            scenes.setdefault(sample["scene_id"], []).append(sample["patch_id"])
        manifest["splits"][split] = scenes
        print(f"{split}: {len(scenes)} scenes")
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as file:
            previous = json.load(file)
            previous["settings"].setdefault("augment", False)
            previous["settings"].setdefault("edge_weight", 0.0)
            if previous != manifest:
                raise ValueError("Split or training settings changed. Use a new --out-dir.")
    elif any(name.endswith(("_last.pt", "_best.pt", "completed_models.json"))
             for name in os.listdir(args.out_dir)):
        raise ValueError("Existing results lack a split manifest. Use a new --out-dir.")
    else:
        with open(manifest_path, "x", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
    completed_store: Dict[str, Dict] = {}
    if resume and os.path.isfile(progress_path):
        with open(progress_path, "r", encoding="utf-8") as f:
            completed_store = json.load(f)

    our_results = []
    histories = {}
    label_map = {
        "optical_unet": "Baseline: Optical-Only U-Net",
        "sar_opt_unet": "Baseline: SAR+Optical Dual-Stream U-Net",
        "sar_opt_cgan": "Baseline (Same Split): SAR-Opt-cGAN",
        "spa_gan": "Baseline (Same Split): SpA-GAN",
        "dsen2_cr": "Baseline (Same Split): DSen2-CR",
        "proposed_swin_cgan": "Ours: Proposed Hybrid Swin-cGAN + Uncertainty",
        "proposed_swin_cgan_v2": "Ours v2: Improved Hybrid Swin-SE + Uncertainty (No-GAN)",
        "proposed_swin_cgan_v3": "Ours v3: Hybrid Swin-SE + Uncertainty (NDVI Fine-Tuned)",
        "cloud_gated_v4": "V4: Change-gated SAR and optical fusion",
        "cloud_gated_v5": "V5: Change-gated fusion with pooled attention context",
    }
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    scope = f"{hardware} ({args.season}, {len(test_s)} test patches)"
    for m_name in args.models:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        train_generator.manual_seed(args.seed)
        if resume and m_name in completed_store:
            print(f"\n=== Skipping {m_name} (already completed in {progress_path}) ===")
            entry = completed_store[m_name]
            our_results.append(entry["result"])
            histories[label_map.get(m_name, m_name)] = entry.get("history", [])
            continue

        metrics = train_and_eval_model(
            model_name=m_name,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            base_ch=args.base_ch,
            out_dir=args.out_dir,
            resume=resume,
            edge_weight=args.edge_weight,
        )
        m_hist = metrics.pop("_history", [])
        histories[label_map.get(m_name, m_name)] = m_hist
        res_row = {
            "Method": label_map.get(m_name, m_name),
            "MAE": metrics["MAE"],
            "SAM": metrics["SAM"],
            "PSNR": metrics["PSNR"],
            "SSIM": metrics["SSIM"],
            "NDVI_Err": metrics["NDVI_Err"],
            "Params_M": metrics["Params_M"],
            "Peak_VRAM_GB": metrics["Peak_VRAM_GB"],
            "Infer_ms": metrics["Infer_ms"],
            "Scope": scope,
        }
        our_results.append(res_row)
        completed_store[m_name] = {"result": res_row, "history": m_hist}
        with open(progress_path, "w", encoding="utf-8") as f:
            json.dump(completed_store, f, indent=2)

    _save_training_curves(histories, args.out_dir)
    write_comparison_reports(our_results, args.out_dir)


if __name__ == "__main__":
    main()
