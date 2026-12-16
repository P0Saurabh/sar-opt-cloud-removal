"""Structured Hugging Face Hub archiver for experiment outputs.

Reads HF token from HF_TOKEN env var, ~/.config/huggingface/token, or
~/.cache/huggingface/token. Never hardcodes or prints tokens.

Example:
    python -m p5000_benchmark.temporal.upload_hf \
        --run-dir p5000_benchmark/outputs/temporal_v1 \
        --run-name temporal_v1_8gb \
        --repo saurabh04/pgcp-ai-cloud-removal-results \
        --dry-run
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path


INCLUDE_EXTS = {".json", ".csv", ".md", ".png", ".jpg", ".log", ".txt"}
INCLUDE_NAMES = {"best.pt", "proposed_swin_cgan_v2_best.pt", "cloud_gated_v5_best.pt"}


def load_hf_token() -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    for p in (Path.home() / ".config/huggingface/token", Path.home() / ".cache/huggingface/token"):
        if p.exists():
            tok = p.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    raise RuntimeError(
        "No Hugging Face token found. Set HF_TOKEN or save it to "
        "~/.config/huggingface/token (chmod 600) or ~/.cache/huggingface/token."
    )


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_run_card(run_name: str, run_dir: Path, staged_files: list[Path]) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Experiment Archive: `{run_name}`",
        "",
        f"- **Archived:** {now}",
        f"- **Source dir:** `{run_dir}`",
        f"- **Git commit:** `{git_commit()}`",
        "",
    ]

    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        lines += ["## Configuration", "", "| Key | Value |", "|---|---|"]
        for k, v in cfg.items():
            if k in ("areas", "bands"):
                continue
            lines.append(f"| `{k}` | `{v}` |")
        lines.append("")

    test_path = run_dir / "test.json"
    if test_path.exists():
        t = json.loads(test_path.read_text(encoding="utf-8"))
        lines += ["## Test Metrics", "", "| Metric | Value |", "|---|---:|"]
        for k in (
            "cloud_PSNR",
            "cloud_MAE",
            "cloud_SAM",
            "cloud_NDVI_Err",
            "cloud_interior_SSIM",
            "cloud_interior_SSIM_n",
            "clear_valid_MAE",
            "clear_valid_max_error",
            "ctx_coverage",
            "PSNR",
            "SSIM",
            "SAM",
            "MAE",
            "NDVI_Err",
            "peak_vram_gb",
            "train_peak_vram_gb",
            "training_seconds",
            "parameters",
            "infer_ms",
        ):
            if k in t and isinstance(t[k], (int, float)):
                lines.append(f"| `{k}` | `{t[k]:.4f}` |")
        lines.append("")
        if "cloud_bins" in t:
            lines += ["### Severity breakdown (cloud fraction of valid reference pixels)", "",
                      "| Cloud coverage | n | PSNR (dB) | MAE | SAM (deg) | NDVI error | Cloud-interior SSIM |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            fmt=lambda v: f"{v:.4f}" if isinstance(v,(float,int)) else "—"
            for label,m in t["cloud_bins"].items():
                lines.append(f"| {label} | {m['n']} | "+ " | ".join(fmt(m.get(k)) for k in
                    ("cloud_PSNR","cloud_MAE","cloud_SAM","cloud_NDVI_Err","cloud_interior_SSIM"))+" |")
            lines += ["","Cloud-interior SSIM uses only fully valid 11×11 cloudy windows; its sample support is recorded in test.json.",""]

        if "per_aoi" in t and isinstance(t["per_aoi"], dict):
            lines += [
                "### Per-AOI Test Breakdown",
                "",
                "| AOI | n | cloud_PSNR | cloud_MAE | cloud_SAM | cloud_NDVI_Err |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for aoi, m in t["per_aoi"].items():
                lines.append(
                    f"| `{aoi}` | {m.get('n', '-')} | "
                    f"{m.get('cloud_PSNR', 0):.3f} | {m.get('cloud_MAE', 0):.4f} | "
                    f"{m.get('cloud_SAM', 0):.3f} | {m.get('cloud_NDVI_Err', 0):.4f} |"
                )
            lines.append("")

        if "nearest_clear_baseline" in t and isinstance(t["nearest_clear_baseline"], dict):
            nb = t["nearest_clear_baseline"]
            lines += [
                "### Nearest-Clear-Pixel Baseline (Same Split)",
                "",
                f"- `cloud_PSNR`: `{nb.get('cloud_PSNR', 0):.3f} dB` | "
                f"`cloud_MAE`: `{nb.get('cloud_MAE', 0):.4f}` | "
                f"`cloud_SAM`: `{nb.get('cloud_SAM', 0):.3f}°` | "
                f"`cloud_NDVI_Err`: `{nb.get('cloud_NDVI_Err', 0):.4f}`",
                "",
            ]

    lines += ["## Files", "", "| File | Size (MB) |", "|---|---:|"]
    for p in sorted(staged_files, key=lambda x: x.name):
        lines.append(f"| `{p.name}` | {p.stat().st_size / 1024**2:.2f} |")
    lines.append("")
    return "\n".join(lines)


def collect_files(run_dir: Path, include_last: bool) -> list[Path]:
    selected = []
    for p in sorted(run_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name == "last.pt" and not include_last:
            continue
        if p.name == "last.pt" and include_last:
            selected.append(p)
        elif p.name in INCLUDE_NAMES or p.name.endswith("_best.pt") or p.suffix.lower() in INCLUDE_EXTS:
            selected.append(p)
    return selected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, help="Local experiment output directory")
    ap.add_argument("--run-name", required=True, help="Subfolder name inside the HF repo (e.g. temporal_v1_8gb)")
    ap.add_argument("--repo", default="saurabh04/pgcp-ai-cloud-removal-results", help="HF model repo id")
    ap.add_argument("--repo-type", default="model", choices=("model", "dataset"))
    ap.add_argument("--include-last", action="store_true", help="Also upload resumable last.pt")
    ap.add_argument("--message", default="", help="Custom HF commit message")
    ap.add_argument("--dry-run", action="store_true", help="Stage and print summary without uploading")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    files = collect_files(run_dir, args.include_last)
    if not files:
        raise RuntimeError(f"No archivable files found in {run_dir}")

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / args.run_name
        stage.mkdir(parents=True, exist_ok=True)
        staged = []
        checksums = {}
        for src in files:
            dst = stage / src.name
            shutil.copy2(src, dst)
            staged.append(dst)
            checksums[src.name] = {
                "size_bytes": dst.stat().st_size,
                "sha256": sha256_file(dst),
            }

        card = build_run_card(args.run_name, run_dir, staged)
        (stage / "README.md").write_text(card, encoding="utf-8")
        (stage / "manifest_sha256.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")

        total_mb = sum(p.stat().st_size for p in stage.iterdir() if p.is_file()) / 1024**2
        print(f"Staged {len(list(stage.iterdir()))} files ({total_mb:.2f} MB) for {args.repo}/{args.run_name}")
        if args.dry_run:
            print("\n--- RUN CARD PREVIEW ---")
            print(card)
            return

        token = load_hf_token()
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=args.repo, repo_type=args.repo_type, private=True, exist_ok=True)
        msg = args.message or f"Archive {args.run_name} ({total_mb:.1f} MB)"
        res = api.upload_folder(
            folder_path=str(stage),
            path_in_repo=args.run_name,
            repo_id=args.repo,
            repo_type=args.repo_type,
            commit_message=msg,
        )
        print(f"UPLOADED: {res}")


if __name__ == "__main__":
    main()
