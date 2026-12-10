import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, stdev

import lpips
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter
from spandrel import ModelLoader
import torch

from sr_experiment import BICUBIC, MODELS, SCALE, metrics, tensor

RADII = (0, 1, 2, 3)
SEEDS = (7601, 7602, 7603)
SAMPLES = ("text", "lines", "texture")
METHODS = ("Bicubic", *MODELS)
METRICS = ("psnr", "ssim", "lpips")
COLORS = ("#677683", "#ab512d", "#167e79", "#414c9d")
MARKERS = ("o", "s", "^", "D")


def make_input(reference, radius, seed):
    size = tuple(dimension // SCALE for dimension in reference.size)
    low = reference.filter(ImageFilter.GaussianBlur(radius)).resize(size, BICUBIC)
    noise = np.random.default_rng(seed).normal(0, 6, (*size[::-1], 3))
    noisy = Image.fromarray(np.rint(np.clip(np.asarray(low) + noise, 0, 255)).astype(np.uint8))
    stream = io.BytesIO()
    noisy.save(stream, format="JPEG", quality=35, subsampling=2)
    stream.seek(0)
    return Image.open(stream).convert("RGB")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    output = []
    for radius in RADII:
        for method in METHODS:
            group = [r for r in rows if r["radius"] == radius and r["method"] == method]
            assert len(group) == len(SAMPLES) * len(SEEDS)
            stats = {"radius": radius, "method": method, "n_inputs": len(group)}
            for key in METRICS:
                image_means = [mean(float(row[key]) for row in group if row["sample"] == sample) for sample in SAMPLES]
                stats[f"{key}_mean"] = round(mean(image_means), 6)
                stats[f"{key}_sd_across_images"] = round(stdev(image_means), 6)
            output.append(stats)
    return output


def plot_summary(summary, path):
    fig, axes = plt.subplots(1, 3, figsize=(9.9, 2.9), layout="constrained")
    for ax, (key, label) in zip(axes, zip(METRICS, ("PSNR (dB)", "SSIM", "LPIPS"))):
        for method, color, marker in zip(METHODS, COLORS, MARKERS):
            values = [row[f"{key}_mean"] for row in summary if row["method"] == method]
            ax.plot(RADII, values, label=method, color=color, marker=marker, lw=1.6, ms=4)
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set_xlabel("Blur radius (px)")
        ax.set_xticks(RADII)
        ax.grid(axis="y", alpha=.23)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, loc="best")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--original-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    perceptual = lpips.LPIPS(net="alex").eval().to(device)
    references = {n: Image.open(args.original_records / f"{n}_bicubic" / "reference.png").convert("RGB") for n in SAMPLES}
    cases = []
    for sample, reference in references.items():
        for radius in RADII:
            for seed in SEEDS:
                folder = args.output / f"{sample}_r{radius}_s{seed}"
                folder.mkdir(exist_ok=True)
                low = make_input(reference, radius, seed)
                reference.save(folder / "reference.png")
                low.save(folder / "input.png")
                cases.append((sample, radius, seed, folder, reference, low))
    records = []
    hashes = {}
    with torch.inference_mode():
        for method in METHODS:
            model = None
            if method != "Bicubic":
                path = args.weights / MODELS[method]
                with path.open("rb") as weight:
                    hashes[method] = {"file": path.name, "sha256": hashlib.file_digest(weight, "sha256").hexdigest()}
                model = ModelLoader().load_from_file(path).to(device).eval()
                assert model.scale == SCALE
            for sample, radius, seed, folder, reference, low in cases:
                if model is None:
                    result = low.resize(reference.size, BICUBIC)
                else:
                    array = model(tensor(low, device)).squeeze(0).permute(1, 2, 0).cpu().numpy()
                    result = Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8))
                result.save(folder / f"{method}.png")
                values = metrics(reference, result, perceptual, device)
                assert all(np.isfinite(values))
                records.append({"sample": sample, "radius": radius, "seed": seed, "method": method,
                                **{key: round(value, 6) for key, value in zip(METRICS, values)}})
            print(method, len(cases), flush=True)
            del model
    assert len(records) == len(cases) * len(METHODS)
    summary = summarize(records)
    write_csv(args.output / "metrics.csv", records)
    write_csv(args.output / "summary.csv", summary)
    plot_summary(summary, args.output / "sr-blur-sweep.pdf")
    protocol = {"radii_in_hr_pixels": RADII, "scale": SCALE, "noise_std_8bit": 6, "noise_seeds": SEEDS,
                "jpeg_quality": 35, "jpeg_subsampling": "4:2:0", "torch": str(torch.__version__),
                "device": str(device), "weights": hashes,
                "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                "metric_settings": "RGB 8-bit; crop 4 pixels; LPIPS AlexNet [-1,1]",
                "aggregation": "average seeds per image, then average three image means"}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

