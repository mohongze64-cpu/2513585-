import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean

import lpips
import numpy as np
from PIL import Image
from skimage import data
from spandrel import ModelLoader
import torch

from sr_experiment import BICUBIC, MODELS, SCALE, metrics, tensor

SEEDS = (8151, 8152)
SETTINGS = ("before", "after_same", "after_matched")
METHODS = ("Bicubic", *MODELS)
SIGMA = 6.0


def resize_rgb(array, size):
    return np.stack([np.asarray(Image.fromarray(array[:, :, c]).resize(size, BICUBIC))
                     for c in range(3)], axis=-1)


def rms(array):
    return float(np.sqrt(np.mean(array ** 2)))


def adjacent_correlation(array):
    left = array[:, :-1, :].ravel()
    right = array[:, 1:, :].ravel()
    return float(np.corrcoef(left, right)[0, 1])


def to_jpeg(array):
    image = Image.fromarray(np.rint(np.clip(array, 0, 255)).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=35, subsampling=2)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def load_references(records):
    result = {}
    for name in ("text", "lines", "texture"):
        path = records / f"{name}_bicubic" / "reference.png"
        with Image.open(path) as im:
            result[name] = im.convert("RGB")
    result["astronaut"] = Image.fromarray(data.astronaut()).crop((64, 64, 448, 448))
    result["cat"] = Image.fromarray(data.chelsea()).crop((75, 0, 375, 300))
    assert all(n % SCALE == 0 for im in result.values() for n in im.size)
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perceptual = lpips.LPIPS(net="alex").eval().to(device)
    cases, noise_rows = [], []
    for index, (name, reference) in enumerate(load_references(args.records).items()):
        pixels = np.asarray(reference, dtype=np.float32)
        size = tuple(n // SCALE for n in reference.size)
        clean = resize_rgb(pixels, size)
        for seed in SEEDS:
            random = np.random.default_rng(np.random.SeedSequence([seed, index]))
            noise_high = random.normal(0, SIGMA, pixels.shape).astype(np.float32)
            noise_low = random.normal(0, 1, clean.shape).astype(np.float32)
            noise_low -= noise_low.mean()
            noise_before = resize_rgb(pixels + noise_high, size) - clean
            fields = (noise_before, noise_low * (SIGMA / rms(noise_low)),
                      noise_low * (rms(noise_before) / rms(noise_low)))
            for setting, field in zip(SETTINGS, fields):
                folder = args.output / f"{name}_{seed}_{setting}"
                folder.mkdir(exist_ok=True)
                low = to_jpeg(clean + field)
                reference.save(folder / "reference.png")
                low.save(folder / "input.png")
                np.save(folder / "noise_prejpeg.npy", field)
                cases.append((name, seed, setting, folder, reference, low))
                noise_rows.append({"sample": name, "seed": seed, "setting": setting,
                                   "lr_noise_rms_prejpeg": rms(field),
                                   "horizontal_adjacent_correlation_prejpeg": adjacent_correlation(field)})
    rows = []
    hashes = {}
    with torch.inference_mode():
        for method in METHODS:
            model = None
            if method != "Bicubic":
                weight = args.weights / MODELS[method]
                with weight.open("rb") as stream:
                    hashes[method] = hashlib.file_digest(stream, "sha256").hexdigest()
                model = ModelLoader().load_from_file(weight).to(device).eval()
                assert model.scale == SCALE
            for name, seed, setting, folder, reference, low in cases:
                if model is None:
                    pred = low.resize(reference.size, BICUBIC)
                else:
                    image = model(tensor(low, device)).squeeze(0).permute(1, 2, 0).cpu().numpy()
                    pred = Image.fromarray(np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8))
                assert pred.size == reference.size
                pred.save(folder / f"{method}.png")
                values = metrics(reference, pred, perceptual, device)
                assert all(np.isfinite(values))
                rows.append({"sample": name, "seed": seed, "setting": setting, "method": method,
                             **{k: round(v, 6) for k, v in zip(("psnr", "ssim", "lpips"), values)}})
            del model
            print(method, len(cases), flush=True)
    assert len(rows) == 120 and len(noise_rows) == 30
    summary = []
    for method in METHODS:
        for setting in SETTINGS:
            group = [r for r in rows if r["method"] == method and r["setting"] == setting]
            summary.append({"method": method, "setting": setting, "n": len(group),
                            **{k: mean(r[k] for r in group) for k in ("psnr", "ssim", "lpips")}})
    write_csv(args.output / "metrics.csv", rows)
    write_csv(args.output / "noise.csv", noise_rows)
    write_csv(args.output / "summary.csv", summary)
    protocol = {"scale": SCALE, "jpeg_quality": 35, "jpeg_subsampling": "4:2:0", "seeds": SEEDS,
                "base_noise_rms": SIGMA, "weights_sha256": hashes, "settings": SETTINGS,
                "references": {"astronaut": "skimage.data.astronaut crop [64,64,448,448]",
                               "cat": "skimage.data.chelsea crop [75,0,375,300]",
                               "others": "reference PNGs from the first experiment"},
                "quantization": "float bicubic per channel, clip and round once before JPEG",
                "noise_summary": "across all RGB values before clipping, rounding and JPEG",
                "metric_settings": "RGB 8-bit; crop 4 pixels; LPIPS AlexNet [-1,1]",
                "device": str(device), "torch": str(torch.__version__)}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

