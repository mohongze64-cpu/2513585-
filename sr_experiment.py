import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
from skimage import data
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import lpips
from spandrel import ModelLoader

MODELS = {
    "ESRGAN": "ESRGAN.pth",
    "BSRGAN": "BSRGAN.pth",
    "Real-ESRGAN": "RealESRGAN_x4plus.pth",
}
REAL_FILES = ("00003.png", "0014.jpg", "0030.jpg")
SCALE = 4
BICUBIC = Image.Resampling.BICUBIC


def tensor(image, device):
    array = np.asarray(image, dtype=np.float32) / 255
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)


def reference_images():
    text = Image.new("RGB", (384, 384), "#f1ede5")
    pen = ImageDraw.Draw(text)
    for index in range(12):
        font = ImageFont.truetype("arial.ttf", 11 + 2 * (index % 5))
        pen.text((33, 36 + 27 * index), f"South Gate / Room {104 + index} / 4X", font=font, fill="#302822")
    lines = Image.new("RGB", (384, 384), "#e9e1d6")
    pen = ImageDraw.Draw(lines)
    for index in range(44):
        offset = index * 11
        pen.line([(0, offset), (383, offset - 60)], "#544f59", width=1 + index % 3)
        pen.line([(offset, 0), (offset - 40, 383)], "#988883", width=1 + index % 2)
    texture = Image.fromarray(data.coffee()).convert("RGB").crop((104, 8, 488, 392))
    return {"text": text, "lines": lines, "texture": texture}


def degrade(image, compound, seed):
    size = tuple(dimension // SCALE for dimension in image.size)
    if not compound:
        return image.resize(size, BICUBIC)
    blurred = image.filter(ImageFilter.GaussianBlur(radius=2.0)).resize(size, BICUBIC)
    noise = np.random.default_rng(seed).normal(0, 6, np.asarray(blurred).shape)
    noisy = Image.fromarray(np.rint(np.clip(np.asarray(blurred) + noise, 0, 255)).astype(np.uint8))
    stream = io.BytesIO()
    noisy.save(stream, format="JPEG", quality=35, subsampling=2)
    stream.seek(0)
    return Image.open(stream).convert("RGB")


def metrics(reference, prediction, perceptual, device):
    assert reference.size == prediction.size, (reference.size, prediction.size)
    a, b = np.asarray(reference)[4:-4, 4:-4], np.asarray(prediction)[4:-4, 4:-4]
    return (peak_signal_noise_ratio(a, b, data_range=255),
            structural_similarity(a, b, data_range=255, channel_axis=2),
            float(perceptual(tensor(a, device) * 2 - 1, tensor(b, device) * 2 - 1).item()))


def compare_sheet(path, examples):
    panels = 5
    side, header, gap, label = 138, 28, 6, 78
    image = Image.new("RGB", (label + panels * (side + gap), header + len(examples) * (side + gap)), "white")
    pen = ImageDraw.Draw(image)
    font = ImageFont.truetype("arial.ttf", 13)
    names = ("Reference", "Bicubic", *MODELS) if examples[0][1] is not None else ("Input*", "Bicubic", *MODELS)
    for index, name in enumerate(names):
        pen.text((label + index * (side + gap), 6), name, fill="#20252c", font=font)
    for row, (name, ref, low, predictions) in enumerate(examples):
        y = header + row * (side + gap)
        pen.text((2, y + 6), name, fill="#20252c", font=font)
        if ref is None:
            ref = low.resize(predictions["Bicubic"].size, Image.Resampling.NEAREST)
        left, top = ((n - 144) // 2 for n in ref.size)
        box = (left, top, left + 144, top + 144)
        for column, current in enumerate((ref, *predictions.values())):
            image.paste(current.crop(box).resize((side, side), Image.Resampling.LANCZOS),
                        (label + column * (side + gap), y))
    image.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--real-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)
    perceptual = lpips.LPIPS(net="alex").to(device).eval()
    metadata = {"device": str(device), "torch": torch.__version__, "models": {},
                "compound": {"blur_radius": 2.0, "scale": 4, "noise_std": 6,
                             "seeds": [2401, 2402, 2403], "jpeg_quality": 35, "subsampling": "4:2:0"},
                "metrics": "8-bit RGB, data range 255, crop 4 px, LPIPS AlexNet on [-1,1]",
                "sources": {"text": "generated with Windows Arial",
                            "lines": "generated line chart", "texture": "scikit-image data.coffee crop (104,8,488,392)",
                            "real": "https://github.com/xinntao/Real-ESRGAN/tree/master/inputs"}}
    if device.type == "cuda":
        metadata["gpu"] = torch.cuda.get_device_name(device)
    synthetic = []
    for index, (name, reference) in enumerate(reference_images().items()):
        if args.pilot and index > 0:
            break
        for compound in (False, True):
            tag = "compound" if compound else "bicubic"
            synthetic.append((name, tag, reference, degrade(reference, compound, 2401 + index)))
    real = []
    if not args.pilot:
        for name in REAL_FILES:
            image = Image.open(args.real_inputs / name).convert("RGB")
            cx, cy = image.width // 2, image.height // 2
            half = min(72, cx, cy)
            assert half >= 18, name
            real.append((Path(name).stem, "real", None, image.crop((cx - half, cy - half, cx + half, cy + half))))
    cases = synthetic + real
    outputs = {}
    for name, tag, reference, low in cases:
        target_size = tuple(n * SCALE for n in low.size)
        outputs[name, tag] = {"Bicubic": low.resize(target_size, BICUBIC)}
        case_dir = args.output / f"{name}_{tag}"
        case_dir.mkdir(exist_ok=True)
        low.save(case_dir / "input.png")
        if reference:
            reference.save(case_dir / "reference.png")
    with torch.inference_mode():
        for method, filename in MODELS.items():
            path = args.weights / filename
            metadata["models"][method] = {"file": filename, "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest()}
            model = ModelLoader().load_from_file(path).to(device).eval()
            assert model.scale == SCALE, (method, model.scale)
            for name, tag, _, low in cases:
                result = model(tensor(low, device)).squeeze(0).permute(1, 2, 0).cpu().numpy()
                result = Image.fromarray(np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8))
                assert result.size == outputs[name, tag]["Bicubic"].size, (name, method, result.size)
                outputs[name, tag][method] = result
            print("Verified", method, len(cases), "inputs", flush=True)
            del model
        with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(("sample", "degradation", "method", "psnr", "ssim", "lpips"))
            for name, tag, reference, low in cases:
                for method, result in outputs[name, tag].items():
                    result.save(args.output / f"{name}_{tag}" / f"{method}.png")
                    if reference:
                        scores = metrics(reference, result, perceptual, device)
                        assert all(np.isfinite(scores)), (name, tag, method, scores)
                        writer.writerow((name, tag, method, *(round(score, 6) for score in scores)))
    (args.output / "protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    compare_sheet(args.output / "sr-synthetic.png",
                  [(name, ref, low, outputs[name, tag]) for name, tag, ref, low in synthetic if tag == "compound"])
    if real:
        compare_sheet(args.output / "sr-real.png",
                      [(name, ref, low, outputs[name, tag]) for name, tag, ref, low in real])


if __name__ == "__main__":
    main()

