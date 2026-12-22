import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import lpips
from skimage import data
from spandrel import ModelLoader
from sr_experiment import MODELS, BICUBIC, degrade, metrics, tensor

SAMPLES = ['brick', 'grass', 'gravel', 'rocket', 'camera', 'coins', 'moon', 'hubble_deep_field']

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    perceptual = lpips.LPIPS(net='alex').to(device).eval()
    protocol = {'samples': {}, 'models': {}, 'device': str(device), 'torch': torch.__version__, 'crop_size': 256, 'scale': 4, 'compound': {'blur_radius': 2, 'noise_std': 6, 'jpeg_quality': 35, 'subsampling': '4:2:0'}, 'metrics': '8-bit RGB crop 4 px, LPIPS AlexNet'}
    if device.type == 'cuda':
        protocol['gpu'] = torch.cuda.get_device_name(device)
    cases = []
    for i, name in enumerate(SAMPLES):
        image = Image.fromarray(getattr(data, name)()).convert('RGB')
        assert min(image.size) >= 256, (name, image.size)
        x, y = (image.width-256)//2, (image.height-256)//2
        box = (x,y,x+256,y+256)
        ref = image.crop(box)
        protocol['samples'][name] = {'source': f'skimage.data.{name}()', 'source_size': image.size, 'crop_xyxy': box, 'seed': 9201+i}
        for tag in ['bicubic','compound']:
            low = degrade(ref, tag=='compound', 9201+i)
            case = out / f'{name}_{tag}'
            case.mkdir(exist_ok=True)
            ref.save(case/'reference.png'); low.save(case/'input.png')
            low.resize(ref.size,BICUBIC).save(case/'Bicubic.png')
            cases.append((name,tag,ref,low,case))
    with torch.inference_mode():
        for method, filename in MODELS.items():
            path = args.weights/filename
            with path.open('rb') as handle:
                protocol['models'][method] = {'file': filename, 'sha256': hashlib.file_digest(handle,'sha256').hexdigest()}
            model = ModelLoader().load_from_file(path).to(device).eval()
            assert model.scale == 4
            for name,tag,ref,low,case in cases:
                arr = model(tensor(low,device)).squeeze(0).permute(1,2,0).cpu().numpy()
                result=Image.fromarray(np.rint(np.clip(arr,0,1)*255).astype(np.uint8))
                assert result.size == ref.size
                result.save(case/f'{method}.png')
            print(method, len(cases), 'completed', flush=True)
            del model
        with (out/'metrics.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream); writer.writerow(['sample','degradation','method','psnr','ssim','lpips'])
            for name,tag,ref,low,case in cases:
                for method in ['Bicubic',*MODELS]:
                    score=metrics(ref,Image.open(case/f'{method}.png').convert('RGB'),perceptual,device)
                    assert np.isfinite(score).all()
                    writer.writerow([name,tag,method,*[round(s,6) for s in score]])
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print('Saved',len(cases)*4,'metrics rows',flush=True)

if __name__=='__main__':
    main()
