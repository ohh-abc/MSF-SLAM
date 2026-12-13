#!/usr/bin/env python3
"""Build held-out RGB frames and fixed reference prompts for GPU comparisons."""
import argparse,json
from pathlib import Path
import numpy as np
from quantize_models import ROOT,cpu_session,read_image,prompt_box


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('evaluation_results/quantization/frames.json'))
    p.add_argument('--calibration',type=Path,default=Path('models/quantized/dg_yolo_int8.onnx.json'))
    args=p.parse_args()
    metadata=json.loads((ROOT/args.calibration).read_text())
    calibration={(ROOT/image).resolve() for image in metadata['calibration_images']}
    datasets=sorted({path.parent for path in calibration})
    reference=cpu_session(ROOT/'models/dg_yolo.onnx')
    frames=[]
    for directory in datasets:
        images=sorted(p for p in directory.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg'} and p.resolve() not in calibration)
        for index in np.linspace(0,len(images)-1,4,dtype=int):
            image=read_image(images[index])
            box=prompt_box(image,reference)
            box=np.array([np.floor(box[0]),np.floor(box[1]),np.ceil(box[2]),np.ceil(box[3])],dtype=int)
            frames.append({'image':str(images[index].relative_to(ROOT)),'box':box.tolist()})
    output=ROOT/args.output
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({'frames':frames,'calibration_disjoint':True,'prompt_source':'FP32 Dg-YOLO highest-confidence box; empty frames use a central ROI'},indent=2)+'\n')
    print(f'Saved {len(frames)} held-out frames: {output}')


if __name__=='__main__':
    main()
