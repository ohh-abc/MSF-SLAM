#!/usr/bin/env python3
"""Calibrate static INT8 and generate mixed FP16 YOLO/SAM2 deployment candidates.

All public inputs/outputs remain float32 for the existing C++ frontend. SAM2
mask decoder calibration uses real encoder features and original-image boxes.
Models are staged and checked before installation; source models stay intact.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static,
)
from onnxruntime.transformers.float16 import convert_float_to_float16, DEFAULT_OP_BLOCK_LIST
from onnxruntime.transformers.onnx_model import OnnxModel

ROOT = Path(__file__).resolve().parents[1]


def cpu_session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 2, 1
    return ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])


def preprocess(bgr, height, width, kind):
    if kind == 'yolo':
        scale = min(width / bgr.shape[1], height / bgr.shape[0])
        w = min(width, int(np.floor(bgr.shape[1] * scale + 0.5)))
        h = min(height, int(np.floor(bgr.shape[0] * scale + 0.5)))
        left, top = (width - w) // 2, (height - h) // 2
        bgr = cv2.copyMakeBorder(cv2.resize(bgr, (w, h)), top, height-h-top,
                                left, width-w-left, cv2.BORDER_CONSTANT, value=(114,114,114))
    else:
        bgr = cv2.resize(bgr, (width, height))
    x = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    if kind == 'yolo':
        x /= 255.0
    else:
        x = (x - np.array([123.675,116.28,103.53], np.float32)) / np.array([58.395,57.12,57.375], np.float32)
    return np.ascontiguousarray(x.transpose(2,0,1)[None])


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f'Cannot decode calibration image: {path}')
    return image


class ImageReader(CalibrationDataReader):
    def __init__(self, model, images, kind):
        inp = cpu_session(model).get_inputs()[0]
        self.name = inp.name
        self.height, self.width = map(int, inp.shape[2:])
        self.images, self.kind, self.index = images, kind, 0

    def get_next(self):
        if self.index == len(self.images):
            return None
        path = self.images[self.index]
        self.index += 1
        if self.index == 1 or self.index % 8 == 0:
            print(f'{self.kind} calibration {self.index}/{len(self.images)}', flush=True)
        return {self.name: preprocess(read_image(path), self.height, self.width, self.kind)}

    def rewind(self):
        self.index = 0


def prompt_box(image, session):
    """Use the most confident real Dg-YOLO box; empty frames use a central ROI."""
    inp = session.get_inputs()[0]
    h, w = map(int, inp.shape[2:])
    raw = session.run(None, {inp.name: preprocess(image, h, w, 'yolo')})[0][0]
    scores = raw[4:].max(axis=0)
    index = int(scores.argmax())
    if scores[index] > 0.15:
        cx, cy, bw, bh = raw[:4,index]
        scale = min(w / image.shape[1], h / image.shape[0])
        left = (w-int(np.floor(image.shape[1]*scale+0.5)))//2
        top = (h-int(np.floor(image.shape[0]*scale+0.5)))//2
        box = np.array([cx-bw/2-left,cy-bh/2-top,cx+bw/2-left,cy+bh/2-top],np.float32)/scale
        box[::2] = np.clip(box[::2],0,image.shape[1])
        box[1::2] = np.clip(box[1::2],0,image.shape[0])
        if box[2]>box[0] and box[3]>box[1]:
            return box
    return np.array([.2*image.shape[1],.1*image.shape[0],.8*image.shape[1],.9*image.shape[0]],np.float32)


class DecoderReader(CalibrationDataReader):
    def __init__(self, encoder, yolo, images):
        self.encoder, self.yolo = cpu_session(encoder), cpu_session(yolo)
        self.images, self.index = images, 0
        self.name = self.encoder.get_inputs()[0].name

    def get_next(self):
        if self.index == len(self.images):
            return None
        image = read_image(self.images[self.index])
        self.index += 1
        if self.index == 1 or self.index % 8 == 0:
            print(f'sam2 decoder calibration {self.index}/{len(self.images)}', flush=True)
        features = self.encoder.run(['pix_feat','high_res_feat0','high_res_feat1'],
                                    {self.name: preprocess(image,1024,1024,'sam2')})
        box = prompt_box(image, self.yolo).reshape(1,2,2)
        box[:,:,0] *= 1024/image.shape[1]
        box[:,:,1] *= 1024/image.shape[0]
        return {'point_coords':box, 'point_labels':np.array([[2,3]],np.float32),
                'image_embed':features[0], 'high_res_feats_0':features[1], 'high_res_feats_1':features[2]}

    def rewind(self):
        self.index = 0


def quantized_nodes(model, kind, exclusions):
    """Keep learned deformable sampling and attention-score products in FP32."""
    constants = {i.name for i in model.graph.initializer}
    constants.update(n.output[0] for n in model.graph.node if n.op_type == 'Constant')
    selected, skipped = [], []
    for node in model.graph.node:
        if node.op_type not in {'Conv','MatMul','Gemm'}:
            continue
        sensitive = any(re.search(pattern,node.name) for pattern in exclusions)
        if kind == 'yolo':
            sensitive |= bool(re.search(r'/dcn/(offset|mask)/|/spatial_align/(offset|mask)/|/dfl/|/cv[23]\.\d+/[^/]*2/Conv$',node.name))
        else:
            # Attention QK/AV products have no constant weights: retain their range.
            sensitive |= node.op_type in {'MatMul','Gemm'} and node.input[1] not in constants
            if kind == 'sam2-decoder':
                sensitive |= bool(re.search(r'hypernetworks|iou_prediction|obj_score|^/pe_layer/|^/MatMul$',node.name))
        (skipped if sensitive else selected).append(node.name)
    if not selected:
        raise ValueError('No eligible static-weight layers to quantize')
    return selected, skipped


def select_images(datasets, count):
    if count < len(datasets):
        raise ValueError('--samples must be at least the number of datasets')
    images = []
    for i,dataset in enumerate(datasets):
        directory = ROOT / dataset
        rgb = directory/'rgb' if (directory/'rgb').is_dir() else directory
        candidates = sorted(p for p in rgb.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg'})
        if not candidates:
            raise ValueError(f'No RGB images in {rgb}')
        n = count//len(datasets) + (i < count%len(datasets))
        # Midpoints leave endpoint/interleaved frames available for held-out checks.
        indices = np.floor((np.arange(min(n,len(candidates)))+.5)*len(candidates)/min(n,len(candidates))).astype(int)
        images.extend(candidates[index] for index in indices)
    return list(dict.fromkeys(images))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', nargs='+', default=['dataset/rgbd_bonn_person_tracking2','dataset/rgbd_bonn_crowd2','dataset/rgbd_dataset_freiburg3_walking_xyz'])
    parser.add_argument('--samples',type=int,default=48)
    parser.add_argument('--model',choices=['yolo','sam2','sam2-encoder','sam2-decoder','all'],default='all')
    parser.add_argument('--precision',choices=['int8','fp16','both'],default='int8')
    parser.add_argument('--method',choices=['minmax','percentile'],default='minmax')
    parser.add_argument('--yolo-input',type=Path,default=Path('models/dg_yolo.onnx'))
    parser.add_argument('--yolo-output',type=Path)
    parser.add_argument('--sam2-encoder',type=Path,default=Path('models/image_encoder.onnx'))
    parser.add_argument('--sam2-decoder',type=Path,default=Path('models/image_decoder.onnx'))
    parser.add_argument('--output-dir',type=Path,default=Path('models/quantized'))
    parser.add_argument('--exclude-node',action='append',default=[],help='Regex for extra INT8-sensitive node exclusions')
    args = parser.parse_args()
    images = select_images(args.dataset,args.samples)
    directory = ROOT / args.output_dir
    directory.mkdir(parents=True,exist_ok=True)
    jobs = []
    if args.model in {'yolo','all'}:
        jobs.append(('yolo',ROOT/args.yolo_input))
    if args.model in {'sam2','sam2-encoder','all'}:
        jobs.append(('sam2-encoder',ROOT/args.sam2_encoder))
    if args.model in {'sam2','sam2-decoder','all'}:
        jobs.append(('sam2-decoder',ROOT/args.sam2_decoder))
    for kind,source in jobs:
        original = onnx.load(str(source))
        for precision in (['int8','fp16'] if args.precision=='both' else [args.precision]):
            output = ROOT/args.yolo_output if kind=='yolo' and args.yolo_output and precision=='int8' else directory/f'{source.stem}_{precision}.onnx'
            if output.resolve()==source.resolve():
                raise ValueError('Output must differ from the source model')
            output.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.quant_',dir=output.parent) as staging:
                artifact = Path(staging)/output.name
                selected,skipped = [],[]
                if precision == 'int8':
                    selected,skipped = quantized_nodes(original,kind,args.exclude_node)
                    reader = DecoderReader(ROOT/args.sam2_encoder,ROOT/args.yolo_input,images) if kind=='sam2-decoder' else ImageReader(source,images,'yolo' if kind=='yolo' else 'sam2')
                    print(f'Quantizing {source.name}: {len(selected)} layers, {len(skipped)} excluded',flush=True)
                    quantize_static(str(source),str(artifact),reader,quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,
                        per_channel=True,nodes_to_quantize=selected,
                        calibrate_method=CalibrationMethod.MinMax if args.method=='minmax' else CalibrationMethod.Percentile,
                        extra_options={'ActivationSymmetric':True,'WeightSymmetric':True,'QuantizeBias':False,
                                       'CalibPercentile':99.99})
                else:
                    # Preserve normalization, softmax and DCNv3 interpolation in FP32.
                    mixed = convert_float_to_float16(original,keep_io_types=True,
                        op_block_list=list(set(DEFAULT_OP_BLOCK_LIST+['LayerNormalization','Softmax','GridSample','ReduceMean','Sqrt'])))
                    ordered = OnnxModel(mixed)
                    ordered.topological_sort()
                    onnx.save(ordered.model,str(artifact))
                onnx.checker.check_model(str(artifact))
                session = cpu_session(artifact)
                if any(i.type!='tensor(float)' for i in session.get_inputs()+session.get_outputs()):
                    raise ValueError('C++ inference requires float32 public tensors')
                info = {'source':str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
                        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                        'artifact_sha256':hashlib.sha256(artifact.read_bytes()).hexdigest(),
                        'precision':precision,'format':'QDQ S8S8 per-channel' if precision=='int8' else 'mixed FP16; FP32 IO and sensitive operators',
                        'quantized_nodes':selected,'excluded_nodes':skipped,
                        'calibration_method':args.method if precision=='int8' else None,
                        'calibration_images':[str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in images] if precision=='int8' else [],
                        'onnxruntime':ort.__version__,'status':'generated_requires_accuracy_and_gpu_benchmark'}
                os.replace(artifact,output)
                Path(f'{output}.json').write_text(json.dumps(info,indent=2)+'\n')
                print(f'Installed candidate {output} ({output.stat().st_size/2**20:.2f} MiB)',flush=True)


if __name__=='__main__':
    main()
