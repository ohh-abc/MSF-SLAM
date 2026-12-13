#!/usr/bin/env python3
"""Compare fixed-prompt masks and class-aware boxes against the FP32 baseline."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np


def iou(a,b):
    left,top=max(a[0],b[0]),max(a[1],b[1])
    right,bottom=min(a[2],b[2]),min(a[3],b[3])
    intersection=max(0,right-left)*max(0,bottom-top)
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union else 1.0


def compare(reference,candidate):
    mask_ious,box_ious,score_errors=[],[],[]
    matched=total_reference=total_candidate=0
    if [f['image'] for f in reference['frames']] != [f['image'] for f in candidate['frames']]:
        raise ValueError('Frame sets must be identical')
    for ref,new in zip(reference['frames'],candidate['frames']):
        a,b=cv2.imread(ref['mask'],0),cv2.imread(new['mask'],0)
        if a is None or b is None or a.shape!=b.shape:
            raise ValueError('Missing mask or mismatched output shape')
        union=np.count_nonzero((a>0)|(b>0))
        mask_ious.append(float(np.count_nonzero((a>0)&(b>0))/union) if union else 1.0)
        total_reference+=len(ref['detections'])
        total_candidate+=len(new['detections'])
        available=set(range(len(new['detections'])))
        pairs=sorted([(iou(r['box'],n['box']),i,j) for i,r in enumerate(ref['detections']) for j,n in enumerate(new['detections']) if r['class_id']==n['class_id']],reverse=True)
        used=set()
        for overlap,i,j in pairs:
            if overlap<.5 or i in used or j not in available:
                continue
            used.add(i);available.remove(j);matched+=1
            box_ious.append(overlap)
            score_errors.append(abs(ref['detections'][i]['score']-new['detections'][j]['score']))
    precision=matched/total_candidate if total_candidate else float(total_reference==0)
    recall=matched/total_reference if total_reference else 1.0
    mean_mask=float(np.mean(mask_ious))
    minimum_mask=min(mask_ious)
    mean_box=float(np.mean(box_ious)) if box_ious else float(total_reference==0)
    accuracy_pass=mean_mask>=.97 and minimum_mask>=.9 and precision>=.95 and recall>=.95 and mean_box>=.9
    return {'mask_iou_mean':mean_mask,'mask_iou_min':minimum_mask,'mask_iou_per_frame':mask_ious,
            'reference_detection_count':total_reference,'candidate_detection_count':total_candidate,
            'box_match_precision':precision,'box_match_recall':recall,'matched_box_iou_mean':mean_box,
            'matched_confidence_mae':float(np.mean(score_errors)) if score_errors else None,
            'output_consistency_passed':accuracy_pass,
            'speedup':reference['single_prompt_pipeline']['mean_ms']/candidate['single_prompt_pipeline']['mean_ms'],
            'pipeline_mean_ms':candidate['single_prompt_pipeline']['mean_ms'],
            'stage_mean_ms':{key:candidate[key]['mean_ms'] for key in ['yolo','sam2_encoder','sam2_decoder']}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--candidates',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    baseline=json.loads(args.baseline.read_text())
    report={'baseline':str(args.baseline),'baseline_mean_ms':baseline['single_prompt_pipeline']['mean_ms'],
            'thresholds':{'mask_iou_mean':.97,'mask_iou_min':.9,'box_precision_and_recall':.95,'matched_box_iou_mean':.9},
            'scope':'12 held-out Bonn/TUM RGB frames, FP32 output consistency; no detection/mask ground truth or SLAM ATE evaluation',
            'candidates':{str(path):compare(baseline,json.loads(path.read_text())) for path in args.candidates}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
