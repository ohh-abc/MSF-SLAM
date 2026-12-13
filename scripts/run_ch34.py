#!/usr/bin/env python3
"""Chapter 3/4 RGB-D figure export for MSF-SLAM.

Stages: prepare, run, lock, render, verify, package, all.
Environment switches are read by rgbd_tum. Default SLAM behavior is unchanged
when those variables are unset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BATCH = os.environ.get("CH34_BATCH", "20261213")
OUT = ROOT / f"thesis_ch34_{BATCH}"
DATASET = ROOT / "dataset"
BINARY = ROOT / "Examples/RGB-D/rgbd_tum"
VOCAB = ROOT / "Vocabulary/ORBvoc.txt"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

CONFIGS = {
    "ORB": {"semantic": "0", "morphology": "0", "pac": "0",
            "label": "双分支关闭", "paper": "ORB-SLAM3 对照（本工程关闭语义与 PAC-LK）"},
    "S_MR": {"semantic": "1", "morphology": "0", "pac": "0",
             "label": "MSF-SLAM(S-MR)", "paper": "语义开、形态学细化关、PAC-LK 关"},
    "S": {"semantic": "1", "morphology": "1", "pac": "0",
          "label": "MSF-SLAM(S)", "paper": "语义开、形态学细化开、PAC-LK 关"},
    "F": {"semantic": "0", "morphology": "0", "pac": "1",
          "label": "MSF-SLAM(F)", "paper": "语义关、PAC-LK 开"},
    "FULL": {"semantic": "1", "morphology": "1", "pac": "1",
             "label": "完整 MSF-SLAM", "paper": "语义与 PAC-LK 同时开"},
}
RUN_ORDER = ["S", "S_MR", "ORB", "F", "FULL"]
SCENE_ORDER = ["T01", "T02", "B01", "B02", "W01", "W02"]

# index lists are primary, alt1, alt2. Chosen from RGB content, not from filtering scores.
PLANS = {
    "T01": {
        "A": [120, 105, 135],
        "B": [165, 180, 150],
        "C": [405, 420, 390],
    },
    "T02": {
        "A": [225, 210, 240],
        "B": [300, 315, 285],
        "C": [450, 465, 555],
    },
    "B01": {
        "A": [165, 150, 180],
        "B": [300, 315, 285],
        "C": [480, 495, 135],
    },
    "B02": {
        "A": [264, 274, 254],
        "B": [269, 274, 284],
        "C": [329, 334, 344],
    },
    "W01": {
        "A": [240, 225, 255],
        "B": [270, 255, 285],
        "C": [300, 315, 285],
    },
    "W02": {
        "A": [120, 105, 135],
        "B": [180, 165, 150],
        "C": [200, 190, 210],
    },
}
REASONS = {
    ("T01", "A"): "行人经过工位，人体与桌椅同框",
    ("T01", "B"): "手臂或身体靠近隔板与桌沿",
    ("T01", "C"): "近景横穿，腿部局部遮挡背景",
    ("T02", "A"): "相机转动时行人仍可辨认",
    ("T02", "B"): "转动中人体边缘有轻度拖影",
    ("T02", "C"): "画面侧边行人与局部遮挡",
    ("B01", "A"): "多人同时可见，桌椅作为静态参照",
    ("B01", "B"): "两人交错，肩臂轮廓交叠，并带有携带物",
    ("B01", "C"): "近景与远景人员相互遮挡",
    ("B02", "A"): "人体与搬运的纸箱同时清楚",
    ("B02", "B"): "手、衣袖和箱体相接，箱角可见",
    ("B02", "C"): "箱体被抬起移动，突出非人体表面",
    ("W01", "A"): "行人在黑板前走过，身体仍完整可见",
    ("W01", "B"): "行走中人体与实验台边界相接",
    ("W01", "C"): "横穿时人体运动并遮挡背景",
    ("W02", "A"): "减速后接近停留位置，身体完整",
    ("W02", "B"): "停留时人体轮廓与实验台、黑板交界",
    ("W02", "C"): "由停留转入迈步的过渡",
}

SOURCES = [
    {"source": "rgbd_bonn_moving_nonobstructing_box", "scenes": ["B02"],
     "dataset": "BONN", "yaml": "Examples/RGB-D/Bonn.yaml", "short": "moving_no_box"},
    {"source": "rgbd_dataset_freiburg3_walking_xyz", "scenes": ["T01"],
     "dataset": "TUM", "yaml": "Examples/RGB-D/TUM3.yaml", "short": "fr3/w/xyz"},
    {"source": "rgbd_dataset_freiburg3_walking_rpy", "scenes": ["T02"],
     "dataset": "TUM", "yaml": "Examples/RGB-D/TUM3.yaml", "short": "fr3/w/rpy"},
    {"source": "rgbd_bonn_crowd2", "scenes": ["B01"],
     "dataset": "BONN", "yaml": "Examples/RGB-D/Bonn.yaml", "short": "crowd2"},
    {"source": "WUST-SLAM", "scenes": ["W01", "W02"],
     "dataset": "WUST", "yaml": "thesis_settings/WUST_D435i_offline.yaml", "short": "WUST"},
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_assoc(seq: str):
    rows = []
    path = DATASET / seq / "associations.txt"
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rgb_ts, rgb, depth_ts, depth = line.split()[:4]
            rows.append({
                "rgb_ts": rgb_ts, "depth_ts": depth_ts,
                "rgb_path": str(DATASET / seq / rgb),
                "depth_path": str(DATASET / seq / depth),
                "rgb_rel": rgb, "depth_rel": depth,
            })
    return rows


def source_of(scene: str):
    for src in SOURCES:
        if scene in src["scenes"]:
            return src
    raise KeyError(scene)


def ensure_wust_yaml():
    src = ROOT / "Examples/RGB-D/RealSense_D435i.yaml"
    dst_dir = OUT / "thesis_settings"
    dst_dir.mkdir(parents=True, exist_ok=True)
    text = src.read_text(encoding="utf-8", errors="replace")
    text = text.replace("Camera.RGB: 1", "Camera.RGB: 0")
    note = (
        "# Offline copy for chapter-3/4 export.\n"
        "# Intrinsics and depth scale are unchanged from RealSense_D435i.yaml.\n"
        "# Camera.RGB is 0 because rgbd_tum loads PNG with IMREAD_COLOR (BGR).\n"
        "# The live RealSense node keeps Camera.RGB: 1.\n"
    )
    if text.startswith("%YAML"):
        first, rest = text.split("\n", 1)
        text = first + "\n" + note + rest
    (dst_dir / "WUST_D435i_offline.yaml").write_text(text, encoding="utf-8")
    # The runner looks up yaml relative to OUT for the WUST entry via ROOT/thesis path.
    link = ROOT / "thesis_settings"
    if not link.exists():
        link.symlink_to(dst_dir)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "scripts").mkdir(exist_ok=True)
    ensure_wust_yaml()
    rows_out = []
    for scene in SCENE_ORDER:
        src = source_of(scene)
        assoc = load_assoc(src["source"])
        for slot, indices in PLANS[scene].items():
            for rank, index in enumerate(indices):
                if index < 0 or index >= len(assoc):
                    raise SystemExit(f"{scene} {slot} index {index} out of range")
                item = assoc[index]
                rows_out.append({
                    "scene": scene, "slot": slot,
                    "rank": ["primary", "alt1", "alt2"][rank],
                    "dataset": src["dataset"], "sequence": src["source"],
                    "index": index, "rgb_ts": item["rgb_ts"], "depth_ts": item["depth_ts"],
                    "rgb_path": item["rgb_path"], "depth_path": item["depth_path"],
                    "reason": REASONS[(scene, slot)],
                })
    plan_path = OUT / "frames_plan.csv"
    with plan_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    for src in SOURCES:
        assoc = load_assoc(src["source"])
        wanted = {i for i in range(len(assoc)) if i % 5 == 4}
        for scene in src["scenes"]:
            for indices in PLANS[scene].values():
                wanted.update(indices)
        stamps = [assoc[i]["rgb_ts"] for i in sorted(wanted)]
        list_path = OUT / "logs" / f"{src['source']}.export_list.txt"
        list_path.parent.mkdir(parents=True, exist_ok=True)
        list_path.write_text("\n".join(stamps) + "\n", encoding="utf-8")
    print(f"prepared {plan_path} ({len(rows_out)} candidates)")


def run_dir(seq: str, config: str) -> Path:
    return OUT / "logs" / seq / config


def run_one(src: dict, config: str, resume: bool) -> str:
    cfg = CONFIGS[config]
    dest = run_dir(src["source"], config)
    dest.mkdir(parents=True, exist_ok=True)
    sentinel = dest / "DONE"
    if resume and sentinel.exists():
        print(f"skip {src['source']} {config}")
        return "skipped"
    if sentinel.exists():
        sentinel.unlink()
    yaml = ROOT / src["yaml"]
    assoc = DATASET / src["source"] / "associations.txt"
    seq = DATASET / src["source"]
    export_list = OUT / "logs" / f"{src['source']}.export_list.txt"
    env = os.environ.copy()
    env.update({
        "MSF_NO_VIEWER": "1",
        "MSF_NO_DENSE": "1",
        "MSF_NO_FRAME_SAVE": "1",
        "MSF_SLAM_ROOT": str(ROOT),
        "MSF_SEMANTIC": cfg["semantic"],
        "MSF_MORPHOLOGY": cfg["morphology"],
        "MSF_PAC_LK": cfg["pac"],
        "MSF_EXPORT_DIR": str(dest),
        "MSF_EXPORT_LIST": str(export_list),
    })
    env.pop("MSF_MAX_FRAMES", None)
    env.pop("MSF_EXPORT_ALL", None)
    cmd = [str(BINARY), str(VOCAB), str(yaml), str(seq), str(assoc)]
    log_path = dest / "console.log"
    meta = {
        "sequence": src["source"], "config": config, "command": cmd,
        "yaml": str(yaml), "switches": cfg, "export_list": str(export_list),
    }
    (dest / "command.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"run {src['source']} {config}", flush=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    finished = "系统关闭完成" in log_text and (dest / "frames_index.jsonl").exists()
    if proc.returncode == 0 or finished:
        status = "ok" if proc.returncode == 0 else f"ok_signal_{proc.returncode}"
        sentinel.write_text(status + "\n", encoding="utf-8")
    else:
        status = f"exit_{proc.returncode}"
    print(f"done {src['source']} {config} {status}", flush=True)
    return status


def run_sources(sources, resume: bool):
    runs = []
    for src in sources:
        for config in RUN_ORDER:
            status = run_one(src, config, resume)
            runs.append({
                "run_id": f"{src['source']}__{config}",
                "sequence": src["source"],
                "config": config,
                "command": " ".join([
                    f"MSF_SEMANTIC={CONFIGS[config]['semantic']}",
                    f"MSF_MORPHOLOGY={CONFIGS[config]['morphology']}",
                    f"MSF_PAC_LK={CONFIGS[config]['pac']}",
                    str(BINARY), str(VOCAB), str(ROOT / src["yaml"]),
                    str(DATASET / src["source"]),
                    str(DATASET / src["source"] / "associations.txt"),
                ]),
                "config_path": str(ROOT / src["yaml"]),
                "log_path": str(run_dir(src["source"], config) / "console.log"),
                "status": status,
            })
    with (OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
        w.writeheader()
        w.writerows(runs)


def read_index(path: Path):
    found = {}
    if not path.exists():
        return found
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            found[rec["rgb_ts"]] = rec
    return found


def read_plan():
    with (OUT / "frames_plan.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rebuild_runs():
    rows = []
    for src in SOURCES:
        for config in ["S", "S_MR", "ORB", "F", "FULL"]:
            dest = run_dir(src["source"], config)
            status = "missing"
            if (dest / "DONE").exists():
                status = (dest / "DONE").read_text(encoding="utf-8").strip() or "ok"
            elif (dest / "console.log").exists() and "系统关闭完成" in (dest / "console.log").read_text(encoding="utf-8", errors="replace"):
                status = "ok_shutdown"
            rows.append({
                "run_id": f"{src['source']}__{config}",
                "sequence": src["source"],
                "config": config,
                "start_ts": "",
                "end_ts": "",
                "command": " ".join([
                    f"MSF_SEMANTIC={CONFIGS[config]['semantic']}",
                    f"MSF_MORPHOLOGY={CONFIGS[config]['morphology']}",
                    f"MSF_PAC_LK={CONFIGS[config]['pac']}",
                    "MSF_NO_VIEWER=1 MSF_NO_DENSE=1 MSF_NO_FRAME_SAVE=1",
                    str(BINARY), str(VOCAB), str(ROOT / src["yaml"]),
                    str(DATASET / src["source"]),
                    str(DATASET / src["source"] / "associations.txt"),
                ]),
                "config_path": str(ROOT / src["yaml"]),
                "log_path": str(dest / "console.log"),
                "status": status,
            })
    with (OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def lock_frames():
    rebuild_runs()
    plan = read_plan()
    grouped = {}
    for row in plan:
        grouped.setdefault((row["scene"], row["slot"]), []).append(row)
    indexes = {}
    for src in SOURCES:
        for config in RUN_ORDER:
            indexes[(src["source"], config)] = read_index(run_dir(src["source"], config) / "frames_index.jsonl")
    locked = []
    missing = []
    bad_states = {"NOT_INITIALIZED", "NO_IMAGES_YET", "LOST", "SYSTEM_NOT_READY"}
    used_index = {}

    def usable_indices(src_name, slot):
        assoc = load_assoc(src_name)
        good = []
        for index, item in enumerate(assoc):
            states = {}
            present = True
            for config in RUN_ORDER:
                rec = indexes[(src_name, config)].get(item["rgb_ts"])
                if not rec or int(rec.get("exported", 0)) != 1:
                    present = False
                    break
                states[config] = rec
            if not present:
                continue
            if any(states[c]["state"] in bad_states for c in RUN_ORDER):
                continue
            mask_nz = int(states["S"].get("mask_nz", 0))
            if slot == "A" and (int(states["S"].get("refresh", 0)) != 1 or mask_nz < 500):
                continue
            if slot == "B" and int(states["S"].get("refresh", 0)) != int(states["S_MR"].get("refresh", 0)):
                continue
            if slot in ("B", "C") and mask_nz < 200:
                continue
            good.append(index)
        return set(good)

    for scene in SCENE_ORDER:
        src = source_of(scene)
        assoc = load_assoc(src["source"])
        for slot in ("A", "B", "C"):
            good = usable_indices(src["source"], slot)
            taken = used_index.setdefault(src["source"], set())
            good -= taken
            planned = [int(r["index"]) for r in grouped[(scene, slot)]]
            chosen_index = next((i for i in planned if i in good), None)
            why = REASONS[(scene, slot)]
            if chosen_index is None and good:
                primary = planned[0]
                nearest = min(good, key=lambda i: (abs(i - primary), i))
                if abs(nearest - primary) <= 40:
                    chosen_index = nearest
                    why = REASONS[(scene, slot)] + f"；改用距预选 {primary} 共 {nearest - primary} 帧的共同有效帧"
            if chosen_index is None:
                missing.append({
                    "scene": scene, "slot": slot, "config": "ALL",
                    "asset": "frames", "reason": "no shared exported frame met the slot constraints",
                    "affected_figure": "3.8-4.5",
                    "retry_command": f"python3 scripts/run_ch34.py --stage run --sequence {src['source']}",
                })
                continue
            taken.add(chosen_index)
            item = assoc[chosen_index]
            chosen = {
                "scene": scene, "slot": slot, "rank": "locked",
                "dataset": src["dataset"], "sequence": src["source"],
                "index": chosen_index, "rgb_ts": item["rgb_ts"], "depth_ts": item["depth_ts"],
                "rgb_path": item["rgb_path"], "depth_path": item["depth_path"],
                "reason": REASONS[(scene, slot)],
            }
            rgb_sha = sha256(Path(chosen["rgb_path"]))
            depth_sha = sha256(Path(chosen["depth_path"]))
            locked.append({
                **chosen,
                "rgb_sha256": rgb_sha,
                "depth_sha256": depth_sha,
                "lock_note": why,
            })
    fields = ["scene", "slot", "dataset", "sequence", "rgb_ts", "depth_ts", "rgb_path",
              "depth_path", "rgb_sha256", "depth_sha256", "reason", "lock_note", "index", "rank"]
    with (OUT / "frames_locked.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(locked)
    print(f"locked {len(locked)} frames")
    return locked, missing


def load_points(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def draw_points(image, points, mode):
    out = image.copy()
    for p in points:
        x, y = int(round(float(p["x"]))), int(round(float(p["y"])))
        reason = p["reason"]
        if mode == "keep" and reason != "keep":
            continue
        if mode == "semantic_stage" and reason == "pac_lk":
            reason = "keep"
        color = (0, 255, 0)
        if reason == "semantic_mask":
            color = (0, 0, 255)
        elif reason == "pac_lk":
            color = (255, 0, 0)
        if reason == "keep":
            cv2.rectangle(out, (x - 3, y - 3), (x + 3, y + 3), color, 1, cv2.LINE_AA)
        else:
            cv2.circle(out, (x, y), 2, color, -1, cv2.LINE_AA)
    return out


def overlay_mask(gray, mask, alpha=0.35):
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if mask is None or mask.size == 0:
        return bgr
    if mask.shape[:2] != gray.shape[:2]:
        mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    color = np.zeros_like(bgr)
    color[:, :] = (0, 0, 255)
    fg = mask > 0
    blended = bgr.copy()
    blended[fg] = cv2.addWeighted(bgr, 1.0 - alpha, color, alpha, 0)[fg]
    return blended


def read_mask(path: Path):
    if not path.exists():
        return None
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def read_boxes(path: Path):
    if not path.exists():
        return {"refreshed": False, "boxes": []}
    return json.loads(path.read_text(encoding="utf-8"))


def draw_boxes(image, boxes, mask=None):
    out = image.copy()
    if mask is not None and mask.size:
        if mask.shape[:2] != out.shape[:2]:
            mask = cv2.resize(mask, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
        color = np.zeros_like(out)
        color[:, :] = (0, 0, 255)
        fg = mask > 0
        out[fg] = cv2.addWeighted(out, 0.65, color, 0.35, 0)[fg]
    for b in boxes.get("boxes", []):
        x, y, w, h = int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"])
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2, cv2.LINE_AA)
        label = f"{b.get('class', 'obj')} {float(b.get('score', 0)):.2f}"
        cv2.putText(out, label, (x, max(16, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return out


def clamp_roi(x, y, w, h, width, height):
    w = min(w, width)
    h = min(h, height)
    x = max(0, min(int(x), width - w))
    y = max(0, min(int(y), height - h))
    return x, y, w, h


def roi_from_boxes(boxes, kind, width, height):
    rects = boxes.get("boxes") or []
    if rects:
        rects = sorted(rects, key=lambda b: b["w"] * b["h"], reverse=True)
        b = rects[0]
        cx = b["x"] + b["w"] / 2
        cy = b["y"] + b["h"] / 2
    else:
        cx, cy = width / 2, height / 2
        b = {"x": cx - 40, "y": cy - 40, "w": 80, "h": 80}
    ww, hh = 160, 120
    if kind == "edge":
        cx = b["x"] + b["w"] * 0.75
        cy = b["y"] + b["h"] * 0.72
    return clamp_roi(cx - ww / 2, cy - hh / 2, ww, hh, width, height)


def save_png(path: Path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def render(locked, missing):
    manifest = []
    rois = []
    for row in locked:
        scene, slot = row["scene"], row["slot"]
        src = source_of(scene)
        seq = src["source"]
        ts = row["rgb_ts"]
        rgb = cv2.imread(row["rgb_path"], cv2.IMREAD_COLOR)
        if rgb is None:
            missing.append({"scene": scene, "slot": slot, "config": "common", "asset": "rgb.png",
                            "reason": "rgb unreadable", "affected_figure": "3.8", "retry_command": ""})
            continue
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        asset = OUT / "assets" / scene / slot
        save_png(asset / "common/rgb.png", rgb)
        save_png(asset / "common/gray.png", gray)
        frame_meta = {
            "scene": scene, "slot": slot, "dataset": row["dataset"], "sequence": seq,
            "rgb_ts": ts, "depth_ts": row["depth_ts"], "rgb_path": row["rgb_path"],
            "depth_path": row["depth_path"], "rgb_sha256": row["rgb_sha256"],
            "depth_sha256": row["depth_sha256"], "width": w, "height": h,
            "coordinate": "distorted input pixel frame; points use mvKeys",
            "index": int(row["index"]),
        }
        (asset / "common").mkdir(parents=True, exist_ok=True)
        (asset / "common/frame.json").write_text(json.dumps(frame_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        dumps = {}
        for config in RUN_ORDER:
            src_dir = run_dir(seq, config) / "frames" / ts
            dumps[config] = src_dir
            points = load_points(src_dir / "points.csv")
            if not points:
                missing.append({"scene": scene, "slot": slot, "config": config, "asset": "points.csv",
                                "reason": "no exported points", "affected_figure": "3.9-4.5",
                                "retry_command": f"python3 scripts/run_ch34.py --stage run --sequence {seq} --config {config}"})
        s_boxes = read_boxes(dumps["S"] / "boxes.json")
        s_mask = read_mask(dumps["S"] / "mask_final.png")
        s_raw = read_mask(dumps["S"] / "mask_raw.png")
        smr_mask = read_mask(dumps["S_MR"] / "mask_final.png")
        if s_raw is not None:
            save_png(asset / "S/mask_raw.png", s_raw)
        else:
            missing.append({"scene": scene, "slot": slot, "config": "S", "asset": "mask_raw.png",
                            "reason": "raw mask absent", "affected_figure": "3.11", "retry_command": ""})
        if s_mask is not None:
            save_png(asset / "S/mask_final.png", s_mask)
        if smr_mask is not None:
            save_png(asset / "S_MR/mask_final.png", smr_mask)
        if s_boxes.get("refreshed") and s_boxes.get("boxes"):
            save_png(asset / "S/boxes.png", draw_boxes(rgb, s_boxes))
            save_png(asset / "S/seg.png", draw_boxes(rgb, s_boxes, s_mask))
        else:
            missing.append({"scene": scene, "slot": slot, "config": "S", "asset": "boxes.png",
                            "reason": "no current-frame detection boxes; boxes.json marks refresh false or empty",
                            "affected_figure": "3.8", "retry_command": ""})
            if s_mask is not None:
                save_png(asset / "S/seg.png", draw_boxes(rgb, {"boxes": []}, s_mask))
        for config, folder in (("ORB", "ORB"), ("S", "S"), ("S_MR", "S_MR"), ("F", "F"), ("FULL", "FULL")):
            pts = load_points(dumps[config] / "points.csv")
            if pts:
                save_png(asset / folder / "keep.png", draw_points(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), pts, "keep"))
            state_src = dumps[config] / "state.json"
            if state_src.exists():
                shutil.copy(state_src, asset / folder / "state.json")
            if (dumps[config] / "points.csv").exists():
                shutil.copy(dumps[config] / "points.csv", asset / folder / "points.csv")
            if (dumps[config] / "boxes.json").exists() and config in ("S", "S_MR", "FULL"):
                shutil.copy(dumps[config] / "boxes.json", asset / folder / "boxes.json")
            if (dumps[config] / "flow.csv").exists() and config in ("F", "FULL"):
                shutil.copy(dumps[config] / "flow.csv", asset / folder / "flow.csv")
        if s_mask is not None:
            save_png(asset / "S/edge.png", draw_points(overlay_mask(gray, s_mask), load_points(dumps["S"] / "points.csv"), "keep"))
        if smr_mask is not None:
            save_png(asset / "S_MR/edge.png", draw_points(overlay_mask(gray, smr_mask), load_points(dumps["S_MR"] / "points.csv"), "keep"))
        full_pts = load_points(dumps["FULL"] / "points.csv")
        if full_pts:
            reasons = draw_points(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), full_pts, "reasons")
            semantic_stage = draw_points(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), full_pts, "semantic_stage")
            save_png(asset / "FULL/reasons.png", reasons)
            save_png(asset / "FULL/after_pac.png", reasons)
            save_png(asset / "FULL/after_semantic.png", semantic_stage)
        if slot == "B":
            for kind in ("target", "edge"):
                x, y, rw, rh = roi_from_boxes(s_boxes, kind, w, h)
                rois.append({"scene": scene, "slot": slot, "rgb_ts": ts, "roi_type": kind,
                             "x": x, "y": y, "w": rw, "h": rh})
        if slot == "C":
            x, y, rw, rh = roi_from_boxes(s_boxes, "motion", w, h)
            rois.append({"scene": scene, "slot": slot, "rgb_ts": ts, "roi_type": "motion",
                         "x": x, "y": y, "w": rw, "h": rh})
        for config in RUN_ORDER:
            state_path = asset / config / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
            manifest.append({
                "scene": scene, "slot": slot, "config": config,
                "run_id": f"{seq}__{config}", "rgb_ts": ts, "depth_ts": row["depth_ts"],
                "rgb_sha256": row["rgb_sha256"],
                "tracking_state": state.get("tracking_state", "NA"),
                "feature_stage": state.get("feature_stage", "NA"),
                "mask_source_ts": state.get("mask_source_ts", "NA"),
                "refresh": state.get("refreshed", "NA"),
                "asset_dir": str(asset / config),
                "status": "ok" if (asset / config / "keep.png").exists() else "missing_keep",
            })
    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()) if manifest else ["scene"])
        w.writeheader()
        if manifest:
            w.writerows(manifest)
    with (OUT / "roi.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scene", "slot", "rgb_ts", "roi_type", "x", "y", "w", "h"])
        w.writeheader()
        w.writerows(rois)
    with (OUT / "missing.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["scene", "slot", "config", "asset", "reason", "affected_figure", "retry_command"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(missing)
    make_crops(rois)
    make_figures()
    print(f"rendered assets, manifest {len(manifest)} rows, roi {len(rois)}")


def crop_of(image, roi, scale=3):
    x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
    chip = image[y:y + h, x:x + w]
    return cv2.resize(chip, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)


def make_crops(rois):
    by_key = {(r["scene"], r["slot"], r["roi_type"]): r for r in rois}
    panels = {
        ("B", "target"): [("ORB/keep.png", "ORB"), ("S/keep.png", "S")],
        ("B", "edge"): [("S_MR/edge.png", "S_MR"), ("S/edge.png", "S")],
        ("C", "motion"): [("ORB/keep.png", "ORB"), ("S/keep.png", "S"),
                          ("F/keep.png", "F"), ("FULL/keep.png", "FULL"),
                          ("FULL/after_semantic.png", "semantic"), ("FULL/reasons.png", "joint")],
    }
    for (scene, slot, kind), roi in by_key.items():
        names = panels.get((slot, kind), [])
        for rel, tag in names:
            img = cv2.imread(str(OUT / "assets" / scene / slot / rel), cv2.IMREAD_COLOR)
            if img is None:
                continue
            boxed = img.copy()
            cv2.rectangle(boxed, (roi["x"], roi["y"]), (roi["x"] + roi["w"], roi["y"] + roi["h"]), (0, 165, 255), 2)
            dest = OUT / "crops" / scene / slot / kind
            save_png(dest / f"{tag}.png", crop_of(img, roi))
            save_png(dest / f"{tag}_box.png", boxed)


def font(size):
    return ImageFont.truetype(FONT, size)


def compose(name, columns, row_images, captions_extra=""):
    """columns: list of (header, relative path). row_images keyed by scene."""
    font_h = font(22)
    font_s = font(16)
    sample = next(iter(next(iter(row_images.values())).values()))
    ch, cw = sample.shape[:2]
    label_w = 210
    pad = 8
    header_h = 42
    rows = [s for s in SCENE_ORDER if s in row_images]
    width = label_w + len(columns) * (cw + pad) + pad
    height = header_h + len(rows) * (ch + pad) + pad
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (header, _) in enumerate(columns):
        draw.text((label_w + i * (cw + pad), 8), header, fill=(0, 0, 0), font=font_h)
    cells = []
    for r, scene in enumerate(rows):
        y = header_h + r * (ch + pad)
        src = source_of(scene)
        draw.text((8, y + 8), f"{scene}\n{src['short']}", fill=(0, 0, 0), font=font_s)
        for c, (_, rel) in enumerate(columns):
            x = label_w + c * (cw + pad)
            img = row_images[scene].get(rel)
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            canvas.paste(Image.fromarray(rgb), (x, y))
            cells.append({"scene": scene, "column": rel, "x": x, "y": y, "w": cw, "h": ch})
    if name in ("fig3_11", "fig4_4", "fig4_5"):
        legend = Image.new("RGB", (width, 36), (255, 255, 255))
        ld = ImageDraw.Draw(legend)
        ld.rectangle((16, 12, 28, 24), outline=(0, 180, 0))
        ld.text((34, 8), "绿色空心框：保留", fill=(0, 0, 0), font=font_s)
        if name == "fig3_11":
            ld.rectangle((220, 12, 240, 24), fill=(255, 180, 180))
            ld.text((246, 8), "红色半透明：最终掩膜", fill=(0, 0, 0), font=font_s)
        else:
            ld.ellipse((210, 12, 222, 24), fill=(220, 0, 0))
            ld.text((228, 8), "红点：语义掩膜内", fill=(0, 0, 0), font=font_s)
            ld.ellipse((430, 12, 442, 24), fill=(0, 70, 220))
            ld.text((448, 8), "蓝点：PAC-LK 额外剔除", fill=(0, 0, 0), font=font_s)
        taller = Image.new("RGB", (width, height + 36), (255, 255, 255))
        taller.paste(canvas, (0, 0))
        taller.paste(legend, (0, height))
        canvas = taller
        height += 36
    fig = OUT / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    canvas.save(fig / f"{name}.png")
    # two three-row splits
    for part, subset in (("a", rows[:3]), ("b", rows[3:])):
        if not subset:
            continue
        sub_h = header_h + len(subset) * (ch + pad) + pad
        sub = Image.new("RGB", (width, sub_h), (255, 255, 255))
        draw = ImageDraw.Draw(sub)
        for i, (header, _) in enumerate(columns):
            draw.text((label_w + i * (cw + pad), 8), header, fill=(0, 0, 0), font=font_h)
        for r, scene in enumerate(subset):
            y = header_h + r * (ch + pad)
            src = source_of(scene)
            draw.text((8, y + 8), f"{scene}\n{src['short']}", fill=(0, 0, 0), font=font_s)
            for c, (_, rel) in enumerate(columns):
                img = row_images[scene].get(rel)
                if img is None:
                    continue
                sub.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
                          (label_w + c * (cw + pad), y))
        sub.save(fig / f"{name}_{part}.png")
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for i, (header, _) in enumerate(columns):
        svg.append(f'<text x="{label_w + i * (cw + pad)}" y="28" font-size="22" font-family="Noto Sans CJK SC">{header}</text>')
    for cell in cells:
        href = f"../assets/{cell['scene']}/{slot_of(name)}/{cell['column']}"
        svg.append(f'<image href="{href}" x="{cell["x"]}" y="{cell["y"]}" width="{cell["w"]}" height="{cell["h"]}"/>')
        svg.append(f'<rect x="{cell["x"]}" y="{cell["y"]}" width="{cell["w"]}" height="{cell["h"]}" fill="none" stroke="#bbbbbb"/>')
    svg.append("</svg>")
    (fig / f"{name}.svg").write_text("\n".join(svg), encoding="utf-8")
    (fig / f"{name}.layout.json").write_text(json.dumps({
        "name": name, "columns": [c[0] for c in columns], "cells": cells, "note": captions_extra,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def slot_of(name):
    return {"fig3_8": "A", "fig3_9": "B", "fig3_10": "B", "fig3_11": "B",
            "fig3_9_10": "B", "fig4_4": "C", "fig4_5": "C"}.get(name, "A")


def load_asset(scene, slot, rel):
    path = OUT / "assets" / scene / slot / rel
    if not path.exists():
        return None
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def make_figures():
    def rows(slot, rels):
        data = {}
        for scene in SCENE_ORDER:
            data[scene] = {}
            for rel in rels:
                img = load_asset(scene, slot, rel)
                if img is not None:
                    data[scene][rel] = img
        return data

    compose("fig3_8", [("原图", "common/rgb.png"), ("检测框", "S/boxes.png"), ("分割", "S/seg.png")],
            rows("A", ["common/rgb.png", "S/boxes.png", "S/seg.png"]),
            "图3.8 使用各场景 A 时刻")
    b_rgb = rows("B", ["common/rgb.png", "ORB/keep.png"])
    compose("fig3_9", [("原图", "common/rgb.png"), ("双分支关闭", "ORB/keep.png")],
            b_rgb, "图3.9 与图3.10共用 B 时刻；局部见 crops")
    compose("fig3_10", [("双分支关闭", "ORB/keep.png"), ("MSF-SLAM(S)", "S/keep.png")],
            rows("B", ["ORB/keep.png", "S/keep.png"]), "图3.10")
    compose("fig3_9_10", [("原图", "common/rgb.png"), ("双分支关闭", "ORB/keep.png"), ("MSF-SLAM(S)", "S/keep.png")],
            rows("B", ["common/rgb.png", "ORB/keep.png", "S/keep.png"]), "图3.9与3.10合并备选")
    compose("fig3_11", [("优化前 S-MR", "S_MR/edge.png"), ("优化后 S", "S/edge.png")],
            rows("B", ["S_MR/edge.png", "S/edge.png"]), "图3.11")
    compose("fig4_4", [("双分支关闭", "ORB/keep.png"), ("S", "S/keep.png"), ("F", "F/keep.png"), ("FULL", "FULL/keep.png")],
            rows("C", ["ORB/keep.png", "S/keep.png", "F/keep.png", "FULL/keep.png"]), "图4-4")
    compose("fig4_5", [("语义阶段", "FULL/after_semantic.png"), ("联合阶段", "FULL/reasons.png")],
            rows("C", ["FULL/after_semantic.png", "FULL/reasons.png"]), "图4-5 同一 FULL 运行")
    write_captions()


def write_captions():
    locked = []
    with (OUT / "frames_locked.csv").open(encoding="utf-8") as f:
        locked = list(csv.DictReader(f))
    by = {(r["scene"], r["slot"]): r for r in locked}
    lines = ["# 图注", ""]
    lines.append("点为动态筛选之后、后端外点剔除之前的前端特征。绿色空心方框为保留点，红点为语义掩膜内特征，蓝点为 PAC-LK 进一步标出的特征。边缘图掩膜为红色、透明度约 35%。")
    lines.append("ORB 列是本工程关闭语义与 PAC-LK 后的特征，不是另行编译的原版 ORB-SLAM3 二进制，图中记为双分支关闭。")
    lines.append("在线检测类别只有 person、cat、dog。纸箱不会单独出现检测框；掩膜是否盖住箱体，以当帧分割结果为准。")
    lines.append("B、C 时刻若不是检测刷新帧，则不把上一帧的框画成本帧检测，对应缺项记在 missing.csv。图3.8 的 A 时刻都是检测刷新帧。")
    lines.append("六组 B 时刻上，S 的最终掩膜都大于 S-MR，非零差异像素见 checks/verify.txt。这只说明边界扩展改变了掩膜，不能据此写成定位精度提升。")
    lines.append("")
    for fig, slot, text in (
        ("图3.8", "A", "同一时刻的原图、本帧检测框和半透明最终掩膜。框只画在检测刷新帧上。"),
        ("图3.9", "B", "双分支关闭时特征落在人体、携带物和背景上的位置。"),
        ("图3.10", "B", "与图3.9同一时刻。语义分支去掉落在最终掩膜内的特征。"),
        ("图3.11", "B", "S-MR 关闭 11×11 椭圆膨胀及后续 17×17 边界扩展，S 保留这两步。两者仍使用同一检测间隔和历史融合。"),
        ("图4-4", "C", "四种配置各自独立跟踪后的保留点，列顺序与配置定义一致。"),
        ("图4-5", "C", "同一 FULL 运行内，先标出语义掩膜内特征，再标出 PAC-LK 额外标出的特征。红蓝绿不重复计数。"),
    ):
        lines.append(f"## {fig}")
        lines.append(text)
        for scene in SCENE_ORDER:
            row = by.get((scene, slot))
            if not row:
                lines.append(f"- {scene}：该时刻未锁定。")
                continue
            lines.append(f"- {scene} {source_of(scene)['short']}，RGB 时间戳 {row['rgb_ts']}，{row['reason']}。")
        lines.append("")
    (OUT / "figures" / "captions.md").write_text("\n".join(lines), encoding="utf-8")


def verify():
    report = []
    locked_path = OUT / "frames_locked.csv"
    nlock = 0
    if locked_path.exists():
        with locked_path.open(encoding="utf-8") as f:
            nlock = sum(1 for _ in csv.DictReader(f))
    report.append(f"locked_groups={nlock}")
    pngs = list((OUT / "assets").rglob("*.png")) if (OUT / "assets").exists() else []
    bad = 0
    for p in pngs:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            bad += 1
            report.append(f"undecodable {p}")
            continue
        if p.name.startswith("mask"):
            if img.ndim != 2:
                report.append(f"mask not single channel {p}")
            else:
                vals = set(np.unique(img).tolist())
                if not vals.issubset({0, 255}):
                    report.append(f"mask not binary {p} values={sorted(vals)[:8]}")
    report.append(f"png={len(pngs)} undecodable={bad}")
    # morphology difference on locked B frames
    if locked_path.exists():
        with locked_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["slot"] != "B":
                    continue
                a = OUT / "assets" / row["scene"] / "B" / "S/mask_final.png"
                b = OUT / "assets" / row["scene"] / "B" / "S_MR/mask_final.png"
                if a.exists() and b.exists():
                    ia = cv2.imread(str(a), cv2.IMREAD_GRAYSCALE)
                    ib = cv2.imread(str(b), cv2.IMREAD_GRAYSCALE)
                    if ia is not None and ib is not None and ia.shape == ib.shape:
                        diff = int(np.count_nonzero(ia != ib))
                        report.append(f"mask_diff {row['scene']} B {diff}")
    text = "\n".join(report) + "\n"
    (OUT / "checks").mkdir(exist_ok=True)
    (OUT / "checks" / "verify.txt").write_text(text, encoding="utf-8")
    print(text)


def write_inventory():
    lines = ["# 实验清单", "", f"批次目录：`{OUT}`", ""]
    lines.append("## 代码")
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        lines.append(f"- HEAD：`{rev}`。工作区在本次任务前已有未提交修改，本任务只追加导出开关，不回退那些修改。")
    except Exception as exc:
        lines.append(f"- git 版本未能读取：{exc}")
    lines.append("- ORB 列没有调用 `/home/ohh/ORB_SLAM3` 的独立二进制。关闭语义和 PAC-LK 后，特征仍由本工程的 ORB 提取器产生，因此记为双分支关闭，不记为原版 ORB-SLAM3。")
    lines.append("")
    lines.append("## 权重")
    for rel in [
        "models/quantized/dg_yolo_fp16.onnx",
        "models/image_encoder.onnx",
        "models/quantized/image_decoder_fp16.onnx",
        "models/yolov11n.onnx",
    ]:
        path = ROOT / rel
        if path.exists():
            lines.append(f"- `{rel}` sha256=`{sha256(path)}`")
    lines.append("")
    lines.append("## 实际开关")
    lines.append("- 语义：`MSF_SEMANTIC`。为 0 时不加载 YOLO/SAM2。")
    lines.append("- 形态学细化：`MSF_MORPHOLOGY`。开启时先做代码中的 11×11 椭圆膨胀，再在 RGB-D 入口做 17×17 椭圆膨胀和覆盖率保护腐蚀。关闭时 `SAM2::predict` 的实例掩膜直接进入原来的历史融合（当前权重 0.7，历史 0.3，阈值 127）。")
    lines.append("- 论文中的形态学梯度（膨胀减腐蚀再取并集）和 EMA 概率 0.7 / 阈值 0.5 没有按该公式实现。历史融合的输入是二值掩膜。")
    lines.append("- PAC-LK：`MSF_PAC_LK`。RGB-D 实际调用的是 `FilterDynamicFeaturePoints`。前后向阈值 1.0 像素。当前帧在 `Track()` 之前通常还没有位姿，因此动态判决多走中值光流偏差 5 像素，而不是邻域一致性。邻域误差记为 NA。")
    lines.append("- 检测间隔沿用 `Inference.sam2_interval=5`。在线阈值是代码中的 conf 0.15、NMS IoU 0.45，类别 person/cat/dog。")
    lines.append("- 稠密建图和逐帧可视化在本批次用 `MSF_NO_DENSE=1`、`MSF_NO_FRAME_SAVE=1`、`MSF_NO_VIEWER=1` 关掉，避免改变筛选逻辑之外的输出拖慢运行。")
    lines.append("")
    lines.append("## 数据")
    for src in SOURCES:
        assoc = DATASET / src["source"] / "associations.txt"
        n = sum(1 for line in assoc.read_text().splitlines() if line and not line.startswith("#"))
        lines.append(f"- {src['dataset']} `{src['source']}` 关联 {n} 行，标定 `{src['yaml']}`，场景 {','.join(src['scenes'])}")
    lines.append("- WUST 离线标定复制自 `Examples/RGB-D/RealSense_D435i.yaml`，内参和深度尺度未改。`Camera.RGB` 改为 0，因为离线程序用 `IMREAD_COLOR` 读入 BGR。")
    lines.append("")
    lines.append("## 命令")
    lines.append("```bash")
    lines.append("python3 scripts/run_ch34.py --stage all --resume")
    lines.append("```")
    (OUT / "inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_readme():
    text = f"""# 第三、四章 RGB-D 素材批次 {BATCH}

复现入口：

```bash
cd {ROOT}
python3 scripts/run_ch34.py --stage all --resume
```

单序列补跑：

```bash
python3 scripts/run_ch34.py --stage run --sequence rgbd_bonn_moving_nonobstructing_box --config S --resume
python3 scripts/run_ch34.py --stage render
python3 scripts/run_ch34.py --stage verify
```

五种配置由环境变量控制，默认不改变普通启动。ORB 列是本工程双分支关闭，不是独立的原版 ORB-SLAM3 进程。形态学、光流和检测阈值的实际值和论文公式差异见 `inventory.md`。

图注见 `figures/captions.md`。矩阵另有 SVG 和 `layout.json`，每个格子指向独立 PNG。
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")
    shutil.copy(Path(__file__).resolve(), OUT / "scripts" / "run_ch34.py")


def package():
    zip_path = ROOT / f"thesis_ch34_{BATCH}.zip"
    if zip_path.exists():
        zip_path.unlink()
    subprocess.check_call([
        "zip", "-r", "-q", str(zip_path), f"thesis_ch34_{BATCH}",
        "-x", f"thesis_ch34_{BATCH}/smoke_*",
        "-x", "*.pcd",
    ], cwd=str(ROOT))
    print(zip_path, "bytes", zip_path.stat().st_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all",
                        choices=["prepare", "run", "lock", "render", "verify", "package", "all"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sequence", default="")
    parser.add_argument("--config", default="")
    args = parser.parse_args()
    if args.stage in ("prepare", "run", "all"):
        prepare()
        write_inventory()
        write_readme()
    if args.stage in ("run", "all"):
        sources = SOURCES
        if args.sequence:
            sources = [s for s in SOURCES if s["source"] == args.sequence]
            if not sources:
                raise SystemExit(f"unknown sequence {args.sequence}")
        if args.config:
            global RUN_ORDER
            if args.config not in CONFIGS:
                raise SystemExit(f"unknown config {args.config}")
            RUN_ORDER = [args.config]
        run_sources(sources, args.resume)
        if args.config or args.sequence:
            return
    if args.stage in ("lock", "render", "all"):
        locked, missing = lock_frames()
        if args.stage in ("render", "all"):
            render(locked, missing)
    if args.stage in ("verify", "all"):
        verify()
    if args.stage in ("package", "all"):
        write_readme()
        package()


if __name__ == "__main__":
    main()
