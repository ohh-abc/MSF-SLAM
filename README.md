# MSF-SLAM

ORB-SLAM3 extended with YOLO + SAM2 semantic segmentation for robust SLAM in dynamic scenes, plus optional dense TSDF mapping.

---

## Dependencies

```bash
# Core
sudo apt install -y cmake libgl1-mesa-dev libglew-dev libboost-all-dev libeigen3-dev

# OpenCV 4.x (with contrib modules)
sudo apt install -y libopencv-dev libopencv-contrib-dev

# PCL
sudo apt install -y libpcl-dev

# Pangolin (build from source)
git clone https://github.com/stevenlovegrove/Pangolin.git
cd Pangolin && cmake -B build && cmake --build build -j$(nproc) && sudo cmake --install build
cd ..

# ONNX Runtime (for YOLO + SAM2)
# Download pre-built from https://github.com/microsoft/onnxruntime/releases
# Then extract to /usr/local (or set ONNXRUNTIME_ROOT_PATH in CMake)
tar -xf onnxruntime-linux-x64-*.tgz
sudo cp -r onnxruntime-linux-x64-*/include/* /usr/local/include/
sudo cp -r onnxruntime-linux-x64-*/lib/*     /usr/local/lib/
sudo ldconfig
```

---

## Build

```bash
git clone <repo_url> MSF-SLAM && cd MSF-SLAM

# Build Thirdparty libraries
chmod +x build.sh && ./build.sh

# Or build manually
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
cd ..
```

> **TensorRT** (optional, faster inference):
> ```bash
> cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_TENSORRT=ON
> ```

---

## ONNX Models

Pre-trained ONNX models must be placed in `models/`:

| File | Description |
|------|-------------|
| `yolov11n.onnx` | YOLOv11-nano — dynamic object detection |
| `image_encoder.onnx` | SAM2 image encoder |
| `image_decoder.onnx` | SAM2 mask decoder |
| `memory_encoder.onnx` | SAM2 memory encoder |
| `memory_attention_opt.onnx` | SAM2 memory attention |

Download links: [SAM2 ONNX](https://github.com/IDEA-Research/Grounded-SAM-2) · [YOLOv11](https://github.com/ultralytics/assets/releases)

---

## Dataset Preparation — TUM RGB-D

1. Download a sequence from [https://cvg.cit.tum.de/data/datasets/rgbd-dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
2. Extract to `dataset/`:
   ```
   dataset/
   └── rgbd_dataset_freiburg3_walking_xyz/
       ├── rgb/          *.png
       ├── depth/        *.png
       ├── rgb.txt
       ├── depth.txt
       └── groundtruth.txt
   ```
3. Generate `associations.txt`:
   ```bash
   python3 tools/associate_tum.py dataset/rgbd_dataset_freiburg3_walking_xyz
   # Output: dataset/rgbd_dataset_freiburg3_walking_xyz/associations.txt
   # Options:
   #   --max_diff 0.02    max timestamp difference in seconds (default: 0.02)
   #   -o path.txt        custom output path
   ```

---

## Run

### RGB-D TUM

```bash
./Examples/RGB-D/rgbd_tum \
    Vocabulary/ORBvoc.txt \
    Examples/RGB-D/TUM3.yaml \
    dataset/rgbd_dataset_freiburg3_walking_xyz \
    dataset/rgbd_dataset_freiburg3_walking_xyz/associations.txt
```

Use `TUM1.yaml` / `TUM2.yaml` / `TUM3.yaml` for fr1 / fr2 / fr3 sequences respectively.

### RGB-D RealSense D435i

```bash
./Examples/RGB-D/rgbd_realsense_D435i \
    Vocabulary/ORBvoc.txt \
    Examples/RGB-D/RealSense_D435i.yaml
```

### Monocular TUM

```bash
./Examples/Monocular/mono_tum \
    Vocabulary/ORBvoc.txt \
    Examples/Monocular/TUM3.yaml \
    dataset/rgbd_dataset_freiburg3_walking_xyz
```

---

## Configuration

| File | Purpose |
|------|---------|
| `Examples/RGB-D/TUM*.yaml` | Camera intrinsics, ORB parameters, viewer settings |
| `config/dense_mapping_config.yaml` | TSDF dense mapping — voxel size, depth range, filtering |
| `config/coco.names` | YOLO class names for dynamic-object filtering |

Key parameters in `dense_mapping_config.yaml`:

```yaml
DenseMapping.voxel_resolution: 0.005       # 5 mm voxels (smaller = more detail but slower)
DenseMapping.max_depth: 5.0                # max sensor depth in metres
DenseMapping.enable_dynamic_filtering: 1   # 1 = use YOLO+SAM2 mask to skip dynamic points
DenseMapping.enable_voxelization: 0        # 0 = raw point cloud, 1 = TSDF voxel fusion
```

---

## Outputs

After shutdown (click **Save & Quit** in the viewer, or Ctrl+C):

| File | Content |
|------|---------|
| `CameraTrajectory.txt` | Full camera trajectory (TUM format) |
| `KeyFrameTrajectory.txt` | Keyframe-only trajectory (TUM format) |
| `pcd/*.pcd` | Dense point cloud (if dense mapping enabled) |

Evaluate against ground truth:
```bash
python3 evaluation/evaluate_ate.py \
    dataset/rgbd_dataset_freiburg3_walking_xyz/groundtruth.txt \
    CameraTrajectory.txt --plot result.png
```

---

## Viewer Layout

The Pangolin viewer uses a split layout:

```
┌──────────┬──────────────────────────┬────────────┐
│  Control │     3D Map View          │  Stats     │
│  Panel   │  (keyframes, map points  │  (state,   │
│  220 px  │   camera trajectory)     │   KFs, MPs)│
│          ├──────────────────────────┴────────────┤
│          │  Current Frame (embedded, no popup)   │
└──────────┴───────────────────────────────────────┘
```

Controls in the left panel:

| Button | Effect |
|--------|--------|
| Follow Camera | Lock 3D view to current camera pose |
| Camera View / Top View | Switch between ego and top-down perspective |
| Show Points / KeyFrames / Graphs | Toggle map element visibility |
| Localize Only | Disable map updates (relocalization only) |
| Step-by-Step | Pause tracking; advance one frame at a time |
| Reset Map | Discard current map and restart |
| Save & Quit | Save trajectories and shut down cleanly |
