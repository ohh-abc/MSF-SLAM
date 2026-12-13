"""Record existing Conda/PyTorch/CUDA configuration without installing anything."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def command_output(command: list[str]) -> dict[str, Any]:
    """Run a read-only version query and keep both output and failures."""
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
        return {
            "command": command,
            "returncode": process.returncode,
            "stdout": process.stdout.strip(),
            "stderr": process.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": command, "error": f"{type(exc).__name__}: {exc}"}


def package_report(name: str) -> dict[str, Any]:
    try:
        distribution = importlib.metadata.distribution(name)
        return {"version": distribution.version, "location": str(distribution.locate_file(""))}
    except importlib.metadata.PackageNotFoundError:
        return {"installed": False}


def collect_environment(probe_gpu: bool = False) -> dict[str, Any]:
    report: dict[str, Any] = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "prefix": sys.prefix,
            "conda_prefix_env": os.environ.get("CONDA_PREFIX"),
            "conda_environment": (Path(sys.prefix) / "conda-meta").is_dir(),
        },
        "platform": platform.platform(),
        "packages": {
            name: package_report(name)
            for name in (
                "torch", "torchvision", "ultralytics", "numpy", "opencv-python",
                "onnx", "onnxruntime", "onnxruntime-gpu", "onnxslim", "tensorboard",
                "pycocotools", "tensorrt", "pytest", "DCNv3",
            )
        },
        "policy": "Preserve installed Python, torch, torchvision and CUDA; do not reinstall CUDA.",
    }
    try:
        import torch

        torch_report: dict[str, Any] = {
            "version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "compiled_cuda_arches": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
            "gpus": [],
        }
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            torch_report["gpus"].append({
                "index": index,
                "name": properties.name,
                "memory_GiB": round(properties.total_memory / 1024**3, 3),
                "compute_capability": f"{properties.major}.{properties.minor}",
            })
        if probe_gpu and torch.cuda.is_available():
            # Validate real CUDA execution, not only driver enumeration.
            value = torch.ones((32, 32), device="cuda")
            result = value @ value
            torch.cuda.synchronize()
            torch_report["gpu_matmul_ok"] = float(result[0, 0].item()) == 32.0
        report["torch"] = torch_report
        try:
            import torchvision
            from torchvision.ops import deform_conv2d, nms

            boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], dtype=torch.float32)
            nms(boxes, torch.ones(1), 0.5)
            sample = torch.ones((1, 2, 5, 5), dtype=torch.float32)
            offsets = torch.zeros((1, 18, 5, 5), dtype=torch.float32)
            weights = torch.ones((2, 1, 3, 3), dtype=torch.float32)
            mask = torch.full((1, 9, 5, 5), 1.0 / 9, dtype=torch.float32)
            sample.requires_grad_(True)
            output = deform_conv2d(sample, offsets, weights, padding=(1, 1), mask=mask)
            output.mean().backward()
            report["torchvision"] = {
                "version": torchvision.__version__,
                "nms_cpu_ok": True,
                "deform_conv2d_cpu_forward_backward_ok": bool(torch.isfinite(sample.grad).all()),
            }
            if probe_gpu and torch.cuda.is_available():
                gpu_sample = torch.ones((1, 2, 5, 5), device="cuda", requires_grad=True)
                deform_conv2d(
                    gpu_sample, offsets.cuda(), weights.cuda(), padding=(1, 1), mask=mask.cuda()
                ).mean().backward()
                torch.cuda.synchronize()
                report["torchvision"]["deform_conv2d_cuda_forward_backward_ok"] = bool(
                    torch.isfinite(gpu_sample.grad).all()
                )
        except Exception as exc:
            report["torchvision"] = {"error": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:
        report["torch"] = {"error": f"{type(exc).__name__}: {exc}"}
    # Driver's maximum supported CUDA is not the PyTorch runtime or nvcc toolkit.
    for program, arguments in {
        "nvidia-smi": ["--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        "nvcc": ["--version"],
    }.items():
        executable = shutil.which(program)
        if not executable and program == "nvidia-smi":
            candidate = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
            executable = str(candidate) if candidate.exists() else None
        report[program] = command_output([executable, *arguments]) if executable else {"found": False}
        if executable and program == "nvidia-smi":
            report["nvidia-smi"]["full_driver_report"] = command_output([executable])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(PROJECT_ROOT / "reports" / "environment.json"))
    parser.add_argument("--probe-gpu", action="store_true", help="Also run small CUDA matmul and torchvision backward probes.")
    parser.add_argument("--constraints", default=None, help="Write exact installed torch/torchvision pip constraints.")
    args = parser.parse_args()
    report = collect_environment(args.probe_gpu)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Environment report saved: {output}", file=sys.stderr)
    if not report["python"]["conda_environment"]:
        raise SystemExit("Use an existing Conda-managed Python interpreter.")
    if "error" in report.get("torch", {}):
        raise SystemExit("PyTorch import failed; see the environment report.")
    if args.constraints:
        constraints = Path(args.constraints).resolve()
        constraints.parent.mkdir(parents=True, exist_ok=True)
        locked = []
        for name in ("torch", "torchvision", "torchaudio", "numpy", "opencv-python"):
            try:
                locked.append(f"{name}=={importlib.metadata.version(name)}")
            except importlib.metadata.PackageNotFoundError:
                continue
        constraints.write_text("\n".join(locked) + "\n", encoding="utf-8")
        print(f"Existing CUDA wheel constraints saved: {constraints}", file=sys.stderr)


if __name__ == "__main__":
    main()
