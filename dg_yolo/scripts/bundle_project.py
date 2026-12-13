"""Create a reviewable source listing and archive without data or weight binaries."""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".cache", ".ultralytics", "Ultralytics", ".pytest_cache", "__pycache__", "runs", ".git", "pytest_runtime_tmp", "pytest_runtime_tmp_final", "pytest_nan_tmp", "pytest_nan_final"}
SKIP_FILES = {"checkpoint_nan_audit.json", "fp32_recovery_validation.json"}  # Detailed runtime audits stay local.
SOURCE_SUFFIXES = {".py", ".ps1", ".yaml", ".yml", ".txt", ".md", ".json"}


def source_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in relative.parts):
            continue
        if path.is_file() and (path.suffix in SOURCE_SUFFIXES or path.name == ".gitignore"):
            if path.name not in {"CODE_LISTING.md", "source_manifest.json", *SKIP_FILES}:
                files.append(path)
    order = {"README.md": 0, "requirements.txt": 1, "requirements-extra.txt": 2}
    return sorted(files, key=lambda path: (order.get(path.name, 3), path.relative_to(ROOT).as_posix()))


def main() -> None:
    import hashlib
    import json
    files = source_files()
    lines = ["# 完整工程源码", "", "## 项目文件", "", "```text"]
    lines.extend(path.relative_to(ROOT).as_posix() for path in files)
    lines.extend(["```", "", "以下逐文件给出完整内容，均为可执行文件和实际配置。", ""])
    for path in files:
        suffix = path.suffix.lstrip(".")
        language = {"py": "python", "ps1": "powershell", "yml": "yaml", "txt": "text", "md": "markdown"}.get(suffix, suffix)
        # Four-backtick fences allow README's triple-backtick examples verbatim.
        lines.extend([f"## {path.relative_to(ROOT).as_posix()}", "", f"````{language}",
                      path.read_text(encoding="utf-8").rstrip("\n"), "````", ""])
    lines.extend(["## 训练与评估命令", "", "```powershell", "Set-Location E:\\VSLAM_ZHL\\dg_yolo",
                  "conda activate yolov11", "python -m pytest tests -q", "python train.py --config configs/train-rtx3080ti.yaml --name yolo11n_dg_b4",
                  "# 当前中断任务：从已审计的 epoch20.pt 恢复到新的输出目录。",
                  "python train.py --config configs/train-stable-fp32.yaml --resume runs/dynamic_yolo/yolo11n_dg_b4/weights/epoch20.pt --resume-name yolo11n_dg_b4_recovered_fp32",
                  "# 新任务生成 best.pt 后再评估和导出。",
                  "python val.py --weights runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --device 0 --batch 4",
                  "python export.py --model runs/dynamic_yolo/yolo11n_dg_b4_recovered_fp32/weights/best.pt --format onnx --dcn-export pytorch --opset 17", "```", ""])
    listing = ROOT / "CODE_LISTING.md"
    listing.write_text("\n".join(lines), encoding="utf-8")
    manifest = {path.relative_to(ROOT).as_posix(): {"bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in files}
    manifest_path = ROOT / "reports" / "source_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    archive = ROOT.parent / "dg_yolo_complete.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        for path in [*files, listing, manifest_path]:
            output.write(path, "dg_yolo/" + path.relative_to(ROOT).as_posix())
    print(f"{len(files)} source/report files; listing={listing}; archive={archive}")


if __name__ == "__main__":
    main()
