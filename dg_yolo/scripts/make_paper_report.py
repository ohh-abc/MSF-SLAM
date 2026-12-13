"""Package the measured person-only experiment requested for thesis section 3.3.1."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "output/yolo11n_experiment/person_reference"
EXPORTS = ROOT / "output/yolo11n_experiment/dynamic_object_report"
FONT = FontProperties(family=["DejaVu Sans", "Droid Sans Fallback"])
plt.rcParams["pdf.fonttype"] = 42


def paragraph(fig, text: str, y: float, size: int = 10) -> float:
    lines, line, used = [], "", 0.0
    for token in re.findall(r"[A-Za-z0-9_@./:=+%×-]+|.", text):
        units = sum(1.0 if unicodedata.east_asian_width(c) in {"W", "F"} else .6 for c in token)
        if used + units > 480 / size and token not in "，。、；：！？）】":
            lines.append(line.rstrip())
            line, used = "", 0.0
        line += token
        used += units
    lines.append(line)
    for line in lines:
        fig.text(.09, y, line, fontproperties=FONT, fontsize=size, va="top")
        y -= .023
    return y - .02


def main() -> None:
    EXPORTS.mkdir(parents=True, exist_ok=True)
    reports = json.loads((RESULTS / "comparison.json").read_text())
    assert all(item["images"] == 2860 and item["target_names"] == ["person"] for item in reports.values())
    keys = ("Precision", "Recall", "mAP50", "mAP50_95")
    baseline, improved = reports["baseline"]["ultralytics"], reports["dg"]["ultralytics"]
    headers = ["模型", "P / %", "R / %", "AP@0.5 / %", "AP@0.5:0.95 / %"]
    rows = [[label, *[f'{100 * reports[key]["ultralytics"][metric]:.2f}' for metric in keys]]
            for key, label in (("baseline", "YOLO"), ("dg", "改进 YOLO"))]
    differences = [100 * (improved[key] - baseline[key]) for key in keys]
    with (EXPORTS / "动态物体检测指标表.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
        writer.writerow(["变化 / 百分点", *[f"{value:+.2f}" for value in differences]])
        writer.writerow(["评价范围", "主要潜在动态目标类别 person；非所有动态物体类别的平均结果"])
        writer.writerow(["比较条件", "YOLO 使用 COCO 预训练权重；改进 YOLO 使用本数据集微调权重"])

    # Export a single-category curve; no other classes or efficiency metrics appear.
    import numpy as np
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for key, color, label in (("baseline", "#2878B5", "YOLO"),
                              ("dg", "#D95319", "Improved YOLO")):
        with np.load(RESULTS / key / "pr_curve.npz", allow_pickle=False) as curve:
            assert curve["class_names"].tolist() == ["person"]
            ax.plot(curve["recall"], curve["precision"][0], color=color, lw=2,
                    label=f'{label} (AP@0.5={reports[key]["ultralytics"]["mAP50"]:.3f})')
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Recall", ylabel="Precision",
           title="Precision-Recall curves (IoU=0.5)")
    ax.grid(alpha=.2)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    for extension in ("png", "pdf", "svg"):
        fig.savefig(EXPORTS / f"动态物体PR曲线对比.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 2.1))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center",
                     colWidths=[.34, .14, .14, .17, .21])
    table.auto_set_font_size(False)
    for (r, c), cell in table.get_celld().items():
        cell.get_text().set_fontproperties(FONT)
        cell.get_text().set_fontsize(11)
        cell.set_height(.24)
        cell.set_edgecolor("#bac6d0")
        cell.set_facecolor("#eaf0f5" if r == 0 else "white")
    fig.text(.02, .06, "评价对象为主要潜在动态类别 person。P、R 为各模型最佳 F1 工作点处的指标。", fontproperties=FONT, fontsize=10)
    for extension in ("png", "svg"):
        fig.savefig(EXPORTS / f"动态物体检测指标表.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    methods = (
        "为评价改进 YOLO11n 对动态视觉 SLAM 中潜在动态物体的检测能力，本文以 YOLO11n 为基准，"
        "图表中分别简称 YOLO 与改进 YOLO。本文将行人作为主要潜在动态目标，"
        "本实验仅统计该评价类别（person）的检测性能。"
        "采用 Dynamic-SLAM-YOLO 数据集，训练集共 25,740 张，验证集共 2,860 张。"
        "评价保留全部验证图像，其中 2,307 张含评价目标，共 17,856 个目标标注，其余 553 张作为该类别的负样本；"
        "未设置独立测试集。非 person 类标注和预测不计入该类别指标。"
        "两模型输入长边均设为 640，使用相同的按批次矩形填充，验证 batch=4，FP32，"
        "AP 统计置信度下限 0.001，NMS IoU=0.7，max_det=300。"
    )
    environment = (
        "测试设备为 NVIDIA GeForce RTX 3060 Laptop GPU（6GB 标称显存），软件环境为 "
        "Python 3.10.18、PyTorch 2.6.0+cu126、CUDA runtime 12.6 和 Ultralytics 8.3.231。"
        "Precision 和 Recall 采用各模型评价类别最佳 F1 工作点的结果；"
        "AP@0.5 及 AP@0.5:0.95 分别反映 IoU=0.5 及 IoU=0.50:0.05:0.95 下的检测精度。"
        "由于仅评价一个类别，此处使用 AP，数值与单类 mAP 相同。"
    )
    limitation = (
        "权重与训练设置：基准 YOLO 使用 COCO 预训练权重，未在本数据集上微调；改进模型使用本数据集"
        "微调后的 best.pt（第 137 轮最佳，第 187 轮早停）。因此，本实验是现有权重在相同评价集上的对比，"
        "训练条件存在差异，精度变化不能全部归因于结构改进。数据集包含 COCO train2017 图像，"
        "原版 COCO 预训练可能接触过其中部分图像；本结果也不能代表独立未见测试集的泛化性能。"
    )
    analysis = (
        f"表 3-X 给出了主要潜在动态目标类别的评价结果。YOLO 的 Precision、Recall、AP@0.5 和 "
        f"AP@0.5:0.95 分别为 {100 * baseline['Precision']:.2f}%、{100 * baseline['Recall']:.2f}%、"
        f"{100 * baseline['mAP50']:.2f}% 和 {100 * baseline['mAP50_95']:.2f}%；改进模型对应为 "
        f"{100 * improved['Precision']:.2f}%、{100 * improved['Recall']:.2f}%、"
        f"{100 * improved['mAP50']:.2f}% 和 {100 * improved['mAP50_95']:.2f}%，"
        f"分别变化 {differences[0]:+.2f}、{differences[1]:+.2f}、{differences[2]:+.2f} 和 "
        f"{differences[3]:+.2f} 个百分点。"
        "变化值按未舍入的原始指标计算。上述结果表明，当前改进模型对所评价潜在动态目标的检出能力有所提升。"
    )
    curve_text = (
        "图 3-X 展示两种模型对所评价潜在动态目标类别的 PR 曲线。曲线由真实预测随置信度阈值变化得到，"
        "其 AP 使用相同的 IoU=0.5 评价口径。在中高召回率区间，改进模型的曲线整体位于原版上方，"
        "在相同召回率下维持更高的精确率；极低召回率区域两条曲线较为接近。"
        "对于动态视觉 SLAM，潜在动态目标的漏检可能增加运动区域特征被保留的风险，但检测指标能否转化为定位精度收益，"
        "仍需结合后续动态掩码及系统定位实验判断。"
    )
    md_table = "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
                           *["| " + " | ".join(row) + " |" for row in rows]])
    text = "\n\n".join([
        "# 3.3.1 改进 YOLO11n 动态物体检测性能分析", methods, environment, limitation,
        "表 3-X YOLO 与改进 YOLO 的动态物体检测精度对比", md_table, analysis,
        "![PR 曲线对比](动态物体PR曲线对比.png)", curve_text,
        "检测效果对比图由作者另行制作。",
        "复现命令：`bash dg_yolo/scripts/run_paper_eval.sh`。"
        "程序保留全部验证图像，只筛选行人标注和预测。原始预测、PR 数值、固定置信度指标和 COCO AP 保存在本目录。",
        "同置信度的补充说明：metrics.json / fixed_threshold 使用 confidence=0.25、matching IoU=0.5。"
        "这与主表的各模型最佳 F1 工作点不同，不应混用或声称所有置信度下各项指标均提高。",
    ])
    (EXPORTS / "3.3.1_动态物体检测分析_可编辑文字.md").write_text(text + "\n", encoding="utf-8")
    provenance = {"date": "2026-11-03", "class": "person", "images": 2860, "positive_images": 2307,
                  "negative_images": 553, "instances": 17856, "architecture_causality_supported": False,
                  "limitation": limitation, "checkpoints": {}}
    for key, item in reports.items():
        path = ROOT / "dg_yolo" / item["weights"]
        provenance["checkpoints"][key] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (EXPORTS / "experiment_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")

    pdf_path = ROOT / "output/pdf/3.3.1_动态物体检测性能分析.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        for page in (1, 2):
            fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
            fig.text(.09, .94, "3.3.1 改进 YOLO11n 动态物体检测性能分析", fontproperties=FONT, fontsize=15)
            fig.text(.09, .905, "潜在动态目标检测 · 2026-11-03", fontproperties=FONT, fontsize=10, color="#526574")
            if page == 1:
                y = paragraph(fig, methods, .865)
                y = paragraph(fig, environment, y)
                y = paragraph(fig, limitation, y, size=9)
                fig.text(.5, y, "表 3-X YOLO 与改进 YOLO 的动态物体检测精度对比", fontproperties=FONT, fontsize=10, ha="center")
                ax = fig.add_axes([.09, y - .14, .82, .12])
                ax.axis("off")
                t = ax.table(cellText=rows, colLabels=headers, cellLoc="center", loc="center",
                             colWidths=[.34, .14, .14, .17, .21])
                t.auto_set_font_size(False)
                for (r, c), cell in t.get_celld().items():
                    cell.get_text().set_fontproperties(FONT)
                    cell.get_text().set_fontsize(8)
                    cell.set_height(.28)
                    cell.set_edgecolor("#bac6d0")
                    cell.set_facecolor("#eaf0f5" if r == 0 else "white")
                y = paragraph(fig, analysis, y - .17)
                if y < .07:
                    raise RuntimeError(f"Page overflow: {y}")
            else:
                ax = fig.add_axes([.12, .39, .76, .48])
                ax.imshow(plt.imread(EXPORTS / "动态物体PR曲线对比.png"))
                ax.axis("off")
                fig.text(.5, .37, "图 3-X YOLO 与改进 YOLO 的动态物体检测 PR 曲线对比", fontproperties=FONT, fontsize=10, ha="center")
                y = paragraph(fig, curve_text, .33)
                paragraph(fig, "检测效果对比图由作者另行制作。", y, size=10)
            fig.text(.5, .04, f"{page} / 2", ha="center", fontsize=9, color="#667788")
            pdf.savefig(fig)
            plt.close(fig)
    print(pdf_path)
    print(EXPORTS / "动态物体检测指标表.csv")


if __name__ == "__main__":
    main()
