"""Render the measured scores and rankings without running model inference."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "evidence"


def similarity_map():
    """Rows are images and columns are caption-plus-headline texts, in gallery order."""
    matrix = np.loadtxt(ROOT / "scores.csv", delimiter=",", skiprows=1)[:, 1:]
    labels = ["演员与画作", "冰淇淋", "历史肖像", "服装店", "鸟群",
              "两位创始人", "老爷车", "大熊猫", "素描", "画作修复"]
    figure, axes = plt.subplots(figsize=(9.4, 7.4), layout="constrained")
    cells = axes.imshow(matrix, vmin=0.4, vmax=0.9, cmap="viridis")
    figure.colorbar(cells, ax=axes, shrink=0.76, label="余弦相似度")
    axes.set_xticks(range(len(labels)), labels=labels, rotation=35, ha="right")
    axes.set_yticks(range(len(labels)), labels=labels)
    axes.set_xlabel("候选文本（图片说明与新闻标题拼接）")
    axes.set_ylabel("查询图片")
    axes.set_title("十组图文的相似度矩阵", fontsize=16, pad=14)
    for (row, column), score in np.ndenumerate(matrix):
        axes.text(column, row, f"{score:.2f}", ha="center", va="center",
                  fontsize=9, color="white" if score < 0.64 else "black")
    figure.savefig(ROOT / "similarity.png", dpi=180)
    plt.close(figure)


def field_comparison():
    """Plot both retrieval directions on the same ten-candidate scale."""
    with (ROOT / "fields.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    figure, axes = plt.subplots(figsize=(8, 4.2), layout="constrained")
    positions = np.arange(3)
    for direction, name, offset, color in [("T2I", "文字找图片", -0.18, "#176696"),
                                           ("I2T", "图片找文字", 0.18, "#BF5A22")]:
        counts = [sum(row["target_rank"] == "1" for row in records
                      if row["direction"] == direction and row["field"] == field)
                  for field in ("headline", "caption", "text")]
        bars = axes.bar(positions + offset, counts, width=0.33, color=color, label=name)
        axes.bar_label(bars, fmt="%d/10", padding=3)
    axes.set_xticks(positions, ["仅新闻标题", "仅图片说明", "图片说明 + 新闻标题"])
    axes.set_ylim(0, 11.5)
    axes.set_ylabel("首位命中数（每方向 10 次）")
    axes.set_title("固定十组图文，改变参与检索的文字", fontsize=15, pad=32)
    axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
    axes.spines[["right", "top"]].set_visible(False)
    figure.savefig(ROOT / "fields.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    available = font_manager.get_font_names()
    for font in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"):
        if font in available:
            plt.rcParams["font.family"] = font
            break
    else:
        raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC")
    similarity_map()
    field_comparison()
