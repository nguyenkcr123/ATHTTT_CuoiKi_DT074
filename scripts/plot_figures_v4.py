"""Vẽ 17 biểu đồ thực nghiệm của dự án DT074 lưu vào thư mục docs/figures/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs/figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 220,
    "savefig.dpi": 240,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PALETTE = {
    "navy": "#1B365D",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "green": "#16A34A",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#64748B",
    "light": "#F1F5F9",
}


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved:", path.name)


def fig01_survey():
    """Slide 2 / Section 1.1: Literature-verified published metrics across benchmark regimes."""
    models = [
        "TextCNN\nCodeXGLUE (Acc)",
        "CodeBERT\nCodeXGLUE (Acc)",
        "VulDeePecker\nSARD gốc (F1)",
        "VulDeePecker\nReVeal thực tế (F1)",
        "LineVul\nBig-Vul (F1)",
        "PSTDF (2023)\nOWASP Java (F1)",
        "StarCoder2-7B\nBig-Vul cũ (F1)",
        "StarCoder2-7B\nPrimeVul 2025 (F1)",
    ]
    reported_vals = [60.69, 62.08, 85.40, 12.40, 91.00, 99.13, 68.26, 3.09]
    colors = ["#3B82F6", "#10B981", "#0EA5E9", "#EF4444", "#8B5CF6", "#14B8A6", "#F59E0B", "#DC2626"]

    fig, ax = plt.subplots(figsize=(10.6, 4.6))
    bars = ax.bar(models, reported_vals, color=colors, width=0.56, edgecolor="#1E293B", linewidth=0.7)
    for b, v in zip(bars, reported_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Chỉ số công bố trong bài báo gốc (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Đối chiếu hiệu năng công bố của các mô hình qua khảo sát tài liệu (2014–2025)\n(Hiệu năng cao trên tập tổng hợp/cũ nhưng sụt mạnh trên ReVeal & PrimeVul khử trùng lặp)", fontsize=11.0, fontweight="bold", pad=10)
    ax.tick_params(axis="x", labelsize=8.3)
    save(fig, "fig01_survey_models")


def fig02_data_raw(manifest_v4):
    """Section 3.1: Dataset composition and 17-class CWE distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))

    ds_names = ["OWASP Java 1.1\n(Miền chính)", "NIST Juliet 1.3\n(Miền phương thức)", "OWASP Java 1.2\n(Holdout độc lập)", "Devign C/C++\n(Hàm thực tế)"]
    pos_counts = [11871, 2742, 1415, 12378]
    neg_counts = [9130, 3317, 1321, 14748]
    x = np.arange(len(ds_names))
    w = 0.36
    b1 = ax1.bar(x - w / 2, pos_counts, w, label="Có lỗ hổng (Label = 1)", color=PALETTE["red"])
    b2 = ax1.bar(x + w / 2, neg_counts, w, label="An toàn / Đã vá (Label = 0)", color=PALETTE["blue"])
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 250, f"{int(b.get_height()):,}", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_names, fontsize=8.8)
    ax1.set_ylim(0, 17200)
    ax1.set_ylabel("Số lượng mẫu mã nguồn", fontsize=10, fontweight="bold")
    ax1.set_title("A. Quy mô & cân bằng nhãn trên 4 tập dữ liệu", fontsize=10.8, fontweight="bold")
    ax1.legend(frameon=True, fontsize=8.8)

    # Top CWE classes in V4 corpus
    train_rows = [json.loads(l) for l in (ROOT / "experiments/v4_multidomain/data/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (ROOT / "experiments/v4_multidomain/data/validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in (ROOT / "experiments/v4_multidomain/data/test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cwe_counts = {}
    for r in train_rows + val_rows + test_rows:
        if r["label"] == 1:
            k = f"CWE-{r['cwe_class']}" if r["cwe_class"] != "other" else "Khác"
            cwe_counts[k] = cwe_counts.get(k, 0) + 1
    top_cwes = sorted(cwe_counts.items(), key=lambda x: x[1], reverse=True)[:10][::-1]
    ax2.barh([k for k, _ in top_cwes], [v for _, v in top_cwes], color=PALETTE["teal"], edgecolor="#134E4A")
    for i, (_, v) in enumerate(top_cwes):
        ax2.text(v + 40, i, str(v), va="center", fontsize=8.5)
    ax2.set_xlim(0, max(v for _, v in top_cwes) * 1.18)
    ax2.set_xlabel("Số mẫu dương tính (Train + Val + Test)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Phân bố 10 nhóm lỗ hổng CWE phổ biến nhất", fontsize=10.8, fontweight="bold")

    fig.tight_layout()
    save(fig, "fig02_data_raw_dist")


def fig03_data_clean(manifest_v4, split_lengths):
    """Section 3.2: Deduplication waterfall + Violin plot of code lengths after cleaning."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))

    stages = ["Mẫu gốc\nthu thập", "Loại xung đột\nnhãn (-26)", "Khử trùng lặp\nSHA-256 (-3.386)", "Tập sạch V4\nđưa vào chia"]
    vals = [30446, 30420, 27060, 27060]
    cols = [PALETTE["slate"], PALETTE["amber"], PALETTE["blue"], PALETTE["green"]]
    bars = ax1.bar(stages, vals, color=cols, width=0.52)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 500, f"{v:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylim(0, 35000)
    ax1.set_ylabel("Số lượng mẫu (OWASP 1.1 + Juliet 1.3)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Làm sạch, ẩn danh định danh & khử trùng lặp", fontsize=10.8, fontweight="bold")
    ax1.tick_params(axis="x", labelsize=8.8)

    data_v = [
        np.clip(split_lengths["train"], 1, 140),
        np.clip(split_lengths["val"], 1, 140),
        np.clip(split_lengths["test"], 1, 140),
    ]
    parts = ax2.violinplot(data_v, positions=[1, 2, 3], showmeans=True, showmedians=True, widths=0.6)
    for pc, col in zip(parts["bodies"], [PALETTE["blue"], PALETTE["amber"], PALETTE["green"]]):
        pc.set_facecolor(col)
        pc.set_alpha(0.6)
    ax2.set_xticks([1, 2, 3])
    ax2.set_xticklabels([
        f"Train\n(n={len(split_lengths['train']):,})",
        f"Validation\n(n={len(split_lengths['val']):,})",
        f"Test\n(n={len(split_lengths['test']):,})",
    ], fontsize=9.2)
    ax2.set_ylabel("Số dòng mã sạch mỗi mẫu (giới hạn hiển thị 140)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Violin plot phân phối độ dài dòng mã sau làm sạch", fontsize=10.8, fontweight="bold")

    fig.tight_layout()
    save(fig, "fig03_data_clean_violin")


def fig04_architecture():
    """Section 3.3: Clean block diagram of DT074-V4 Selective LineAttn Cascade + XAI."""
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#EFF6FF", ec="#1D4ED8", fontsize=9.2, bold=True, tc="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight="bold" if bold else "normal", color=tc)

    def arrow(x1, y1, x2, y2, label="", t_pos=0.5, dy=1.2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.5,head_length=0.8", lw=1.5, color="#334155"))
        if label:
            lx = x1 + t_pos * (x2 - x1)
            ly = y1 + t_pos * (y2 - y1) + dy
            ax.text(lx, ly, label, ha="center", va="center", fontsize=8.0, color="#1E293B", fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92))

    ax.text(50, 53.5, "Kiến trúc DT074-V4: Mô hình chính LineAttnNet & Biến thể tăng tốc Selective Cascade", ha="center", va="center", fontsize=12.2, fontweight="bold", color="#0F172A")

    # Input
    box(1.5, 21.5, 14.5, 14, "Mã nguồn đầu vào\n(.java / .py / C)\n----------------\nXóa comment,\nẩn danh good/bad,\ngiữ ánh xạ dòng", fc="#F8FAFC", ec="#475569", fontsize=8.0)

    # Branch 1 (Bottom -> now Main): Hierarchical LineAttnNet
    box(20.5, 29.5, 22, 19, "Mô hình chính: LineAttnNet\n(Phân cấp 64 dòng × 24 token)\n• Embedding (32) + Multi-Conv1D\n  (kernel k = 2, 3, 5 -> 72 kênh)\n• Context Conv1D liên dòng + LN", fc="#DBEAFE", ec="#2563EB", fontsize=7.9)
    box(47.5, 29.5, 21, 19, "Gated MIL Attention & Đa đầu ra\n• Trọng số chú ý dòng αᵢ (MIL)\n• Hợp nhất [z_att ; z_max] (144d)\n• Đầu nhị phân + Đầu 17 CWE\n• Pairwise Margin + Temp (T=1.37)", fc="#BFDBFE", ec="#1D4ED8", fontsize=7.8)

    # Branch 2 (Bottom): Optional Fast Cascade Screener
    box(20.5, 8.0, 22, 15, "Nhánh phụ (Biến thể tăng tốc):\n• Token TF-IDF (1–2 gram, 50k)\n• 40 đặc trưng bảo mật số\n• Calibrated Stage-1 LR (T₁=0.75)", fc="#FEF3C7", ec="#D97706", fontsize=7.9)
    box(47.5, 8.0, 21, 15, "Cổng Selective Cascade\n• Chốt sớm 89.79% ca rõ ràng\n• 10.21% ca [0.15; 0.82] -> LineAttn\n• Nhanh 1.75× (đánh đổi OOD)", fc="#FDE68A", ec="#B45309", fontsize=7.9)

    # Output & XAI
    box(76.5, 30.5, 22, 18, "Dự báo & Khóa ngưỡng τ*\n• LineAttnNet: F1=99.61% (0 FN),\n  OWASP 1.2 F1=89.63%\n• Xác suất p̂ trong (0,1)\n• Khóa τ* từ tập Validation", fc="#DCFCE7", ec="#16A34A", fontsize=7.8)
    box(76.5, 7.5, 22, 17.5, "Giải thích hậu kiểm (XAI)\n& Định vị SAST Semgrep v2\n• Occlusion Saliency (Δp dòng)\n• LIME-Tabular (40 đặc trưng số)\n• KernelSHAP & MIL Attention αᵢ", fc="#F3E8FF", ec="#7C3AED", fontsize=7.8)

    arrow(16.0, 31, 20.5, 39)
    arrow(16.0, 25, 20.5, 15.5)
    arrow(42.5, 39, 47.5, 39)
    arrow(42.5, 15.5, 47.5, 15.5)
    arrow(68.5, 41, 76.5, 41, "Mô hình chính", t_pos=0.5, dy=2.1)
    arrow(58.0, 23, 58.0, 29.5, "10.2% ca khó", t_pos=0.5, dy=0.0)
    arrow(68.5, 19, 76.5, 33, "Biến thể nhanh", t_pos=0.30, dy=-2.2)
    arrow(68.5, 32, 76.5, 16, "Trích αᵢ, Δp", t_pos=0.72, dy=-2.0)

    save(fig, "fig04_architecture_v4")


def fig05_multidataset(summary):
    """Section 4.2: Multi-dataset SOTA benchmark across 4 datasets + Juliet Pairwise P-C."""
    md = summary["multi_dataset_sota"]
    eval_v4 = json.loads((ROOT / "experiments/v4_multidomain/results/evaluation_v4.json").read_text(encoding="utf-8"))

    categories = [
        "OWASP 1.1\n(n=4.183)",
        "Juliet 1.3\n(n=824)",
        "Juliet Pairwise P-C\n(459 cặp vá)",
        "OWASP 1.2 Holdout\n(n=2.736)",
        "Devign C/C++\n(n=5.395)",
    ]
    v4_la = [
        md["owasp11_java"]["v4_line_attn"]["f1"] * 100,
        md["juliet13_java"]["v4_line_attn"]["f1"] * 100,
        eval_v4["juliet_pairwise_primevul"]["v4_line_attn"]["P_C"] * 100,
        md["owasp12_java_holdout"]["v4_line_attn"]["f1"] * 100,
        md["devign_c_cpp"]["models"]["v4_line_attn"]["f1"] * 100,
    ]
    v4_cas = [
        md["owasp11_java"]["v4_selective_cascade"]["f1"] * 100,
        md["juliet13_java"]["v4_selective_cascade"]["f1"] * 100,
        eval_v4["juliet_pairwise_primevul"]["v4_selective_cascade"]["P_C"] * 100,
        md["owasp12_java_holdout"]["v4_selective_cascade"]["f1"] * 100,
        md["devign_c_cpp"]["models"]["v4_selective_cascade"]["f1"] * 100,
    ]
    cnn = [
        md["owasp11_java"]["textcnn_baseline"]["f1"] * 100,
        md["juliet13_java"]["textcnn_baseline"]["f1"] * 100,
        eval_v4["juliet_pairwise_primevul"]["textcnn_baseline"]["P_C"] * 100,
        md["owasp12_java_holdout"]["textcnn_baseline"]["f1"] * 100,
        md["devign_c_cpp"]["models"]["textcnn_baseline"]["f1"] * 100,
    ]

    x = np.arange(len(categories))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.6, 4.5))
    b1 = ax.bar(x - w, v4_la, w, label="DT074-V4 LineAttnNet (Mô hình chính)", color=PALETTE["blue"])
    b2 = ax.bar(x, v4_cas, w, label="V4 Selective Cascade (Biến thể tăng tốc 1,75×)", color=PALETTE["teal"])
    b3 = ax.bar(x + w, cnn, w, label="TextCNN / CNN1D Baseline (Kim, 2014)", color=PALETTE["amber"])

    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9.2)
    ax.set_ylim(0, 112)
    ax.set_ylabel("F1-score / Pairwise P-C (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Đối sánh đa tập dữ liệu (4 tập độc lập & đánh giá cặp bản vá PrimeVul P-C)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    save(fig, "fig05_sota_multidataset")


def fig06_roc_pr(summary):
    """Section 4.3: ROC and PR curves across all models on test (n = 5,007)."""
    curves = summary["curves"]
    bt = summary["baseline_table"]
    order = [
        ("v4_line_attn", "LineAttnNet (Ours)", PALETTE["blue"], 2.4, "-"),
        ("v4_selective_cascade", "V4 Cascade (Ours)", PALETTE["teal"], 2.1, "-"),
        ("textcnn_baseline", "TextCNN (CNN1D)", PALETTE["amber"], 1.7, "--"),
        ("bilstm_baseline", "BiLSTM", PALETTE["purple"], 1.6, "-."),
        ("bigru_baseline", "BiGRU", PALETTE["red"], 1.5, ":"),
        ("char_svm", "Char TF-IDF + SVM", "#0284C7", 1.4, "--"),
        ("token_lr", "Token TF-IDF + LR", PALETTE["slate"], 1.4, "-."),
        ("complement_nb", "Complement NB", "#94A3B8", 1.3, ":"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    for k, name, col, lw, ls in order:
        c = curves[k]
        m = bt[k]
        ax1.plot(c["roc_fpr"], c["roc_tpr"], color=col, lw=lw, ls=ls, label=f"{name} (AUROC={m['roc_auc']:.4f})")
        ax2.plot(c["pr_recall"], c["pr_precision"], color=col, lw=lw, ls=ls, label=f"{name} (AUPRC={m['pr_auc']:.4f})")

    ax1.plot([0, 1], [0, 1], color="#CBD5E1", lw=1.0, ls="--")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(0.60, 1.01)
    ax1.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("True Positive Rate (Recall)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Đường cong ROC toàn bộ mô hình (Test, n=5.007)", fontsize=10.6, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True)

    prev = bt["v4_line_attn"]["positives"] / bt["v4_line_attn"]["n"]
    ax2.axhline(prev, color="#CBD5E1", lw=1.0, ls="--", label=f"No-skill ({prev:.3f})")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(0.65, 1.01)
    ax2.set_xlabel("Recall", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Precision", fontsize=10, fontweight="bold")
    ax2.set_title("B. Đường cong Precision–Recall (Test, n=5.007)", fontsize=10.6, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.8, frameon=True)

    fig.tight_layout()
    save(fig, "fig06_roc_pr_curves")


def fig07_confusion(summary):
    """Section 4.4: Side-by-side Confusion Matrices (LineAttnNet, V4 Cascade, BiLSTM)."""
    bt = summary["baseline_table"]
    models = [
        ("v4_line_attn", "DT074-V4 LineAttnNet (Đầy đủ)"),
        ("v4_selective_cascade", "DT074-V4 Selective Cascade"),
        ("bilstm_baseline", "BiLSTM Baseline"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))
    for ax, (k, title) in zip(axes, models):
        m = bt[k]
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        im = ax.imshow(mat, cmap="Blues")
        ax.grid(False)
        for r in range(2):
            for c in range(2):
                val = mat[r, c]
                lbl = [["TN", "FP"], ["FN", "TP"]][r][c]
                color = "white" if val > mat.max() * 0.5 else "#0F172A"
                ax.text(c, r, f"{lbl}\n{val:,}", ha="center", va="center", fontsize=11, fontweight="bold", color=color)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Dự báo: An toàn", "Dự báo: Lỗ hổng"], fontsize=8.8)
        ax.set_yticklabels(["Thực: An toàn", "Thực: Lỗ hổng"], fontsize=8.8)
        ax.set_title(f"{title}\n(ACC={m['accuracy']*100:.2f}%, F1={m['f1']*100:.2f}%)", fontsize=9.6, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig07_confusion_matrices")


def fig08_bootstrap_ci(summary):
    """Section 4.5: Paired Group Bootstrap 95% CI Forest Plot (LineAttnNet vs Baselines)."""
    st = summary["statistical_tests"]["v4_line_attn"]
    comps = [
        ("textcnn_baseline", "vs TextCNN (CNN1D)"),
        ("bilstm_baseline", "vs BiLSTM"),
        ("bigru_baseline", "vs BiGRU"),
        ("char_svm", "vs Char SVM"),
        ("token_lr", "vs Token LR"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.0), sharey=True)
    metrics_cfg = [
        ("delta_f1", "ΔF1@τ* (điểm %)", PALETTE["blue"]),
        ("delta_acc", "ΔACC@τ* (điểm %)", PALETTE["teal"]),
        ("delta_auprc", "ΔAUPRC (điểm %)", PALETTE["purple"]),
    ]
    y_pos = np.arange(len(comps))[::-1]
    for ax, (m_key, xlabel, col) in zip(axes, metrics_cfg):
        ax.axvline(0.0, color="#DC2626", ls="--", lw=1.2)
        for y, (ck, _) in zip(y_pos, comps):
            d = st[ck][m_key]
            mean_pct = d["mean"] * 100
            lo_pct, hi_pct = d["ci95"][0] * 100, d["ci95"][1] * 100
            ax.errorbar(mean_pct, y, xerr=[[mean_pct - lo_pct], [hi_pct - mean_pct]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=6)
            ax.text(hi_pct + 0.04, y, f"+{mean_pct:.2f}%", va="center", fontsize=8.3, fontweight="bold", color="#0F172A")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([lbl for _, lbl in comps], fontsize=9.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9.8, fontweight="bold")
        ax.margins(x=0.28)
    fig.suptitle("Thống kê suy luận: Chênh lệch hiệu năng LineAttnNet so với các Baseline (Bootstrap 2.000 lần, CI 95%)", fontsize=11.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "fig08_bootstrap_ci95")


def fig09_calibration(summary):
    """Section 4.6: Probability Calibration Reliability Diagram (Before vs After Temperature Scaling)."""
    cal = summary["calibration"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))

    def aggregate_sparse_bins(bins, min_count=12):
        pts = []
        buf_n, buf_p, buf_y = 0, 0.0, 0.0
        for b in bins:
            if b["obs_freq"] is None or b["count"] == 0:
                continue
            buf_n += b["count"]
            buf_p += b["mean_pred"] * b["count"]
            buf_y += b["obs_freq"] * b["count"]
            if buf_n >= min_count:
                pts.append((buf_p / buf_n, buf_y / buf_n))
                buf_n, buf_p, buf_y = 0, 0.0, 0.0
        if buf_n > 0:
            pts.append((buf_p / buf_n, buf_y / buf_n))
        return [p[0] for p in pts], [p[1] for p in pts]

    def plot_rel(ax, bins_raw, bins_cal, title, raw_lbl, cal_lbl):
        ax.plot([0, 1], [0, 1], "--", color="#64748B", lw=1.3, label="Lý tưởng (y = x)")
        rx, ry = aggregate_sparse_bins(bins_raw, min_count=15)
        cx, cy = aggregate_sparse_bins(bins_cal, min_count=15)
        ax.plot(rx, ry, "s--", color=PALETTE["amber"], lw=1.8, markersize=6, label=raw_lbl)
        ax.plot(cx, cy, "o-", color=PALETTE["blue"], lw=2.2, markersize=6.5, label=cal_lbl)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Xác suất dự báo trung bình (Predicted probability)", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Tần suất thực nghiệm quan sát (Observed frequency)", fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8.3, frameon=True)

    plot_rel(
        ax1,
        cal["v4_line_attn_uncalibrated"]["bins"],
        cal["v4_line_attn_calibrated"]["bins"],
        "A. Reliability Diagram — LineAttnNet (Mô hình chính)",
        f"Gốc chưa chia T (ECE={cal['v4_line_attn_uncalibrated']['ece10']:.4f}, Brier={cal['v4_line_attn_uncalibrated']['brier']:.4f})",
        f"Chia T=1,370 từ Val (ECE={cal['v4_line_attn_calibrated']['ece10']:.4f}, F1=99,61%)",
    )
    plot_rel(
        ax2,
        cal["stage1_bins_raw"],
        cal["v4_selective_cascade"]["bins"],
        "B. Reliability Diagram — Biến thể V4 Selective Cascade",
        f"Tầng 1 gốc chưa hiệu chuẩn (ECE={cal['stage1_uncalibrated_ece10']:.4f})",
        f"Sau Temp. Scaling + Cascade (ECE={cal['v4_selective_cascade']['ece10']:.4f})",
    )
    fig.tight_layout()
    save(fig, "fig09_reliability_calibration")


def fig10_dca(summary):
    """Section 4.7: Decision-Curve Analysis (Net Benefit across threshold probabilities)."""
    dca = summary["dca"]
    pt = dca["pt"]
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ax.plot(pt, dca["v4_line_attn"], color=PALETTE["blue"], lw=2.4, label="DT074-V4 LineAttnNet (Đề xuất)")
    ax.plot(pt, dca["v4_selective_cascade"], color=PALETTE["teal"], lw=2.1, ls="-.", label="DT074-V4 Selective Cascade")
    ax.plot(pt, dca["textcnn_baseline"], color=PALETTE["amber"], lw=1.7, ls="--", label="TextCNN Baseline")
    ax.plot(pt, dca["token_lr"], color=PALETTE["purple"], lw=1.5, ls=":", label="Token TF-IDF + LR")
    ax.plot(pt, dca["treat_all"], color="#94A3B8", lw=1.4, ls="--", label="Treat-All (Cảnh báo mọi tệp)")
    ax.plot(pt, dca["treat_none"], color="#0F172A", lw=1.2, ls="-", label="Treat-None (Không cảnh báo)")

    ax.set_xlim(0.05, 0.90)
    ax.set_ylim(-0.05, 0.58)
    ax.set_xlabel("Ngưỡng xác suất rủi ro quyết định pₜ (Threshold probability)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("Giá trị quyết định ròng (Net Benefit)", fontsize=10.2, fontweight="bold")
    ax.set_title("Phân tích Đường cong Quyết định (Decision-Curve Analysis — DCA trên tập Test)", fontsize=11.2, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.8, frameon=True)
    save(fig, "fig10_dca_curve")


def fig11_seed_stability(summary):
    """Section 4.8: Seed stability boxplot + scatter across 3 independent seeds (42, 123, 2026)."""
    ss = summary["seed_stability"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2))

    la_rows = ss["v4_line_attn"]
    metrics_la = [
        ("ACC@τ*", [r["accuracy"] * 100 for r in la_rows]),
        ("F1@τ*", [r["f1"] * 100 for r in la_rows]),
        ("AUROC", [r["roc_auc"] * 100 for r in la_rows]),
        ("AUPRC", [r["pr_auc"] * 100 for r in la_rows]),
    ]
    bp = ax1.boxplot([vals for _, vals in metrics_la], tick_labels=[k for k, _ in metrics_la], patch_artist=True, widths=0.45)
    for patch in bp["boxes"]:
        patch.set_facecolor("#DBEAFE")
        patch.set_edgecolor(PALETTE["blue"])
    for i, (_, vals) in enumerate(metrics_la, start=1):
        ax1.scatter([i] * len(vals), vals, color=PALETTE["red"], zorder=5, s=36)
        ax1.text(i, max(vals) + 0.12, f"{np.mean(vals):.2f}±{np.std(vals):.2f}%", ha="center", fontsize=8.3, fontweight="bold")
    ax1.set_ylim(98.5, 100.3)
    ax1.set_ylabel("Giá trị chỉ số trên Test (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Độ ổn định của LineAttnNet qua 3 Seeds (42, 123, 2026)", fontsize=10.5, fontweight="bold")

    model_keys = [
        ("v4_line_attn", "LineAttnNet"),
        ("v4_selective_cascade", "V4 Cascade"),
        ("textcnn_baseline", "TextCNN"),
        ("bilstm_baseline", "BiLSTM"),
        ("bigru_baseline", "BiGRU"),
    ]
    f1_lists = [[r["f1"] * 100 for r in ss[k]] for k, _ in model_keys]
    bp2 = ax2.boxplot(f1_lists, tick_labels=[lbl for _, lbl in model_keys], patch_artist=True, widths=0.45)
    for patch, col in zip(bp2["boxes"], ["#DBEAFE", "#CCFBF1", "#FEF3C7", "#F3E8FF", "#FEE2E2"]):
        patch.set_facecolor(col)
    for i, vals in enumerate(f1_lists, start=1):
        ax2.scatter([i] * len(vals), vals, color="#0F172A", zorder=5, s=30)
    ax2.set_ylabel("Test F1@τ* qua 3 Seeds (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B. So sánh độ phân tán F1 theo Seed giữa các mô hình", fontsize=10.5, fontweight="bold")

    fig.tight_layout()
    save(fig, "fig11_seed_stability")


def fig12_length_bins(summary):
    """Section 4.9: Performance across code length bins with locked validation threshold tau*."""
    bins = summary["length_bins"]
    x = np.arange(len(bins))
    labels = [b["bin"] for b in bins]
    counts = [b["n"] for b in bins]
    auroc = [b["v4_line_attn_auroc"] for b in bins]
    auprc = [b["v4_line_attn_auprc"] for b in bins]
    f1_la = [b["v4_line_attn_f1"] for b in bins]
    f1_cnn = [b["textcnn_f1"] for b in bins]
    ci_lo = [b["auprc_ci95"][0] for b in bins]
    ci_hi = [b["auprc_ci95"][1] for b in bins]

    fig, ax1 = plt.subplots(figsize=(10.0, 4.4))
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.bar(x, counts, width=0.48, color="#E2E8F0", alpha=0.55, label="Số mẫu n (cột xám)")
    ax2.set_ylabel("Số lượng mẫu Test (n)", fontsize=9.8, color="#475569", fontweight="bold")

    ax1.plot(x, auroc, "o-", color=PALETTE["blue"], lw=2.2, label="LineAttnNet AUROC")
    ax1.plot(x, auprc, "s-", color=PALETTE["teal"], lw=2.2, label="LineAttnNet AUPRC (kèm dải CI95)")
    ax1.fill_between(x, ci_lo, ci_hi, color=PALETTE["teal"], alpha=0.16)
    ax1.plot(x, f1_la, "^-", color=PALETTE["green"], lw=2.0, label="LineAttnNet F1@τ*")
    ax1.plot(x, f1_cnn, "d--", color=PALETTE["amber"], lw=1.8, label="TextCNN (512-tok) F1@τ*")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{l}\n(n={c})" for l, c in zip(labels, counts)], fontsize=9)
    ax1.set_ylim(0.82, 1.015)
    ax1.set_ylabel("Chỉ số hiệu năng (AUROC / AUPRC / F1@τ*)", fontsize=10, fontweight="bold")
    ax1.set_title("Độ ổn định hiệu năng theo độ dài mã nguồn (τ* khóa từ Validation, Bootstrap B=600)", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower left", fontsize=8.6, frameon=True)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)
    save(fig, "fig12_length_bins")


def fig13_ablation(summary):
    """Section 4.10: Component-by-component Ablation Study of DT074-V4."""
    ab = summary["ablation"]
    variants = [
        ("full_v4_line_attn", "Đầy đủ LineAttnNet (V4)"),
        ("wo_gated_mil_attention", "Bỏ Gated MIL Attention\n(Chỉ dùng Line MaxPool)"),
        ("wo_pairwise_and_cwe_loss", "Bỏ Pairwise Margin +\nAux CWE Loss (Chỉ BCE)"),
        ("wo_line_hierarchy_flat_cnn", "Bỏ phân cấp dòng\n(Flat 512-tok TextCNN)"),
    ]
    labels = [lbl for _, lbl in variants]
    overall_f1 = [ab[k]["f1"] * 100 for k, _ in variants]
    juliet_f1 = [ab[k]["juliet_f1"] * 100 for k, _ in variants]
    owasp12_f1 = [ab[k]["owasp12_f1"] * 100 for k, _ in variants]

    x = np.arange(len(variants))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.4, 4.4))
    b1 = ax.bar(x - w, overall_f1, w, label="Overall Test F1 (%)", color=PALETTE["blue"])
    b2 = ax.bar(x, juliet_f1, w, label="Juliet 1.3 Test F1 (%)", color=PALETTE["teal"])
    b3 = ax.bar(x + w, owasp12_f1, w, label="OWASP 1.2 Holdout F1 (%)", color=PALETTE["purple"])

    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylim(40, 108)
    ax.set_ylabel("F1-score (%)", fontsize=10.2, fontweight="bold")
    ax.set_title("Nghiên cứu Ablation: Vai trò của từng thành phần trong kiến trúc LineAttnNet", fontsize=11.2, fontweight="bold")
    ax.legend(loc="lower left", fontsize=9, frameon=True)
    save(fig, "fig13_ablation_v4")


def fig14_xai_occlusion(summary):
    """Section 4.11a: Line-by-line Occlusion Saliency (delta p) on a held-out SQL Injection test sample."""
    xai = summary["xai"]
    lines = xai["lines"]
    pos = [f"L{r['orig_line']}" for r in lines]
    dp = [r["occlusion_delta_p"] for r in lines]
    cols = [PALETTE["blue"] if v >= 0 else PALETTE["red"] for v in dp]

    fig, ax = plt.subplots(figsize=(10.8, 4.3))
    bars = ax.bar(range(len(lines)), dp, color=cols, width=0.68, edgecolor="#1E293B", linewidth=0.5)
    ax.axhline(0.0, color="#334155", lw=1.0)
    ax.set_xticks(range(len(lines)))
    ax.set_xticklabels(pos, rotation=45, fontsize=8.2)
    ax.set_ylabel("Độ sụt xác suất lỗ hổng Δp (Occlusion)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Vị trí dòng mã gốc trong tệp kiểm thử (Test CWE-89 SQL Injection)", fontsize=10, fontweight="bold")
    ax.set_title(f"Giải thích hậu kiểm Occlusion Saliency theo dòng mã (p̂ gốc = {xai['base_probability']:.4f})", fontsize=11, fontweight="bold")

    # Annotate top 3 positive lines with token snippet
    top3 = sorted( enumerate(lines), key=lambda t: t[1]["occlusion_delta_p"], reverse=True )[:3]
    for idx, row in top3:
        if row["occlusion_delta_p"] > 0.002:
            snippet = row["tokens_preview"][:28]
            ax.annotate(
                f"L{row['orig_line']}: {snippet}",
                xy=(idx, row["occlusion_delta_p"]),
                xytext=(max(0, idx - 3), row["occlusion_delta_p"] + max(dp) * 0.16),
                fontsize=8,
                fontweight="bold",
                color="#1E3A8A",
                arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.0),
            )
    ax.margins(y=0.25)
    save(fig, "fig14_xai_occlusion")


def fig15_xai_lime_shap(summary):
    """Section 4.11b: LIME-Tabular on numeric security features + KernelSHAP & MIL Attention consensus."""
    xai = summary["xai"]
    lime_rows = xai["lime_tabular"][:9][::-1]
    lines = xai["lines"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    f_names = [r["feature"] for r in lime_rows]
    f_vals = [r["contribution"] for r in lime_rows]
    f_cols = [PALETTE["green"] if v >= 0 else PALETTE["red"] for v in f_vals]
    ax1.barh(f_names, f_vals, color=f_cols, edgecolor="#1E293B", linewidth=0.5)
    ax1.axvline(0.0, color="#334155", lw=1.0)
    ax1.set_xlabel("Đóng góp cục bộ LIME (nsamples = 5.000)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. LIME-Tabular trên 40 đặc trưng bảo mật số", fontsize=10.5, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=8.5)

    x_idx = np.arange(len(lines))
    shap_v = np.array([r["kernel_shap"] for r in lines])
    att_v = np.array([r["mil_attention"] for r in lines])
    # Scale attention to same visual range for dual-overlay comparison
    scale = (np.max(np.abs(shap_v)) / max(1e-6, np.max(att_v))) if np.max(np.abs(shap_v)) > 0 else 1.0
    ax2.bar(x_idx, shap_v, color=PALETTE["blue"], alpha=0.78, label="KernelSHAP theo dòng")
    ax2.plot(x_idx, att_v * scale, "o-", color=PALETTE["amber"], lw=1.8, markersize=4.5, label="Trọng số MIL Attention αᵢ (quy chuẩn)")
    ax2.axhline(0.0, color="#334155", lw=0.9)
    ax2.set_xticks(x_idx[::2])
    ax2.set_xticklabels([f"L{lines[i]['orig_line']}" for i in x_idx[::2]], rotation=45, fontsize=8)
    ax2.set_xlabel("Vị trí dòng mã (không tính padding)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Giá trị đóng góp SHAP / Attention", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Đồng thuận giữa KernelSHAP & Gated MIL Attention", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True)

    fig.tight_layout()
    save(fig, "fig15_xai_lime_shap")


def fig16_leakage_splits(summary, split_lengths):
    """Section 4.12: Overlaid density histogram across Train / Validation / Test splits."""
    sp = summary["leakage_audit"]["splits"]
    fig, ax = plt.subplots(figsize=(9.8, 4.2))
    bins = np.linspace(0, 150, 32)
    ax.hist(np.clip(split_lengths["train"], 0, 150), bins=bins, density=True, alpha=0.45, color=PALETTE["blue"], label=f"Train (n={sp['train']['n']:,}, pos={sp['train']['pos_rate']*100:.1f}%)")
    ax.hist(np.clip(split_lengths["val"], 0, 150), bins=bins, density=True, alpha=0.45, color=PALETTE["amber"], label=f"Validation (n={sp['val']['n']:,}, pos={sp['val']['pos_rate']*100:.1f}%)")
    ax.hist(np.clip(split_lengths["test"], 0, 150), bins=bins, density=True, alpha=0.45, color=PALETTE["green"], label=f"Test (n={sp['test']['n']:,}, pos={sp['test']['pos_rate']*100:.1f}%)")
    ax.set_xlabel("Số dòng mã sạch của mẫu (Sequence length in lines)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mật độ phân phối (Density)", fontsize=10, fontweight="bold")
    ax.set_title("Kiểm chứng phân phối đồng nhất & tách tập mù giữa Train / Validation / Test (0% trùng hash/group/pair)", fontsize=10.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9.2, frameon=True)
    save(fig, "fig16_leakage_splits")


def fig17_security_gate():
    """Section 5 / Application: CI/CD Security Gate & Semgrep v2 Localization benchmark."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))

    # Left: Semgrep v1 vs Semgrep v2 localization recall & precision on 160 OWASP cases + 22 fixtures
    metrics_loc = ["22 Fixture hồi quy\n(F1 %)", "16 tệp DEMO_JAVA\n(Accuracy %)", "160 ca OWASP\n(Recall định vị %)"]
    v1_vals = [100.0, 100.0, 18.75]
    v2_vals = [100.0, 100.0, 90.00]
    x = np.arange(len(metrics_loc))
    w = 0.32
    b1 = ax1.bar(x - w / 2, v1_vals, w, label="Bộ quy tắc v1 (ban đầu)", color=PALETTE["slate"])
    b2 = ax1.bar(x + w / 2, v2_vals, w, label="Bộ quy tắc Semgrep v2 (FQN + Propagator)", color=PALETTE["teal"])
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_loc, fontsize=9)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Tỷ lệ (%)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Hiệu quả định vị dòng lỗi SAST Semgrep v2", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Right: CI/CD Gate benchmark latency & detection across 7 scenarios
    gate_bench = json.loads((ROOT / "results/security_gate_benchmark.json").read_text(encoding="utf-8"))
    cases = [c["name"].replace("-", "\n") for c in gate_bench["cases"]]
    secs = [c["duration_seconds"] for c in gate_bench["cases"]]
    cols = [PALETTE["green"] if c["expected_decision"] == "PASS" else PALETTE["red"] for c in gate_bench["cases"]]
    bars = ax2.bar(cases, secs, color=cols, width=0.55)
    for b, c in zip(bars, gate_bench["cases"]):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{c['decision']}\n({b.get_height():.1f}s)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.set_ylim(0, max(secs) * 1.32)
    ax2.set_ylabel("Thời gian quét toàn cổng CI/CD (giây)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Benchmark CI/CD Security Gate (5/5 chặn đúng, 0/2 báo nhầm)", fontsize=10.5, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=7.8)

    fig.tight_layout()
    save(fig, "fig17_security_gate")


def main():
    summary = json.loads((ROOT / "docs/tables/v4_academic_summary.json").read_text(encoding="utf-8"))
    manifest_v4 = json.loads((ROOT / "experiments/v4_multidomain/data/manifest.json").read_text(encoding="utf-8"))
    split_lengths = json.loads((ROOT / "experiments/v4_multidomain/results/academic_suite/split_line_lengths.json").read_text(encoding="utf-8"))

    fig01_survey()
    fig02_data_raw(manifest_v4)
    fig03_data_clean(manifest_v4, split_lengths)
    fig04_architecture()
    fig05_multidataset(summary)
    fig06_roc_pr(summary)
    fig07_confusion(summary)
    fig08_bootstrap_ci(summary)
    fig09_calibration(summary)
    fig10_dca(summary)
    fig11_seed_stability(summary)
    fig12_length_bins(summary)
    fig13_ablation(summary)
    fig14_xai_occlusion(summary)
    fig15_xai_lime_shap(summary)
    fig16_leakage_splits(summary, split_lengths)
    fig17_security_gate()
    print("ALL 17 FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
