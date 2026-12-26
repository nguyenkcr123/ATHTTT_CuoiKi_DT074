"""Build standalone HTML report for DT074-V4 multi-domain LineAttn Cascade & Semgrep v2 localization."""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'


def pct(x):
    return f'{x * 100:.2f}%' if isinstance(x, (int, float)) else '—'


def num(x, d=4):
    return f'{x:.{d}f}' if isinstance(x, (int, float)) else '—'


def main():
    ev = json.loads((RESULTS / 'evaluation_v4.json').read_text(encoding='utf-8'))
    manifest = json.loads((HERE / 'data/manifest.json').read_text(encoding='utf-8'))
    frozen = json.loads((RESULTS / 'frozen_v4.json').read_text(encoding='utf-8'))

    names = {
        'token_lr': 'Token TF-IDF + LR (V4 split)',
        'char_svm': 'Char TF-IDF + Linear SVM (V4 split)',
        'stage1_lr_sec': 'Stage-1 Calibrated LR + SecFeatures',
        'textcnn_baseline': 'TextCNN (Kim 2014 / V3 arch on V4 split)',
        'v4_line_attn': 'DT074-V4 LineAttnNet (Full)',
        'v4_selective_cascade': 'DT074-V4 Selective LineAttn Cascade (Đề xuất)',
        'v3_selective_frozen': 'DT074-V3 SelectiveCNN (Đóng băng, chỉ train OWASP 1.1)',
    }

    rows_main = []
    for k in ['token_lr', 'char_svm', 'stage1_lr_sec', 'textcnn_baseline', 'v4_line_attn', 'v4_selective_cascade', 'v3_selective_frozen']:
        ov = ev['overall'][k]
        jl = ev['by_domain']['juliet'][k]
        ow = ev['by_domain']['owasp11'][k]
        pw = ev['juliet_pairwise_primevul'][k]
        bold = ' style="font-weight:700;background:#eef7f5"' if k == 'v4_selective_cascade' else ''
        rows_main.append(
            f'<tr{bold}><td>{html.escape(names[k])}</td>'
            f'<td>{pct(ov["f1"])}</td><td>{num(ov["ece10"])}</td><td>{num(ov["brier"])}</td>'
            f'<td>{pct(jl["f1"])}</td><td>{pct(jl["fpr"])}</td><td>{pct(pw["P_C"])}</td>'
            f'<td>{pct(ow["f1"])}</td></tr>'
        )

    rows_o12 = []
    for k in ['textcnn_baseline', 'v4_line_attn', 'v4_selective_cascade', 'v3_selective_frozen']:
        r = ev['owasp12_external_holdout'][k]
        rows_o12.append(
            f'<tr><td>{html.escape(names[k])}</td><td>{pct(r["f1"])}</td><td>{pct(r["precision"])}</td>'
            f'<td>{pct(r["recall"])}</td><td>{pct(r["fpr"])}</td><td>{num(r["ece10"])}</td></tr>'
        )

    rows_demo = []
    for f in ev['demo_java_paired']['files']:
        rows_demo.append(
            f'<tr><td>{html.escape(f["file"])}</td><td>{"Có lỗi" if f["expected_label"] else "Đã sửa"}</td>'
            f'<td>{"Cảnh báo" if f["v3_pred"] else "An toàn"} ({f["v3_score"]:.3f})</td>'
            f'<td>{"Cảnh báo" if f["v4_pred"] else "An toàn"} ({f["v4_score"]:.3f})</td>'
            f'<td>{html.escape(f["v4_top_cwe"])}</td></tr>'
        )

    lat = ev['latency_cpu_batch1']
    gate = frozen['ensemble']['v4_selective_cascade']
    d_v3 = ev['demo_java_paired']['v3_selective_cnn']
    d_v4 = ev['demo_java_paired']['v4_selective_cascade']

    boot_rows = []
    for key, label in [
        ('v4_cascade_vs_textcnn_overall', 'V4 Cascade − TextCNN (Tổng thể)'),
        ('v4_cascade_vs_textcnn_juliet', 'V4 Cascade − TextCNN (Juliet)'),
        ('v4_cascade_vs_v3_frozen_juliet', 'V4 Cascade − V3 Đóng băng (Juliet)'),
        ('v4_cascade_vs_v4_line_attn_overall', 'V4 Cascade − V4 LineAttnNet Đầy đủ'),
    ]:
        b = ev['bootstrap_ci95'][key]
        boot_rows.append(
            f'<tr><td>{html.escape(label)}</td>'
            f'<td>{b["f1_diff_mean"]*100:+.2f} điểm %</td>'
            f'<td>[{b["f1_diff_ci95"][0]*100:+.2f}; {b["f1_diff_ci95"][1]*100:+.2f}] điểm %</td>'
            f'<td>{b["fpr_reduction_mean"]*100:+.2f} điểm %</td></tr>'
        )

    page = f'''<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>DT074-V4 · Báo cáo thực nghiệm đa miền &amp; LineAttnNet</title>
<style>
body{{font:15px/1.6 system-ui,-apple-system,sans-serif;max-width:1120px;margin:32px auto;padding:0 20px;color:#172938;background:#f4f7f9}}
main{{background:#fff;border:1px solid #d9e3ea;border-radius:14px;padding:28px 32px}}
h1{{margin:0 0 8px;font-size:26px}}h2{{margin:26px 0 10px;font-size:19px;border-bottom:1px solid #e4ecf1;padding-bottom:6px}}
table{{width:100%;border-collapse:collapse;font-size:13.5px;margin:12px 0}}
th,td{{text-align:left;padding:9px 8px;border-bottom:1px solid #e4ecf1}}th{{background:#f0f5f8;color:#33495a}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:16px 0}}
.card{{background:#f4faf9;border:1px solid #c5ddd9;border-radius:10px;padding:12px 14px}}
.card span{{display:block;font-size:12px;color:#4f6676}}.card strong{{font-size:20px;color:#0e5c53}}
.note{{font-size:12.5px;color:#5b6e7d}}
</style></head><body><main>
<h1>DT074-V4: Multi-Domain Line-Attention Selective Cascade</h1>
<p class="note">Thí nghiệm độc lập với V1–V3 (seed chia mới {manifest["split_seed"]}, không rò rỉ ID/hash/template/group). Train={manifest["partitions"]["train"]["total"]}, Val={manifest["partitions"]["validation"]["total"]}, Test={manifest["partitions"]["test"]["total"]} (OWASP 1.1 + Juliet 1.3), Holdout ngoài OWASP 1.2={manifest["partitions"]["owasp12_holdout"]["total"]}.</p>

<div class="cards">
  <div class="card"><span>V4 Cascade F1 tổng thể</span><strong>{pct(ev["overall"]["v4_selective_cascade"]["f1"])}</strong></div>
  <div class="card"><span>Juliet F1 (vs V3 {pct(ev["by_domain"]["juliet"]["v3_selective_frozen"]["f1"])})</span><strong>{pct(ev["by_domain"]["juliet"]["v4_selective_cascade"]["f1"])}</strong></div>
  <div class="card"><span>Juliet Pairwise P-C (PrimeVul)</span><strong>{pct(ev["juliet_pairwise_primevul"]["v4_selective_cascade"]["P_C"])}</strong></div>
  <div class="card"><span>CWE Accuracy (LineAttnNet)</span><strong>{pct(ev["v4_line_attn_cwe_accuracy"])}</strong></div>
  <div class="card"><span>CPU Batch-1 Mean Latency</span><strong>{lat["v4_cascade_ms_mean"]:.3f} ms ({lat["speedup_ratio"]:.2f}×)</strong></div>
</div>

<h2>1. So sánh trên tập Test đa miền (5.007 mẫu, 3-seed ensemble)</h2>
<table>
  <thead><tr><th>Mô hình</th><th>Overall F1</th><th>ECE-10 ↓</th><th>Brier ↓</th><th>Juliet F1</th><th>Juliet FPR ↓</th><th>Juliet P-C ↑</th><th>OWASP 1.1 F1</th></tr></thead>
  <tbody>{''.join(rows_main)}</tbody>
</table>
<p class="note">Cổng cascade V4 đóng băng trên validation: [{gate["low"]}, {gate["high"]}], ngưỡng={gate["threshold"]:.3f}; chỉ gọi LineAttnNet trên {pct(ev["cascade_neural_fraction_on_test"])} mẫu test, trả xác suất hiệu chuẩn bằng Temperature Scaling (không trả cứng 0/1).</p>

<h2>2. Khoảng tin cậy Bootstrap 95% theo nhóm (1.000 lần)</h2>
<table>
  <thead><tr><th>Phép so sánh</th><th>Chênh lệch F1</th><th>CI 95% F1</th><th>Giảm FPR</th></tr></thead>
  <tbody>{''.join(boot_rows)}</tbody>
</table>

<h2>3. Tốc độ suy luận CPU 1 luồng, Batch 1 ({lat["samples"]} mẫu × {lat["trials"]} lượt)</h2>
<p>LineAttnNet đầy đủ: <b>{lat["full_line_attn_ms_mean"]:.3f} ms/mẫu</b> (p95 {lat["full_line_attn_ms_p95"]:.3f} ms) → DT074-V4 Selective Cascade: <b>{lat["v4_cascade_ms_mean"]:.3f} ms/mẫu</b> (p95 {lat["v4_cascade_ms_p95"]:.3f} ms), giảm <b>{lat["latency_reduction_pct"]:.2f}%</b> thời gian (nhanh <b>{lat["speedup_ratio"]:.2f}×</b>), tránh gọi mạng neural trên <b>{(1-lat["neural_called_fraction"])*100:.2f}%</b> mẫu.</p>

<h2>4. Holdout ngoài OWASP 1.2 (2.736 mẫu đã khử trùng với V4 train/val)</h2>
<table>
  <thead><tr><th>Mô hình</th><th>F1</th><th>Precision</th><th>Recall</th><th>FPR ↓</th><th>ECE-10 ↓</th></tr></thead>
  <tbody>{''.join(rows_o12)}</tbody>
</table>

<h2>5. Kiểm tra cặp DEMO_JAVA (8 có lỗi / 8 đã sửa — chưa từng có trong tập train)</h2>
<p>V3 đóng băng: TP={d_v3["tp"]}/8, FP={d_v3["fp"]}/8 (Accuracy {pct(d_v3["accuracy"])}) → <b>V4 Cascade: TP={d_v4["tp"]}/8, FP={d_v4["fp"]}/8 (Accuracy {pct(d_v4["accuracy"])})</b>.</p>
<table>
  <thead><tr><th>File</th><th>Nhãn</th><th>V3 SelectiveCNN</th><th>V4 Selective Cascade</th><th>V4 Top CWE</th></tr></thead>
  <tbody>{''.join(rows_demo)}</tbody>
</table>
</main></body></html>'''

    out_path = RESULTS / 'report_v4.html'
    out_path.write_text(page, encoding='utf-8')
    print('Wrote:', out_path)


if __name__ == '__main__':
    main()
