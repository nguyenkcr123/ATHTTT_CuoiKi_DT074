"""Local browser demo: Java & Python SAST localization (v2), DT074-V4 LineAttn Cascade, and V3 comparison."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import webbrowser
from urllib.parse import urlsplit, parse_qs

ROOT = Path(__file__).resolve().parent
HERE = ROOT / 'experiments/v3_ast'
V4_DIR = ROOT / 'experiments/v4_multidomain'
LOCK = threading.Lock()
MAX_BYTES = 1024 * 1024

_V3_CACHE = {}


def _compare_java_cached(raw, filename='source.java'):
    """Same frozen V3 four-model ensemble as compare_demo.compare_text, with in-memory model cache."""
    import joblib
    import numpy as np
    import torch
    from experiments.v3_ast.ast_utils import sanitize
    from experiments.v3_ast.serving import Serving
    from src.models import scores
    from src.preprocessing import normalize

    torch.set_num_threads(1)
    if not _V3_CACHE:
        seeds = [42, 123, 2026]
        _V3_CACHE['svc'] = Serving()
        _V3_CACHE['rep'] = joblib.load(HERE / 'models/representations.joblib')
        _V3_CACHE['models'] = {s: joblib.load(HERE / f'models/seed{s}/classifiers.joblib') for s in seeds}
        _V3_CACHE['thresholds'] = json.loads((HERE / 'results/ensemble_frozen.json').read_text())['selected']
        _V3_CACHE['seeds'] = seeds

    svc = _V3_CACHE['svc']
    rep = _V3_CACHE['rep']
    models = _V3_CACHE['models']
    thresholds = _V3_CACHE['thresholds']
    seeds = _V3_CACHE['seeds']

    code = normalize(sanitize(raw))
    rows = []
    for key, label, vectorizer in [
        ('token_lr', 'TF-IDF + Logistic Regression', rep.legacy.word),
        ('character_svm', 'Character TF-IDF + Linear SVM', rep.legacy.char),
    ]:
        matrix = vectorizer.transform([code])
        score = float(np.mean([scores(models[s][key], matrix)[0] for s in seeds]))
        threshold = thresholds[key]['threshold']
        rows.append(dict(model=label, key=key, score=score, threshold=threshold,
                         predicted_vulnerable=score >= threshold))

    cnn, _ = svc.predict([code], method='baseline', preprocessed=True)
    cascade, used = svc.predict([code], preprocessed=True)
    for key, label, score, threshold in [
        ('textcnn_paper_adaptation', 'TextCNN (adapted baseline)', float(cnn[0]), thresholds['textcnn_paper_adaptation']['threshold']),
        ('selective', 'DT074-SelectiveCNN (V3)', float(cascade[0]), svc.gates['ensemble']['threshold']),
    ]:
        rows.append(dict(model=label, key=key, score=score, threshold=threshold,
                         predicted_vulnerable=score >= threshold))

    return dict(
        file=filename,
        configuration='Frozen three-seed ensembles; same training split',
        selective_used_cnn=bool(used[0]),
        results=rows,
        note='Điểm V3 chưa hiệu chỉnh xác suất; xem thêm kết quả V4 đã hiệu chuẩn và phân tích tĩnh.',
    )


def summarize(result):
    """Aggregate SAST localization + ML classification (backward-compatible with scan_java_folder.py)."""
    ml_rows = result.get('results') or []
    ml = next((r for r in ml_rows if r['key'] == 'selective'), None)
    attr = result.get('attribution') or {}
    v4 = attr.get('v4')
    localization = result['localization']
    findings = localization.get('findings', [])
    lines = sorted({f['line'] for f in findings})
    ml_alert = bool((ml and ml['predicted_vulnerable']) or (v4 and v4['predicted_vulnerable']))
    ml_lines = [r['line'] for r in attr.get('suspicious_lines', [])[:3]]

    if findings:
        state, title = 'located', 'Phát hiện lỗi bảo mật có vị trí cụ thể'
        detail = 'Vị trí SAST: dòng ' + ', '.join(map(str, lines)) + '. Xem tô sáng dòng/cột, luồng dữ liệu và gợi ý sửa dạng Diff bên dưới.'
    elif ml_alert:
        state, title = 'unlocated_alert', 'Mô hình học máy cảnh báo có khả năng chứa lỗ hổng'
        if ml_lines:
            detail = (
                'Semgrep chưa khớp quy tắc tĩnh; mô hình học máy nghi ngờ mạnh nhất tại dòng '
                + ', '.join(map(str, ml_lines))
                + '. Xem mục Vùng nghi ngờ học máy bên dưới để rà soát.'
            )
        else:
            detail = 'Chưa xác định được dòng cụ thể theo quy tắc tĩnh; cần kiểm tra thêm.'
    elif localization.get('status') != 'complete':
        state, title = 'incomplete', 'Chưa hoàn tất kiểm tra'
        detail = 'Chưa có đủ kết quả để kết luận về file này.'
    else:
        state, title = 'no_finding', 'Chưa phát hiện dấu hiệu lỗ hổng'
        detail = 'Không có phát hiện trong phạm vi quy tắc SAST và mô hình hiện có.'

    return dict(
        state=state,
        title=title,
        detail=detail,
        lines=lines,
        ml_suspicious_lines=ml_lines,
        classifier_predicted_vulnerable=bool(ml['predicted_vulnerable']) if ml else False,
        v4_predicted_vulnerable=bool(v4['predicted_vulnerable']) if v4 else None,
        localization_status=localization.get('status'),
    )


def _load_gate_summary():
    out = {}
    gate_path = ROOT / 'results/security_gate/gate.json'
    bench_path = ROOT / 'results/security_gate_benchmark.json'
    v4_eval = V4_DIR / 'results/evaluation_v4.json'
    if gate_path.is_file():
        g = json.loads(gate_path.read_text(encoding='utf-8'))
        out['workspace_gate'] = {
            'decision': g.get('decision'),
            'duration_seconds': g.get('duration_seconds'),
            'blockers': g.get('blockers', []),
            'sbom_components': g.get('stages', {}).get('sbom', {}).get('component_count'),
            'dep_findings': len(g.get('stages', {}).get('dependencies', {}).get('findings', [])),
        }
    if bench_path.is_file():
        b = json.loads(bench_path.read_text(encoding='utf-8'))
        out['benchmark'] = {
            'detected': b.get('detected_findings'),
            'expected': b.get('expected_findings'),
            'false_blocks': b.get('false_blocks'),
            'expected_pass': b.get('expected_pass_cases'),
            'median_seconds': b.get('median_gate_seconds'),
        }
    if v4_eval.is_file():
        e = json.loads(v4_eval.read_text(encoding='utf-8'))
        c = e.get('overall', {}).get('v4_selective_cascade', {})
        j = e.get('by_domain', {}).get('juliet', {}).get('v4_selective_cascade', {})
        lat = e.get('latency_cpu_batch1', {})
        out['v4_eval'] = {
            'overall_f1': c.get('f1'),
            'juliet_f1': j.get('f1'),
            'ece10': c.get('ece10'),
            'speedup': lat.get('speedup_ratio'),
            'latency_ms': lat.get('v4_cascade_ms_mean'),
        }
    return out


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, content_type='application/json; charset=utf-8'):
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False).encode('utf8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == '/api/health':
            from experiments.v4_multidomain.serving import is_available as v4_ready
            self.send(200, {
                'application': 'DT074',
                'api_version': 4,
                'localization': 'semgrep-v2',
                'v4_ready': v4_ready(),
                'languages': ['java', 'python'],
                'pid': __import__('os').getpid(),
            })
        elif self.path == '/':
            self.send(200, (ROOT / 'web/index.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/report':
            self.send(200, (HERE / 'results/report.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/report-v4':
            p = V4_DIR / 'results/report_v4.html'
            if p.is_file():
                self.send(200, p.read_bytes(), 'text/html; charset=utf-8')
            else:
                self.send(404, {'error': 'Chưa có báo cáo V4.'})
        elif url.path == '/api/gate-summary':
            self.send(200, _load_gate_summary())
        elif url.path == '/api/sample':
            case = parse_qs(url.query).get('case', ['sql'])[0]
            samples = {
                'original': HERE / 'results/demo_input.java',
                'sql': ROOT / 'localization/samples/SqlInjection.java',
                'cipher': ROOT / 'localization/samples/WeakCrypto.java',
                'fixed': ROOT / 'localization/samples/SqlFixed.java',
                'python': ROOT / 'localization/samples/PythonVulnerable.py',
            }
            if case not in samples or not samples[case].is_file():
                self.send(400, {'error': 'Mẫu không hợp lệ.'})
                return
            source = samples[case]
            self.send(200, {'filename': source.name, 'code': source.read_text(encoding='utf8')})
        else:
            self.send(404, {'error': 'Không tìm thấy trang.'})

    def do_POST(self):
        if self.path != '/api/predict':
            self.send(404, {'error': 'Không tìm thấy chức năng.'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= MAX_BYTES:
                self.send(413, {'error': 'Vui lòng dùng file nhỏ hơn 1 MB.'})
                return
            data = json.loads(self.rfile.read(length))
            code = data.get('code')
            filename = data.get('filename', 'source.java')
            if not isinstance(code, str) or not code.strip():
                self.send(400, {'error': 'Hãy chọn file hoặc dán mã Java/Python trước.'})
                return
            if not isinstance(filename, str):
                self.send(400, {'error': 'Tên file không hợp lệ.'})
                return
        except (ValueError, AttributeError, UnicodeDecodeError):
            self.send(400, {'error': 'Dữ liệu gửi lên không hợp lệ.'})
            return

        try:
            with LOCK:
                from localization.engine import detect_language, locate, ScanError
                language = detect_language(code, filename)

                if language == 'java':
                    result = _compare_java_cached(code, filename)
                    from localization.model_attribution import explain_java_models
                    result['attribution'] = explain_java_models(code, v3_result=result, top_k=5)
                else:
                    result = {
                        'file': filename,
                        'configuration': 'Python SAST (Semgrep DT074 v2); mô hình học máy chỉ huấn luyện cho Java.',
                        'selective_used_cnn': False,
                        'results': [],
                        'attribution': None,
                        'note': 'Với mã Python, hệ thống dùng bộ 7 quy tắc SAST Semgrep DT074 v2 (SQLi, Command Injection, Weak Hash, YAML, TLS, eval/exec, Pickle).',
                    }

                result['language'] = language
                try:
                    result['localization'] = locate(code, language=language)
                except ScanError as error:
                    result['localization'] = {'status': 'unavailable', 'language': language, 'findings': [], 'message': str(error)}
                result['analysis'] = summarize(result)
            self.send(200, result)
        except Exception:
            import traceback
            traceback.print_exc()
            self.send(500, {'error': 'Chưa chạy được phân tích. Xem chi tiết trong cửa sổ PowerShell.'})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    except OSError as error:
        ap.exit(1, f'Cannot start web demo: {error}\nTry: python web_demo.py --port 8766\n')
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'Web demo: {url}\nPress Ctrl+C to stop.', flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
