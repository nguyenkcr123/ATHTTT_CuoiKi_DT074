"""Compare frozen baseline ensembles and SelectiveCNN on the same Java input."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from experiments.v3_ast.serving import Serving
from experiments.v3_ast.ast_utils import sanitize
from src.models import scores
from src.preprocessing import normalize

ROOT = Path(__file__).resolve().parent
HERE = ROOT / 'experiments' / 'v3_ast'
SEEDS = [42, 123, 2026]


def compare(source):
    raw = source.read_text(encoding='utf8', errors='replace')
    return compare_text(raw, str(source))


def compare_text(raw, filename='source.java'):
    code = normalize(sanitize(raw))
    svc = Serving()
    rep = joblib.load(HERE / 'models' / 'representations.joblib')
    models = {s: joblib.load(HERE / f'models/seed{s}/classifiers.joblib') for s in SEEDS}
    thresholds = json.loads((HERE / 'results/ensemble_frozen.json').read_text())['selected']
    rows = []
    for key, label, vectorizer in [
        ('token_lr', 'TF-IDF + Logistic Regression', rep.legacy.word),
        ('character_svm', 'Character TF-IDF + Linear SVM', rep.legacy.char),
    ]:
        matrix = vectorizer.transform([code])
        score = float(np.mean([scores(models[s][key], matrix)[0] for s in SEEDS]))
        threshold = thresholds[key]['threshold']
        rows.append(dict(model=label, key=key, score=score, threshold=threshold,
                         predicted_vulnerable=score >= threshold))
    cnn, _ = svc.predict([code], method='baseline', preprocessed=True)
    cascade, used = svc.predict([code], preprocessed=True)
    for key, label, score, threshold in [
        ('textcnn_paper_adaptation', 'TextCNN (adapted baseline)', float(cnn[0]), thresholds['textcnn_paper_adaptation']['threshold']),
        ('selective', 'DT074-SelectiveCNN (proposed)', float(cascade[0]), svc.gates['ensemble']['threshold']),
    ]:
        rows.append(dict(model=label, key=key, score=score, threshold=threshold,
                         predicted_vulnerable=score >= threshold))
    return dict(file=filename, configuration='Frozen three-seed ensembles; same training split',
                selective_used_cnn=bool(used[0]), results=rows,
                note='Scores are uncalibrated and not comparable probabilities across models. No ground-truth label is assumed. No latency benchmark is performed.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('file', nargs='?', type=Path, default=HERE / 'results/demo_input.java')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()
    source = args.file.resolve()
    if not source.is_file():
        ap.error(f'File not found: {source}')
    torch.set_num_threads(1)
    result = compare(source)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print(f"File: {source}\nConfiguration: three-seed ensemble for every row\n")
    print(f"{'Model':<34} {'Score':>10} {'Threshold':>10}  Prediction")
    print('-' * 80)
    for row in result['results']:
        prediction = 'VULNERABLE' if row['predicted_vulnerable'] else 'NO VULNERABILITY PREDICTED'
        print(f"{row['model']:<34} {row['score']:>10.6f} {row['threshold']:>10.6f}  {prediction}")
    print(f"\nSelectiveCNN called CNN: {result['selective_used_cnn']}")
    print(result['note'])


if __name__ == '__main__':
    main()
