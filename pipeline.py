"""Сравнение двух версий vacancy_grade на одних и тех же вакансиях."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from vacancy_grade import CLASSES, COLUMNS, load_gold

MODEL = 'vacancy_grade'


def prepare(data: Path) -> pd.DataFrame:
    gold = load_gold(data)
    missing = set(COLUMNS) - set(gold.columns)
    if missing:
        raise ValueError(f'В inputs.json нет полей {sorted(missing)}')
    return gold[['id', *COLUMNS, 'grade']].sort_values('id').reset_index(drop=True)


def evaluate(gold: pd.DataFrame, version: str) -> tuple[pd.Series, str]:
    model = mlflow.pyfunc.load_model(f'models:/{MODEL}/{version}')
    run_id = model.metadata.run_id
    if not run_id:
        raise ValueError(f'У версии {version} нет ссылки на запуск обучения в MLflow')
    # У LightGBM нижняя граница стажа целая, у ансамбля вещественная.
    schema = model.metadata.get_input_schema()
    types = dict(zip(schema.input_names(), schema.pandas_types(), strict=True))
    pred = pd.Series(model.predict(gold[COLUMNS].astype(types)), index=gold.index)
    if not pred.isin(CLASSES).all():
        raise ValueError(f'Версия {version} вернула неизвестный грейд')
    return pred, run_id


def validate(score: float, baseline: float) -> None:
    if not math.isfinite(score) or not math.isfinite(baseline):
        raise ValueError('Выпуск заблокирован. Не удалось вычислить Macro-F1')
    if score < baseline:
        raise ValueError(f'Выпуск заблокирован. Macro-F1 {score:.4f} ниже порога {baseline:.4f}')


def current_version() -> str:
    aliases = mlflow.MlflowClient().get_registered_model(MODEL).aliases
    return str(aliases.get('champion', '1'))


def publish(version: str, baseline: str) -> None:
    if current_version() != baseline:
        raise RuntimeError('За время оценки изменилась рабочая версия. Повторите сравнение.')
    mlflow.MlflowClient().set_registered_model_alias(MODEL, 'champion', version)


def run(data: Path, version: str) -> None:
    gold = prepare(data)
    baseline = current_version()
    digest = hashlib.sha256(json.dumps(gold.to_dict(orient='records')).encode()).hexdigest()
    mlflow.set_experiment(MODEL)
    with mlflow.start_run(run_name=f'evaluate-v{version}', tags={'eval_version': digest}) as trial:
        mlflow.log_params({'baseline': baseline, 'candidate': version, 'eval_rows': len(gold)})
        results = gold[['id', 'grade']].copy()
        base_pred, baseline_run = evaluate(gold, baseline)
        pred, candidate_run = (base_pred, baseline_run) if baseline == version else evaluate(gold, version)
        results['baseline'] = base_pred
        results['prediction'] = pred
        mlflow.set_tags({'baseline_run': baseline_run, 'candidate_run': candidate_run})
        y = results['grade']
        threshold = f1_score(y, results['baseline'], labels=CLASSES, average='macro')
        score = f1_score(y, results['prediction'], labels=CLASSES, average='macro')
        matrix = confusion_matrix(y, results['prediction'], labels=CLASSES)
        mlflow.log_metrics({'baseline_macro_f1': threshold, 'macro_f1': score})
        mlflow.log_dict(results.to_dict(orient='records'), 'predictions.json')
        mlflow.log_dict({'classes': CLASSES, 'matrix': matrix.tolist()}, 'confusion_matrix.json')
        print(f'{len(gold)} вакансий, запуск {trial.info.run_id}')
        print(f'Macro-F1  v{baseline} {threshold:.4f}, v{version} {score:.4f}', flush=True)
        validate(score, threshold)
        publish(version, baseline)
        print(f'{MODEL}@champion = v{version}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True, type=int, help='Номер версии в MLflow Registry')
    parser.add_argument('--data', type=Path, default=Path('data'), help='Каталог с папкой gold')
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
    try:
        run(args.data, str(args.version))
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f'{error}\n')
