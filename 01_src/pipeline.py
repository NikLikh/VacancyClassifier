"""Выпуск версии vacancy_grade, если её Macro-F1 не ниже текущего."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from vacancy_grade import CLASSES, COLUMNS, MODEL, load_gold


def register_models(data: Path) -> None:
    """Восстановить версии из распакованного архива в локальном реестре."""
    client = mlflow.MlflowClient()
    existing = client.search_model_versions(f"name='{MODEL}'")
    sources = {int(item.version): item.source for item in existing}
    if not existing and not client.search_registered_models(f"name='{MODEL}'"):
        client.create_registered_model(MODEL)
    for version in (1, 2, 3):
        path = (data / 'models' / str(version)).resolve()
        if not (path / 'MLmodel').is_file():
            raise FileNotFoundError(f'Нет модели MLflow в {path}')
        if version not in sources:
            item = client.create_model_version(MODEL, path.as_uri())
            sources[int(item.version)] = item.source
        if sources.get(version) != path.as_uri():
            raise ValueError(f'В реестре другой источник для v{version}. Проверьте путь к архиву.')


def prepare(data: Path) -> pd.DataFrame:
    gold = load_gold(data)
    missing = set(COLUMNS) - set(gold.columns)
    if missing:
        raise ValueError(f'В inputs.json нет полей {sorted(missing)}')
    return gold[['id', *COLUMNS, 'grade']].sort_values('id').reset_index(drop=True)


def fingerprint(gold: pd.DataFrame) -> str:
    return hashlib.sha256(json.dumps(gold.to_dict(orient='records')).encode()).hexdigest()


def predict(model, frame: pd.DataFrame) -> pd.Series:
    # У LightGBM нижняя граница стажа целая, у ансамбля вещественная.
    schema = model.metadata.get_input_schema()
    types = dict(zip(schema.input_names(), schema.pandas_types(), strict=True))
    pred = pd.Series(model.predict(frame[COLUMNS].astype(types)), index=frame.index)
    if not pred.isin(CLASSES).all():
        raise ValueError('Модель вернула неизвестный грейд')
    return pred


def evaluate(gold: pd.DataFrame, version: str) -> tuple[pd.Series, str]:
    model = mlflow.pyfunc.load_model(f'models:/{MODEL}/{version}')
    run_id = model.metadata.run_id
    if not run_id:
        raise ValueError(f'У версии {version} нет ссылки на запуск обучения в MLflow')
    return predict(model, gold), run_id


def validate(score: float, baseline: float) -> None:
    if not math.isfinite(score) or not math.isfinite(baseline):
        raise ValueError('Выпуск заблокирован. Не удалось вычислить Macro-F1')
    if score < baseline:
        raise ValueError(f'Выпуск заблокирован. Macro-F1 {score:.4f} ниже порога {baseline:.4f}')


def macro_f1(expected, predicted) -> float:
    return float(f1_score(expected, predicted, labels=CLASSES, average='macro'))


def current_version() -> str:
    aliases = mlflow.MlflowClient().get_registered_model(MODEL).aliases
    return str(aliases.get('champion', '1'))


def compare(gold: pd.DataFrame, version: str) -> str:
    baseline = current_version()
    mlflow.set_experiment(MODEL)
    with mlflow.start_run(run_name=f'evaluate-v{version}', tags={'eval_version': fingerprint(gold)}) as trial:
        mlflow.log_params({'baseline': baseline, 'candidate': version, 'eval_rows': len(gold)})
        base_pred, baseline_run = evaluate(gold, baseline)
        if baseline == version:
            pred, candidate_run = base_pred, baseline_run
        else:
            pred, candidate_run = evaluate(gold, version)
        results = gold[['id', 'grade']].assign(baseline=base_pred, prediction=pred)
        mlflow.set_tags({'baseline_run': baseline_run, 'candidate_run': candidate_run})
        y = gold['grade']
        threshold = macro_f1(y, base_pred)
        score = macro_f1(y, pred)
        matrix = confusion_matrix(y, pred, labels=CLASSES)
        mlflow.log_metrics({'baseline_macro_f1': threshold, 'macro_f1': score})
        mlflow.log_dict(results.to_dict(orient='records'), 'predictions.json')
        mlflow.log_dict({'classes': CLASSES, 'matrix': matrix.tolist()}, 'confusion_matrix.json')
        print(f'{len(gold)} вакансий, запуск {trial.info.run_id}')
        print(f'Macro-F1  v{baseline} {threshold:.4f}, v{version} {score:.4f}', flush=True)
        return trial.info.run_id


def check_run(run_id: str) -> None:
    metrics = mlflow.get_run(run_id).data.metrics
    with mlflow.start_run(run_id=run_id):
        validate(metrics['macro_f1'], metrics['baseline_macro_f1'])
        mlflow.set_tag('quality_gate', 'passed')


def publish(run_id: str) -> None:
    trial = mlflow.get_run(run_id)
    if trial.info.status != 'FINISHED' or trial.data.tags.get('quality_gate') != 'passed':
        raise ValueError('Версия не прошла проверку качества')
    version = trial.data.params['candidate']
    current = current_version()
    if current != version and current != trial.data.params['baseline']:
        raise RuntimeError('За время оценки изменилась рабочая версия. Повторите сравнение.')
    mlflow.MlflowClient().set_registered_model_alias(MODEL, 'champion', version)
    print(f'{MODEL}@champion = v{version}')


def run(data: Path, version: str, register: bool = False) -> None:
    gold = prepare(data)
    if register:
        register_models(data)
    run_id = compare(gold, version)
    check_run(run_id)
    publish(run_id)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True, type=int, help='Номер версии в MLflow Registry')
    parser.add_argument('--data', type=Path, default=Path('data'), help='Каталог с папкой gold')
    parser.add_argument('--register', action='store_true', help='Зарегистрировать модели из архива перед оценкой')
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
    try:
        run(args.data, str(args.version), args.register)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f'{error}\n')
