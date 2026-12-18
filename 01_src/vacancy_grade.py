"""Подготовка вакансий, оценка моделей и прогноз ансамбля."""

import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from subprocess import check_output

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit

MODEL = 'vacancy_grade'
CLASSES = ['intern', 'junior', 'middle', 'senior', 'lead']
COLUMNS = ['title', 'description_text', 'it_area', 'experience_min', 'experience_max']


def check_data(data: Path) -> None:
    status = check_output([sys.executable, '-m', 'dvc', 'status', '--json'], cwd=data.parent)
    if json.loads(status):
        raise ValueError('Данные отличаются от снимка DVC. Проверьте dvc status.')


def load_gold(data: Path) -> pd.DataFrame:
    inputs = pd.read_json(data / 'gold/inputs.json')
    labels = pd.read_json(data / 'gold/labels.json')[['id', 'grade']]
    for name, frame in [('inputs', inputs), ('labels', labels)]:
        if frame['id'].isna().any() or not frame['id'].is_unique:
            raise ValueError(f'{name}.json содержит пустые или повторяющиеся ID')
    gold = inputs.merge(labels, on='id', validate='one_to_one')
    if len(inputs) != len(gold) or len(labels) != len(gold):
        raise ValueError('ID контрольных вакансий не совпадают')
    if set(gold['grade']) != set(CLASSES):
        raise ValueError('Контрольный набор должен содержать все пять грейдов без посторонних меток')
    return gold


def split_data(data: Path, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    check_data(data)
    train = pd.read_json(data / 'processed/train.jsonl', lines=True)
    gold = load_gold(data)
    split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    fit, valid = next(split.split(train, groups=train['company']))
    return train.iloc[fit], train.iloc[valid], gold


def balance_classes(fit: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    parts = []
    for _, group in fit.groupby('grade'):
        if len(group) >= per_class:
            parts.append(group.sample(per_class, random_state=seed))
        else:
            parts.append(group)
            parts.append(group.sample(per_class - len(group), replace=True, random_state=seed))
    return pd.concat(parts, ignore_index=True)


def text_pairs(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    area = frame['it_area'].fillna('не указано')
    years = frame[['experience_min', 'experience_max']].astype('Int64').astype('string').fillna('?')
    context = frame['title'] + '. Направление: ' + area
    context += '. Опыт в годах: ' + years['experience_min'] + '-' + years['experience_max']
    return context.tolist(), frame['description_text'].tolist()


def linear_proba(linear, frame: pd.DataFrame) -> np.ndarray:
    # У sklearn классы упорядочены по алфавиту.
    order = pd.Index(linear.classes_).get_indexer(CLASSES)
    if (order < 0).any():
        raise ValueError('У линейной модели нет всех пяти классов')
    return linear.predict_proba(frame[COLUMNS])[:, order]


def bert_proba(bert, frame: pd.DataFrame, max_length: int = 768) -> np.ndarray:
    import torch

    model, tokenizer = bert['model'], bert['tokenizer']
    model.eval()
    order = [model.config.label2id[name] for name in CLASSES]
    output = []
    for start in range(0, len(frame), 8):
        texts = text_pairs(frame.iloc[start:start + 8])
        tokens = tokenizer(
            *texts, padding=True, truncation='only_second', max_length=max_length, return_tensors='pt'
        )
        with torch.no_grad():
            logits = model(**tokens.to(model.device)).logits
        output.append(logits.softmax(-1).cpu().numpy()[:, order])
    return np.vstack(output)


def vote(linear: np.ndarray, bert: np.ndarray, weight: float) -> np.ndarray:
    scores = (1 - weight) * linear + weight * bert
    return np.asarray(CLASSES)[scores.argmax(axis=1)]


def data_version(data: Path, name: str) -> str:
    pointer = (data / f'{name}.dvc').read_text(encoding='utf-8')
    return yaml.safe_load(pointer)['outs'][0]['md5']


def set_experiment():
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
    return mlflow.set_experiment(MODEL)


def training_tags(data: Path, dataset: str) -> dict[str, str]:
    return {
        'mlflow.source.git.commit': check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'git_dirty': 'true' if check_output(['git', 'status', '--porcelain']) else 'false',
        'data_version': data_version(data, dataset),
        'eval_version': data_version(data, 'gold'),
    }


def requirements(packages: list[str]) -> list[str]:
    return [f'{name}=={version(name)}' for name in packages]


def evaluate_predictions(y, pred) -> tuple[dict[str, float], pd.DataFrame]:
    metrics = {
        'macro_f1': f1_score(y, pred, labels=CLASSES, average='macro'),
        'accuracy': accuracy_score(y, pred),
    }
    matrix = confusion_matrix(y, pred, labels=CLASSES)
    return metrics, pd.DataFrame(matrix, index=CLASSES, columns=CLASSES)


def log_results(metrics: dict, matrix: pd.DataFrame, results: pd.DataFrame) -> None:
    mlflow.log_metrics(metrics)
    mlflow.log_dict(matrix.to_dict(orient='split'), 'confusion_matrix.json')
    mlflow.log_text(json.dumps(results.to_dict(orient='records'), indent=2), 'predictions.json')


class GradeEnsemble(mlflow.pyfunc.PythonModel):
    def __init__(self, linear, weight: float):
        self.linear = linear
        self.weight = weight

    def load_context(self, context):
        self.bert = mlflow.transformers.load_model(context.artifacts['rubert'], return_type='components')

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        linear = linear_proba(self.linear, model_input)
        bert = bert_proba(self.bert, model_input)
        return vote(linear, bert, self.weight)
