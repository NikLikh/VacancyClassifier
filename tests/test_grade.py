import json
import logging
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from app import app
from fastapi.testclient import TestClient
from pipeline import macro_f1, publish, validate
from vacancy_grade import CLASSES

ROOT = Path(__file__).resolve().parents[1]
CASES = [json.loads(line) for line in (ROOT / 'eval/cases.jsonl').read_text(encoding='utf-8').splitlines()]
SAMPLE = CASES[2]['input']


@pytest.fixture
def api(monkeypatch):
    registry = Mock()
    registry.get_model_version_by_alias.return_value.version = '2'
    monkeypatch.setattr('app.mlflow.MlflowClient', lambda: registry)
    model = Mock()
    schema = model.metadata.get_input_schema.return_value
    schema.input_names.return_value = ['experience_min', 'experience_max']
    schema.pandas_types.return_value = [float, float]
    model.predict.return_value = ['middle']
    load = Mock(return_value=model)
    monkeypatch.setattr('app.mlflow.pyfunc.load_model', load)
    with TestClient(app) as client:
        yield client, model
    load.assert_called_once_with('models:/vacancy_grade/2')


def test_health_and_version(api):
    client, _ = api
    assert client.get('/health').json() == {'status': 'ok'}
    assert client.get('/version').json() == {'model': 'vacancy_grade', 'model_version': '2'}


def test_prediction_log(api, caplog):
    client, model = api
    caplog.set_level(logging.INFO, logger='vacancy_grade')
    response = client.post('/predict', json=SAMPLE)
    request_id = response.headers['X-Request-ID']
    assert response.status_code == 200
    assert response.json() == {'grade': 'middle', 'model_version': '2', 'request_id': request_id}
    model.predict.assert_called_once()
    record, = [json.loads(r.message) for r in caplog.records if r.name == 'vacancy_grade']
    assert record['request_id'] == request_id and record['prediction'] == 'middle'
    assert record['latency_ms'] >= 0 and record['status'] == 200
    assert SAMPLE['description_text'] not in caplog.text


@pytest.mark.parametrize('case', CASES, ids=lambda row: row['id'])
def test_input_contract(api, case):
    client, model = api
    response = client.post('/predict', json=case['input'])
    assert response.status_code == case['status']
    if case['status'] == 200:
        model.predict.assert_called_once()
    else:
        model.predict.assert_not_called()


@pytest.mark.parametrize('changes', [
    {'title': '   '}, {'description_text': 'a' * 12001}, {'experience_min': -1},
    {'experience_min': True}, {'experience_max': 3.5}, {'grade': 'senior'},
])
def test_invalid_input(api, changes):
    client, model = api
    response = client.post('/predict', json=SAMPLE | changes)
    assert response.status_code == 422
    assert 'input' not in response.json()
    model.predict.assert_not_called()


def test_empty_request(api):
    client, model = api
    assert client.post('/predict').status_code == 422
    model.predict.assert_not_called()


def test_inference_error(api, caplog):
    client, model = api
    model.predict.side_effect = RuntimeError(SAMPLE['description_text'])
    response = client.post('/predict', json=SAMPLE)
    assert response.status_code == 503
    assert SAMPLE['description_text'] not in response.text + caplog.text


def test_blocked_release(monkeypatch):
    trial = Mock()
    trial.info.status = 'FAILED'
    monkeypatch.setattr('pipeline.mlflow.get_run', lambda run_id: trial)
    registry = Mock()
    monkeypatch.setattr('pipeline.mlflow.MlflowClient', lambda: registry)
    with pytest.raises(ValueError, match='не прошла проверку'):
        publish('blocked')
    registry.set_registered_model_alias.assert_not_called()


def test_quality_gate():
    results = pd.read_csv(ROOT / 'artifacts/quality.csv')
    assert results.id.is_unique and len(results) == 75
    assert results[['grade', 'v1', 'v2', 'v3']].isin(CLASSES).all().all()
    assert results.grade.value_counts().eq(15).all()
    baseline = macro_f1(results.grade, results.v1)
    validate(macro_f1(results.grade, results.v2), baseline)
    with pytest.raises(ValueError, match='Выпуск заблокирован'):
        validate(macro_f1(results.grade, results.v3), baseline)


def test_holdout():
    holdout = pd.read_csv(ROOT / 'artifacts/holdout.csv')
    gold = pd.read_csv(ROOT / 'artifacts/quality.csv')
    assert holdout.id.is_unique and holdout.id.notna().all()
    assert set(holdout.id).isdisjoint(gold.id), 'Контрольная вакансия попала в дополнительный срез'
    assert holdout.groupby('sample').size().to_dict() == {'extra': 598, 'reserve': 94}
    assert holdout.drop(columns=['id', 'sample']).isin(CLASSES).all().all()
    for _, sample in holdout.groupby('sample'):
        assert set(sample.grade) == set(CLASSES)
