"""Ручной выпуск модели грейдов после проверки Macro-F1."""

from airflow.sdk import DAG, Param, task

python = '/opt/grade/.venv/bin/python'


@task.external_python(python=python, expect_airflow=False)
def prepare():
    from pathlib import Path

    import pipeline

    data = Path('/opt/grade/data')
    gold = pipeline.prepare(data)
    pipeline.register_models(data)
    return pipeline.fingerprint(gold)


@task.external_python(python=python, expect_airflow=False)
def evaluate(digest, version):
    from pathlib import Path

    import pipeline

    gold = pipeline.prepare(Path('/opt/grade/data'))
    if pipeline.fingerprint(gold) != digest:
        raise ValueError('После подготовки изменился контрольный набор')
    return pipeline.compare(gold, str(version))


@task.external_python(python=python, expect_airflow=False)
def validate(mlflow_id):
    import pipeline

    pipeline.check_run(mlflow_id)
    return mlflow_id


@task.external_python(python=python, expect_airflow=False)
def publish(mlflow_id):
    import pipeline

    pipeline.publish(mlflow_id)


with DAG(
    'vacancy_grade',
    schedule=None,
    max_active_runs=1,
    params={'version': Param(2, type='integer', minimum=1)},
) as dag:
    evaluation = evaluate(prepare(), '{{ params.version }}')
    publish(validate(evaluation))
