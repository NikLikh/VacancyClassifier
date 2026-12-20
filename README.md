# Грейд ИТ-вакансии

Если работодатель не указал грейд, сервис оценивает его по названию вакансии, описанию, специализации и стажу. Соискатель получает один из пяти уровней от Intern до Team Lead.

Для проверки скрыли грейд в 75 вакансиях. Ансамбль верно восстановил 58 меток, логистическая регрессия - 54. На объявлениях, где работодатель изначально пропустил грейд, качество пока не измеряли. [Результаты и разбор ошибок](project_passport.md).

Вариант В - локальная классификация на CPU. Блокноты сохраняют модели в MLflow, Airflow проверяет и выпускает версии, FastAPI загружает выбранную модель.

## Запуск API

Распакуйте `vacancy_grade.zip` в отдельную папку. В ней находятся репозиторий `01_vacancy_grade/`, контрольная выборка `gold/` и модели `models/`. Откройте PowerShell в `01_vacancy_grade/`.

Нужен Docker Compose с Linux-контейнерами. Первая сборка скачивает образ и зависимости. Проверено на x86-64 с 16 ГиБ памяти, доступной Docker. Для оценки и запуска API достаточно CPU.

В новом реестре команда выпуска сравнит v2 с v1 и назначит v2 алиас `champion`. Если код клонировали отдельно, замените `..` в первой строке на путь к папке с `gold/` и `models/`.

```powershell
$env:GRADE_DIR = (Resolve-Path ..).Path
docker compose build api
docker compose run --rm --no-deps api python /opt/grade/pipeline.py --register --data /opt/grade/data --version 2
docker compose up -d api
docker compose logs -f api
```

После `Application startup complete` выйдите из просмотра логов (Ctrl+C). Для проверки возьмите вакансию AQA Python из [eval/cases.jsonl](eval/cases.jsonl). Схема API доступна в [Swagger](http://127.0.0.1:8008/docs).

```powershell
$url = 'http://127.0.0.1:8008'
Invoke-RestMethod "$url/health"
Invoke-RestMethod "$url/version"
$case = Get-Content -Encoding utf8 eval/cases.jsonl | ConvertFrom-Json | Where-Object id -eq '167605'
$body = $case.input | ConvertTo-Json -Compress
Invoke-RestMethod "$url/predict" -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
```

Ожидаемый ответ v2 содержит `grade=middle`, `model_version=2` и уникальный `request_id`. Модель принимает `title`, `description_text`, `it_area`, `experience_min` и `experience_max`. Указания на грейд в тексте должны быть скрыты. Стаж задаётся в целых годах от 0 до 80, `null` в верхней границе означает отсутствие ограничения.

## Выпуск и откат

[Пайплайн](01_src/pipeline.py) сравнивает Macro-F1 кандидата и `champion` на одних и тех же 75 вакансиях. До первого выпуска порог задаёт v1. При результате ниже порога команда возвращает код 1, алиас не меняется.

В [выгрузке MLflow](artifacts/mlflow.json) сохранены параметры обучения, метрики, версии Git и DVC, записи Registry и результат выпуска. В файле `models/2/MLmodel` поле `run_id` указывает на обучение ансамбля. В запуске оценки этот же ID записан в `candidate_run`. Каждая новая оценка получает собственный ID.

Последнюю оценку и логи API можно посмотреть в контейнере.

```powershell
docker compose exec -T api python -c "import mlflow; print(mlflow.search_runs(experiment_names=['vacancy_grade'], max_results=1)[['run_id', 'status', 'metrics.macro_f1']])"
docker compose logs --tail 10 api
```

Для отката переключите алиас на v1, перезапустите API и повторите три запроса выше. У v1 тот же пример получает `grade=senior`.

```powershell
docker compose exec -T api python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('vacancy_grade', 'champion', '1')"
docker compose restart api
```

Чтобы вернуть v2, повторите команду выпуска с `--version 2` или запустите DAG. После смены алиаса выполните `docker compose restart api` для загрузки новых весов.

## Airflow

API и [DAG vacancy_grade](dags/vacancy_grade.py) используют реестр MLflow в томе `registry`. История запусков хранится в `airflow_home`. Каталог `GRADE_DIR` смонтирован только для чтения. Локальный MLflow на порту 5000 работает с отдельным реестром.

```powershell
docker compose up -d --build airflow
docker compose logs -f airflow
```

После `Airflow is ready` нажмите Ctrl+C. Для входа в [Airflow](http://127.0.0.1:8086) используйте `admin`. Пароль доступен через `docker compose exec airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated`.

`prepare` проверяет данные и возвращает хеш выборки. `evaluate` сверяет хеш, оценивает модели и возвращает ID запуска MLflow. После успешной проверки порога в `validate` задача `publish` меняет алиас.

Для повторения [трёх запусков](artifacts/airflow.json) начните с алиаса на v1. Через Trigger по очереди передайте `version` 2, 3 и снова 2. Дождитесь завершения каждого запуска. Во втором запуске `validate` должна заблокировать LightGBM. Команда `docker compose down` остановит оба сервиса с сохранением томов.

## Тесты и CI

[GitHub Actions](.github/workflows/ci.yml) настроен на push и pull request. Для локального запуска тех же [тестов](tests/test_grade.py) на Python 3.12 нужен uv.

```powershell
uv sync --locked --no-dev --group test
uv run --no-sync pytest -q -k "not quality_gate"
uv run --no-sync pytest -q -k quality_gate
```

Тесты API используют подменную модель. Quality gate пересчитывает Macro-F1 по [сохранённым прогнозам](artifacts/quality.csv) и применяет то же правило, что и DAG. При смене модели нужен полный прогон для обновления прогнозов. CI работает без весов и PyTorch.

## Диагностика

- Compose не видит данные - проверьте наличие `gold/` и `models/` в `GRADE_DIR` и путь к архивным моделям, указанный при регистрации.
- `champion` отсутствует - выполните команду выпуска в Docker.
- HTTP 422 - проверьте обязательные поля и границы стажа.
- HTTP 503 - найдите запрос по `X-Request-ID` в `docker compose logs api`, проверьте версию и повторите запрос на известной вакансии. Если сбой повторяется после выпуска, верните v1.
- Порт 8008 занят - задайте `API_PORT` в [файле .env](.env.example), пересоздайте контейнер и замените порт в командах проверки.

## Проверка без Docker

В PowerShell с uv и заданным `GRADE_DIR` можно создать реестр рядом с распакованными моделями. В новом реестре команда с v3 завершится с кодом 1, следующая выпустит v2.

```powershell
uv sync --locked --no-dev --extra bert --extra lgbm
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:MLFLOW_TRACKING_URI = 'sqlite:///' + $env:GRADE_DIR.Replace('\', '/') + '/mlflow.db'
$env:MLFLOW_REGISTRY_URI = $env:MLFLOW_TRACKING_URI
& $py 01_src/pipeline.py --data $env:GRADE_DIR --register --version 3
& $py 01_src/pipeline.py --data $env:GRADE_DIR --version 2
& $py -m uvicorn app:app --app-dir 01_src --host 127.0.0.1 --port 8009 --no-access-log
```

В командах проверки замените порт на 8009. Без `--data` пайплайн читает `data/gold`. Если `MLFLOW_TRACKING_URI` не задан, используется `http://127.0.0.1:5000`.

## Обучение

Исходные вакансии CrossJob и обучающая выборка хранятся отдельно в DVC. В архив входит только контрольная выборка с полями для прогноза, ID и метками. Для повторного обучения задайте путь к хранилищу в `DVC_STORAGE` в новом терминале.

```powershell
uv sync --locked --extra bert
uv run --locked --extra bert nbstripout --install
uv run --locked --extra bert dvc remote add --local -f -d local "$env:DVC_STORAGE"
uv run --locked --extra bert dvc pull
uv run --locked --extra bert dvc status
```

Запустите [MLflow](http://127.0.0.1:5000) в отдельном терминале с `MLFLOW_HOME` вне репозитория.

```powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
New-Item -ItemType Directory -Force -Path $env:MLFLOW_HOME | Out-Null
Push-Location $env:MLFLOW_HOME
try {
    & $py -m mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./artifacts
} finally {
    Pop-Location
}
```

Запустите блокноты по порядку. Для первой загрузки RuBERT нужен доступ к Hugging Face. Веса сохраняются в `rubert_tiny2/` внутри `DATA_DIR` (по умолчанию `data/`).

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
uv run --locked --extra bert jupyter execute 02_notebooks/baseline.ipynb --inplace --timeout=180
uv run --locked --extra bert jupyter execute 02_notebooks/rubert_tiny2.ipynb --inplace --timeout=86400
uv run --locked --extra bert jupyter execute 02_notebooks/ensemble.ipynb --inplace --timeout=900
```

Блокноты записывают параметры, версии данных и кода, метрики и модели в эксперимент `vacancy_grade`. Ансамблю нужны `data/baseline.joblib` из первого блокнота и завершённый запуск `rubert-tiny2-50` в том же эксперименте. Повторное обучение не меняет `champion`.

### Подготовка обучающей выборки

Снимок `data/processed/train.jsonl` собран после фильтрации в первом блокноте. Перед перезаписью файла из кэша выполните `uv run --locked --extra bert dvc unprotect data/processed/train.jsonl`.

```python
frame = mask.transform(train[vg.COLUMNS]).copy()
frame['grade'] = train['grade']
firm = raw.loc[train.index, 'employer'].str.casefold().str.replace(r'\W', '', regex=True)
frame['company'] = pd.factorize(firm)[0]
frame.reset_index(drop=True).to_json(
    data / 'processed/train.jsonl', orient='records', lines=True, force_ascii=False
)
```

RuBERT обучали на Tesla T4 в Kaggle с PyTorch 2.11 и Transformers 5.20.2. В облако передавали токены и метки. Локально с PyTorch 2.10 и Transformers 4.57.6 проверили токенизацию, загрузку весов и прогнозы. При повторном обучении на CPU результаты могут отличаться.

LightGBM обучали на CPU в Kaggle на той же матрице из 4 000 строк и 20 788 признаков, что и v1. Параметры - 100 итераций, скорость обучения 0,1, до 15 листьев на дерево. В архиве модель сохранена вместе с обработкой признаков.
