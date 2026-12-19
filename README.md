# Грейд ИТ-вакансии

Соискатель видит обязанности и требования к опыту, но работодатель пропустил грейд. Сервис оценивает уровень вакансии по заголовку, описанию, ИТ-специализации и границам стажа. Вариант В по заданию курса, локальная классификация на CPU.

На 75 вакансиях с замаскированным грейдом ансамбль верно восстановил 58 меток, логистическая регрессия - 54. [Паспорт проекта](project_passport.md) содержит версии, результаты и разбор ошибок.

## Запуск API

Нужны Docker с Linux-контейнерами, Docker Compose и архив `vacancy_grade.zip` (107 МиБ) из комплекта сдачи. В нём три модели MLflow в `models/` и контрольная выборка в `gold/`. Для первой сборки нужен доступ к реестрам пакетов. Модели работают без сети и GPU. Проверено на x86-64 с 16 ГиБ памяти, доступной Docker.

Команды ниже выполняются в PowerShell из корня репозитория. Задайте `GRADE_ZIP` как полный путь к доверенному архиву. Распакуйте его один раз. Если архив уже распакован, достаточно указать `GRADE_DIR` в переменных окружения. Для Docker Compose путь также можно записать в `.env` по [шаблону](.env.example).

```powershell
$env:GRADE_DIR = Join-Path (Split-Path -Parent $env:GRADE_ZIP) 'vacancy_grade'
Expand-Archive -LiteralPath $env:GRADE_ZIP -DestinationPath $env:GRADE_DIR
```

В новом реестре первая команда выпуска сравнивает v2 с v1. Если качество не снизилось, MLflow назначает v2 алиас `champion`. [Сервис](01_src/app.py) загружает выбранную версию при старте.

```powershell
docker compose build api
docker compose run --rm --no-deps api python /opt/grade/pipeline.py --register --data /opt/grade/data --version 2
docker compose up -d api
docker compose logs -f api
```

После `Application startup complete` нажмите Ctrl+C, чтобы выйти из просмотра логов. [Схема API](http://127.0.0.1:8008/docs) доступна на том же порту. Для проверки возьмём вакансию AQA Python из [набора запросов](eval/cases.jsonl).

```powershell
$url = 'http://127.0.0.1:8008'
Invoke-RestMethod "$url/health"
Invoke-RestMethod "$url/version"
$case = Get-Content -Encoding utf8 eval/cases.jsonl | ConvertFrom-Json | Where-Object id -eq '167605'
$body = $case.input | ConvertTo-Json -Compress
Invoke-RestMethod "$url/predict" -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
```

У v2 ответ содержит `grade=middle`, `model_version=2` и уникальный `request_id`. Модель принимает текст без прямых указаний на грейд. Стаж задаётся в целых годах. Пропущенная верхняя граница означает отсутствие ограничения. Нулевой стаж передаётся числом 0.

## Выпуск и откат

[Пайплайн](01_src/pipeline.py) сравнивает кандидата с текущей версией по Macro-F1 на одних и тех же 75 вакансиях. До первого выпуска порог задаёт v1. Сравнение идёт без округления. При результате ниже порога команда возвращает код 1, алиас не меняется.

Чтобы посмотреть результаты последнего сравнения и журналы запросов, выполните

```powershell
docker compose exec -T api python -c "import mlflow; print(mlflow.search_runs(experiment_names=['vacancy_grade'], max_results=1)[['run_id', 'status', 'metrics.macro_f1']])"
docker compose logs --tail 10 api
```

Для отката переключите алиас, перезапустите API и повторите три запроса выше. У v1 тот же пример получает `grade=senior`.

```powershell
docker compose exec -T api python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('vacancy_grade', 'champion', '1')"
docker compose restart api
```

Чтобы вернуть v2, повторите команду выпуска с `--version 2` или запустите DAG. После публикации нужен `docker compose restart api`. API загружает модель один раз при старте.

## Airflow

API и [DAG vacancy_grade](dags/vacancy_grade.py) используют один реестр MLflow в томе `registry`. История заданий хранится в `airflow_home`. Каталог `GRADE_DIR` смонтирован только для чтения. Локальный MLflow на порту 5000 работает отдельно.

```powershell
docker compose up -d --build airflow
docker compose logs -f airflow
```

После `Airflow is ready` нажмите Ctrl+C. Откройте [Airflow](http://127.0.0.1:8086) под именем `admin`. Пароль можно посмотреть командой `docker compose exec airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated`.

Задача `prepare` проверяет ID и поля и передаёт хеш выборки. Задача `evaluate` сверяет хеш, получает прогнозы и возвращает ID запуска MLflow. После проверки порога в `validate` задача `publish` меняет алиас. Тексты вакансий в XCom не передаются.

Для повторения [трёх запусков](artifacts/airflow.json) начните с v1. Через Trigger по очереди передайте `version` 2, 3 и снова 2. На втором запуске ожидается ошибка валидации LightGBM. Дождитесь завершения каждого запуска. Команда `docker compose down` остановит оба сервиса с сохранением томов.

## Тесты и CI

В [GitHub Actions](.github/workflows/ci.yml) при push и pull request выполняются две проверки. Для них достаточно Python 3.12 и uv.

```powershell
uv sync --locked --no-dev --group test
uv run --no-sync pytest -q -k "not quality_gate"
uv run --no-sync pytest -q -k quality_gate
```

[Тесты](tests/test_grade.py) подменяют модель и проверяют контракт API и обработку ошибок. Проверка качества пересчитывает Macro-F1 по [сохранённым ответам](artifacts/quality.csv) и вызывает то же правило допуска, что и DAG. При смене модели ответы нужно обновить полным прогоном. CI не загружает веса или PyTorch.

## Диагностика

- Если Compose не видит данные, проверьте, что внутри `GRADE_DIR` есть папки `gold` и `models`. Не перемещайте архивные модели после регистрации.
- Если при старте не найден `champion`, выполните команду выпуска в Docker. Регистрация в локальном реестре Windows не меняет реестр контейнера.
- При 422 проверьте обязательные поля и границы стажа. При 503 найдите запрос по `X-Request-ID` в `docker compose logs api`. Проверьте версию и повторите запрос на известной вакансии. Если сбой повторяется после выпуска, верните v1.
- Если занят порт 8008, задайте `API_PORT` в `.env`, пересоздайте контейнер API и замените порт в командах проверки.

## Проверка без Docker

В PowerShell с установленным uv и заданным `GRADE_DIR` можно создать отдельный реестр рядом с распакованными моделями. При первом запуске команда с v3 должна завершиться с кодом 1. Следующая команда выпустит v2.

```powershell
uv sync --locked --no-dev --extra bert --extra lgbm
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:MLFLOW_TRACKING_URI = 'sqlite:///' + $env:GRADE_DIR.Replace('\', '/') + '/mlflow.db'
$env:MLFLOW_REGISTRY_URI = $env:MLFLOW_TRACKING_URI
& $py 01_src/pipeline.py --data $env:GRADE_DIR --register --version 3
& $py 01_src/pipeline.py --data $env:GRADE_DIR --version 2
& $py -m uvicorn app:app --app-dir 01_src --host 127.0.0.1 --port 8009 --no-access-log
```

В командах проверки замените порт на 8009. Без `--data` пайплайн читает `data/gold`. По умолчанию он подключается к `http://127.0.0.1:5000` и при успехе меняет алиас в этом реестре.

## Обучение

Для обучения нужен доступ к хранилищу DVC с исходными вакансиями CrossJob, обработанной выборкой и контрольными примерами. В новом терминале укажите путь к нему в `DVC_STORAGE`.

```powershell
uv sync --locked --extra bert
uv run --locked --extra bert nbstripout --install
uv run --locked --extra bert dvc remote add --local -f -d local "$env:DVC_STORAGE"
uv run --locked --extra bert dvc pull
uv run --locked --extra bert dvc status
```

Если [MLflow](http://127.0.0.1:5000) ещё не запущен, в отдельном терминале задайте `MLFLOW_HOME` вне репозитория и выполните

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

В первом терминале запустите блокноты по порядку. В Jupyter выберите ядро из `.venv`. Для первой загрузки RuBERT нужен доступ к Hugging Face. Промежуточные веса сохраняются в `rubert_tiny2/` внутри `DATA_DIR` или по умолчанию в `data/rubert_tiny2/`.

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
uv run --locked --extra bert jupyter execute 02_notebooks/baseline.ipynb --inplace --timeout=180
uv run --locked --extra bert jupyter execute 02_notebooks/rubert_tiny2.ipynb --inplace --timeout=86400
uv run --locked --extra bert jupyter execute 02_notebooks/ensemble.ipynb --inplace --timeout=900
```

- [Логистическая регрессия](02_notebooks/baseline.ipynb) обучается на 2 155 вакансиях до балансировки. Блокнот сверяет прогнозы после загрузки из MLflow и сохраняет пайплайн в `data/baseline.joblib`.
- [RuBERT](02_notebooks/rubert_tiny2.ipynb) и [ансамбль](02_notebooks/ensemble.ipynb) используют 1 814 вакансий для обучения и 341 для выбора эпохи и веса. Ансамблю нужны `baseline.joblib` и завершённый запуск `rubert-tiny2-50`. Регрессия заново обучается на разбиении RuBERT.
- [Общий модуль](01_src/vacancy_grade.py) читает выборки, балансирует классы и объединяет прогнозы. Ансамбль принимает `title`, `description_text`, `it_area`, `experience_min` и `experience_max`. Грейд должен быть скрыт заранее. Отсутствие верхней границы стажа обозначается пропуском, нулевой стаж - нулём.

Блокноты записывают параметры, версии кода и данных, метрики и модели в эксперимент `vacancy_grade`. Повторное обучение не меняет `champion`.

### Как получены исходные результаты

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

RuBERT обучали на Tesla T4 в Kaggle с PyTorch 2.11 и Transformers 5.20.2. В облако передавали токены и метки. Локально с PyTorch 2.10 и Transformers 4.57.6 проверили токенизацию, загрузку весов и прогнозы. Повторное обучение на CPU может дать другие веса.

Для LightGBM взяли ту же матрицу, что и для v1, с 4 000 строками после балансировки и 20 788 признаками. Обучали на CPU в Kaggle. Использовали 100 итераций, скорость обучения 0,1 и до 15 листьев на дерево. В архиве модель сохранена вместе с обработкой текста.
