# Грейд ИТ-вакансии

Если работодатель не указал грейд, сервис оценивает его по названию вакансии, описанию, специализации и стажу. Соискатель получает один из пяти уровней от Intern до Team Lead.

На 75 вакансиях со скрытым грейдом ансамбль угадал 58 меток, регрессия - 54. В дополнительной выборке ансамбль отнёс 32 из 46 вакансий Middle к Senior. [Результаты и разбор ошибок](project_passport.md).

Вариант В - локальная классификация на CPU. Блокноты сохраняют модели в MLflow, Airflow проверяет и выпускает версии, FastAPI загружает модель при старте.

## Запуск API

Скачайте файл `vacancy_grade.zip` из [папки на Яндекс Диске](https://disk.360.yandex.ru/d/17-1svQSdwGWHw). В архиве три модели MLflow в `models/` и 75 контрольных вакансий с метками в `gold/`. [Тесты и проверка порога](#тесты-и-ci) работают без архива.

Нужен Docker Compose с Linux-контейнерами. При первой сборке Docker скачает образ и зависимости. Проверено на x86-64 с 16 ГиБ памяти для Docker. GPU не нужен.

Откройте PowerShell в папке со скачанным архивом. Если репозиторий уже клонирован, задайте `GRADE_DIR` из его корня, указав путь к распакованным данным.

```powershell
git clone https://github.com/NikLikh/VacancyClassifier.git
Expand-Archive -LiteralPath ./vacancy_grade.zip -DestinationPath ./vacancy_grade
Set-Location ./VacancyClassifier
$env:GRADE_DIR = (Resolve-Path ../vacancy_grade).Path
docker compose build api
docker compose run --rm --no-deps api python /opt/grade/pipeline.py --register --data /opt/grade/data --version 2
docker compose up -d api
docker compose logs -f api
```

После `Application startup complete` нажмите Ctrl+C. Пример запроса для вакансии AQA Python взят из [eval/cases.jsonl](eval/cases.jsonl). [Схема API в Swagger](http://127.0.0.1:8008/docs).

```powershell
$url = 'http://127.0.0.1:8008'
Invoke-RestMethod "$url/health"
Invoke-RestMethod "$url/version"
$case = Get-Content -Encoding utf8 eval/cases.jsonl | ConvertFrom-Json | Where-Object id -eq '167605'
$body = $case.input | ConvertTo-Json -Compress
Invoke-RestMethod "$url/predict" -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
```

Ожидаемый ответ v2 содержит `grade=middle`, `model_version=2` и уникальный `request_id`. В `title` и `description_text` скройте грейд. В `it_area` укажите специализацию, в `experience_min` и `experience_max` - стаж в целых годах от 0 до 80. Верхнюю границу можно пропустить или передать `null`.

## Выпуск и откат

В новом реестре [пайплайн](01_src/pipeline.py) сравнит v2 с v1 и назначит v2 алиас `champion`. Если кандидат не проходит [порог выпуска](project_passport.md#данные-и-качество), команда вернёт код 1 и оставит алиас без изменений.

Для сверки с [выгрузкой MLflow](artifacts/mlflow.json) найдите `run_id` в `models/2/MLmodel`. Это ID обучения ансамбля. У каждой оценки свой ID и ссылка на обучение в `candidate_run`.

Проверить последнюю оценку и логи API можно в контейнере.

```powershell
docker compose exec -T api python -c "import mlflow; print(mlflow.search_runs(experiment_names=['vacancy_grade'], max_results=1)[['run_id', 'status', 'metrics.macro_f1']])"
docker compose logs --tail 10 api
```

Для отката переключите алиас на v1, перезапустите API и повторите три запроса. Для той же вакансии v1 вернёт `grade=senior`.

```powershell
docker compose exec -T api python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('vacancy_grade', 'champion', '1')"
docker compose restart api
```

Чтобы вернуть v2, повторите выпуск с `--version 2` или запустите DAG, затем выполните `docker compose restart api`.

## Airflow

API и [DAG vacancy_grade](dags/vacancy_grade.py) используют реестр MLflow в томе `registry`. История запусков хранится в `airflow_home`. Каталог `GRADE_DIR` смонтирован только для чтения. Локальный MLflow на порту 5000 работает с отдельным реестром.

```powershell
docker compose up -d --build airflow
docker compose logs -f airflow
```

После `Airflow is ready` нажмите Ctrl+C. Логин в [Airflow](http://127.0.0.1:8086) - `admin`. Пароль покажет команда `docker compose exec airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated`.

`prepare` проверяет данные, регистрирует модели и возвращает хеш выборки. `evaluate` сверяет хеш, оценивает модели и возвращает ID запуска MLflow. Если кандидат проходит порог в `validate`, задача `publish` меняет алиас.

Чтобы повторить [три запуска](artifacts/airflow.json), верните алиас на v1. В Trigger задайте `version` 2, затем 3 и снова 2. Дождитесь завершения каждого запуска. На втором запуске `validate` заблокирует LightGBM. Команда `docker compose down` остановит оба сервиса и сохранит тома.

## Тесты и CI

[GitHub Actions](.github/workflows/ci.yml) запускает [тесты](tests/test_grade.py) при push и pull request. Для локального запуска нужны Python 3.12 и uv.

```powershell
uv sync --locked --no-dev --group test
uv run --no-sync pytest -q -k "not quality_gate"
uv run --no-sync pytest -q -k quality_gate
```

В тестах API используется заглушка. Quality gate применяет правило DAG к Macro-F1 по [сохранённым прогнозам](artifacts/quality.csv). CI работает без весов и PyTorch. При смене модели обновите прогнозы полным прогоном.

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

В `gold/` лежат примеры для оценки готовых моделей. Для обучения нужны исходные вакансии CrossJob и обучающая выборка из DVC. В новом терминале задайте путь к хранилищу в `DVC_STORAGE`.

```powershell
uv sync --locked --extra bert
uv run --locked --extra bert nbstripout --install
uv run --locked --extra bert dvc remote add --local -f -d local "$env:DVC_STORAGE"
uv run --locked --extra bert dvc pull
uv run --locked --extra bert dvc status
```

В отдельном терминале задайте `MLFLOW_HOME` вне репозитория и запустите [MLflow](http://127.0.0.1:5000).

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

Для ансамбля нужны `data/baseline.joblib` из первого блокнота и завершённый запуск `rubert-tiny2-50` в эксперименте `vacancy_grade`. Повторное обучение не меняет `champion`.

### Подготовка обучающей выборки

Код ниже собирает `data/processed/train.jsonl` после фильтрации в первом блокноте. Перед перезаписью файла из кэша выполните `uv run --locked --extra bert dvc unprotect data/processed/train.jsonl`.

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

LightGBM v3 обучали на CPU в Kaggle на той же матрице из 4 000 строк и 20 788 признаков, что и v1. Параметры - 100 итераций, скорость обучения 0,1, до 15 листьев на дерево. В архиве модель сохранена вместе с обработкой признаков.

## Подбор параметров

В [tune.ipynb](02_notebooks/tune.ipynb) сравниваем пять моделей на 2 155 вакансиях до балансировки. StratifiedGroupKFold делит их по работодателям. На обучающей части каждого фолда строим словари TF-IDF, кодируем категории, считаем веса классов и отбираем 600 признаков для бустингов. В заголовке используем слова и символьные n-граммы длиной 3-5.

Optuna проверила по 12 наборов параметров на модель (5 случайных и 7 по TPE). Критерий выбора - средний Macro-F1 по пяти фолдам. [Результаты исходного запуска](artifacts/search.json) в MLflow - `optuna`, ID `aa500bf789b64dd88f219849121a6741`.

В [выгрузке MLflow](artifacts/mlflow.json) у Optuna и RuBERT с весами классов указан коммит `f9a44d9` из локального архива. При повторном запуске поиска в `tune.ipynb` совпали все 60 оценок и прогнозы пяти моделей на 767 вакансиях.

| Модель | Macro-F1 по фолдам | Macro-F1 на 598 | Macro-F1 на 94 |
|---|---:|---:|---:|
| LightGBM | 0,688 | 0,605 | 0,592 |
| Логистическая регрессия | 0,683 | 0,603 | 0,605 |
| XGBoost | 0,680 | 0,577 | 0,566 |
| LinearSVC | 0,674 | 0,567 | 0,584 |
| ComplementNB | 0,571 | 0,473 | 0,543 |

На обоих срезах LightGBM и регрессия уступили [рабочему ансамблю](project_passport.md#проверка-на-других-вакансиях). LightGBM для сравнения обучали отдельно от v3.

Для повторения нужны снимки DVC, запущенный MLflow и `data/baseline.joblib` из [первого блокнота](02_notebooks/baseline.ipynb). В MLflow сохраняются таблицы попыток, лучшие параметры и прогнозы.

```powershell
uv run --locked --extra search jupyter execute 02_notebooks/tune.ipynb --inplace --timeout=1800
```

В [holdout.csv](artifacts/holdout.csv) `extra` и `reserve` обозначают [два дополнительных среза](project_passport.md#проверка-на-других-вакансиях). Оставили объявления с явным грейдом в заголовке и заполненными полями API. Убрали повторы и близкие описания с коэффициентом Жаккара от 0,8 по последовательностям из пяти слов. У всех вакансий одинаковый вес.

### RuBERT с весами классов

В столбце `weighted` сохранены прогнозы RuBERT-tiny2 после обучения на 1 814 вакансиях без повторов. Вес класса в CrossEntropyLoss равен `1814 / (5 * число вакансий класса)`. Разбиение по компаниям, токенизация и размер батча совпадают с [основным запуском](02_notebooks/rubert_tiny2.ipynb). AdamW работал 16 эпох без перезапуска, с линейным прогревом на 10% шагов и снижением скорости от 0,00002 до нуля. На 341 валидационной вакансии лучшей оказалась 11-я эпоха с Macro-F1 0,675.

В `blend` записаны прогнозы той же регрессии в ансамбле с новым RuBERT (вес 0,2). Из 15 Middle в резерве ансамбль отнёс 14 к Senior и одну к Team Lead.
