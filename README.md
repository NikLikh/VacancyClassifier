# Грейд ИТ-вакансии

Когда работодатель не указывает грейд, соискатель может оценить уровень позиции по заголовку, описанию, направлению и требуемому стажу. Модель выбирает один из пяти классов от Intern до Team Lead. Для проверки мы скрыли прямые упоминания грейда.

На 75 контрольных вакансиях ансамбль дал на четыре верных ответа больше, чем логистическая регрессия. Каждый класс представлен 15 вакансиями крупных работодателей. Эти же объявления использовались при настройке фильтров. Для оценки качества на новых вакансиях нужен отдельный срез.

| Модель | Верных ответов | Macro-F1 |
|---|---:|---:|
| Логистическая регрессия (v1) | 54 | 0,714 |
| Ансамбль (v2) | 58 | 0,771 |
| LightGBM (v3) | 52 | 0,684 |
| RuBERT-tiny2, 3 эпохи | 43 | 0,560 |
| RuBERT-tiny2, 8-я эпоха из 10 | 54 | 0,721 |
| RuBERT-tiny2, 16-я эпоха из 50 | 54 | 0,723 |
| Логистическая регрессия на разбиении RuBERT | 54 | 0,717 |

## Проверка выпуска на CPU

Нужны uv, Python 3.12 и архив `vacancy_grade.zip` от автора. Каталог `gold/` содержит входы и метки, `models/` - три модели MLflow. Загружайте только доверенные веса. Выполняйте команды в PowerShell из корня проекта.

Укажите полный путь к архиву в `GRADE_ZIP`. Команды ниже распакуют его в новый каталог `vacancy_grade` рядом с архивом. Оставьте распакованные файлы на месте, поскольку реестр хранит пути к ним.

```powershell
uv sync --locked --no-dev --extra bert --extra lgbm
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:GRADE_DIR = Join-Path (Split-Path -Parent $env:GRADE_ZIP) 'vacancy_grade'
Expand-Archive -LiteralPath $env:GRADE_ZIP -DestinationPath $env:GRADE_DIR
$env:MLFLOW_TRACKING_URI = 'sqlite:///' + $env:GRADE_DIR.Replace('\', '/') + '/mlflow.db'
$env:MLFLOW_REGISTRY_URI = $env:MLFLOW_TRACKING_URI
```

[Скрипт выпуска](01_src/pipeline.py) сравнивает кандидата с версией под алиасом `champion`. До первой публикации порог задаёт v1. Если Macro-F1 на тех же вакансиях ниже порога, скрипт возвращает код 1 и оставляет текущую версию. Метрики сравниваются без округления.

```powershell
& $py 01_src/pipeline.py --data $env:GRADE_DIR --register --version 3
& $py 01_src/pipeline.py --data $env:GRADE_DIR --version 2
```

Первая команда регистрирует модели и отклоняет LightGBM. Вторая назначает ансамблю алиас `champion`. Для следующих сравнений `--register` не нужен. MLflow сохраняет версии моделей, ID запусков обучения, хеш выборки, метрики, матрицу ошибок и прогнозы по ID.

Чтобы вернуть v1 в этом же реестре, выполните

```powershell
& $py -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('vacancy_grade', 'champion', '1')"
```

Без `--data` скрипт читает `data/gold`. Если `MLFLOW_TRACKING_URI` не задан, он обращается к `http://127.0.0.1:5000` и при успехе меняет алиас в этом реестре.

## Airflow

Для Docker Compose достаточно распакованного архива. Задайте `GRADE_DIR` в PowerShell или в локальном `.env`. Контейнер читает архив без права записи. История Airflow и отдельный реестр MLflow хранятся в томе `airflow_home`.

```powershell
docker compose up -d --build airflow
docker compose logs -f airflow
```

После сообщения `Airflow is ready` нажмите Ctrl+C. Откройте [Airflow](http://127.0.0.1:8086) под именем `admin`. Пароль покажет команда `docker compose exec airflow cat /opt/airflow/simple_auth_manager_passwords.json.generated`.

В [DAG vacancy_grade](dags/vacancy_grade.py) задача `prepare` проверяет ID и поля, регистрирует модели и передаёт хеш выборки. Задача `evaluate` сверяет хеш и возвращает ID сравнения в MLflow. После успешной проверки Macro-F1 в `validate` задача `publish` меняет алиас. Тексты вакансий в XCom не передаются.

Запускайте DAG через Trigger по одному разу для каждого значения `version`. [Результаты трёх запусков](artifacts/airflow.json) можно сверить с таблицей.

| version | Результат |
|---:|---|
| 2 | Ансамбль проходит порог v1 и получает алиас champion. |
| 3 | LightGBM уступает ансамблю. validate возвращает ошибку, publish пропускается. |
| 2 | При повторе все четыре задачи проходят, champion остаётся на v2. |

В первом запуске имя аргумента `run_id` совпало со служебным именем Airflow. После замены на `mlflow_id` повторили только проверку и публикацию. Команда `docker compose down` останавливает Airflow с сохранением истории.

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
