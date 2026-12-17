# Грейд IT-вакансии

[Блокнот](baseline.ipynb) восстанавливает уровень позиции из заголовка, описания, специализации и границ стажа. Прямые упоминания уровня скрыты. Пять классов соответствуют стажёру, Junior, Middle, Senior и руководителю команды.

## Данные и окружение

Для запуска нужны Git, uv и Python 3.12. Команды выполняются из корня проекта в PowerShell. Переменная `DVC_STORAGE` указывает на локальный каталог с объектами DVC. Путь к нему и содержимое вакансий в Git не попадают.

```powershell
uv sync --locked
uv run --locked nbstripout --install
uv run --locked dvc remote add --local -f -d local "$env:DVC_STORAGE"
uv run --locked dvc pull
uv run --locked dvc status
```

Для восстановления нужны оба снимка. `data/raw.dvc` указывает на исходные объявления CrossJob, `data/gold.dvc` на входы и ответы контрольной выборки. Перед редактированием файла, связанного с кэшем, выполните `dvc unprotect` для его пути.

## Локальное обучение

Если MLflow уже запущен, достаточно проверить адрес в переменной `MLFLOW_TRACKING_URI`. Для нового локального сервера задайте `MLFLOW_HOME` как путь к каталогу данных вне репозитория. В отдельном терминале выполните команды из корня проекта.

```powershell
$python = (Resolve-Path .venv/Scripts/python.exe).Path
New-Item -ItemType Directory -Force -Path $env:MLFLOW_HOME | Out-Null
Push-Location $env:MLFLOW_HOME
try {
    & $python -m mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./artifacts
} finally {
    Pop-Location
}
```

Запустите ячейки по порядку или выполните в первом терминале

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
uv run --locked jupyter execute baseline.ipynb --inplace --timeout=180
```

В [MLflow](http://127.0.0.1:5000) откройте эксперимент `vacancy_grade`. У запуска `baseline` есть параметры обучения, версии кода и данных, Macro-F1, accuracy, матрица ошибок и прогнозы по ID. Модель включает маскирование грейда, TF-IDF, кодирование категорий и логистическую регрессию. Блокнот загружает её обратно из MLflow и сверяет прогнозы перед сохранением в `data/baseline.joblib`. Загружайте только собственные доверенные артефакты.

Регистрация выбранной модели в Model Registry выполняется отдельно. Повторное обучение создаёт новый запуск, действующую версию сервиса оно не меняет.

## Ограничения проверки

Контрольная выборка состоит из 75 вакансий крупных работодателей, по 15 на класс. Она использовалась при отладке фильтров. Для оценки переноса на новые вакансии нужен следующий срез.
