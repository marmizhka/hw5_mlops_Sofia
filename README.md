# HW5 MLOps Sofia

## Цель
Демонстрация воспроизводимости ML-эксперимента с использованием DVC и MLflow.

## Как запустить
1. Установите зависимости: `pip install -r requirements.txt`
2. Инициализируйте DVC: `dvc init`
3. Запустите пайплайн: `dvc repro`
4. Посмотрите метрики в MLflow UI: `mlflow ui`

## Структура
- `src/`: Скрипты подготовки и обучения.
- `data/`: Данные (управляются через DVC).
- `dvc.yaml`: Описание пайплайна.
- `feature_store.yaml`: Конфигурация Feature Store.
