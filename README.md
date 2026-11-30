# Titanic — ML from baseline to CatBoost

Учебный проект бинарной классификации: предсказание выживания пассажиров Titanic.

## Результат

**Итоговая модель:** CatBoost + `Title` (из `Name`).  
**Holdout (179 пассажиров):** Accuracy **0.8324**, LogLoss **0.4293**, Brier **0.1282**.  
**Матрица ошибок:** `[[99, 11], [19, 50]]`.  
**CV (5 фолдов):** LogLoss **0.3993**, Accuracy **0.8245**.

Метрики CV отражают эксперименты по выбору модели; отложенная проверка использовалась и на ранних этапах, поэтому не является полностью независимой оценкой процесса подбора. Оценка Kaggle здесь не заявляется.

## Что сделано

1. EDA, заполнение пропусков внутри CV, Logistic Regression и регуляризация.
2. Decision Tree: Gini, глубина, минимальный размер листа, анализ переобучения.
3. Random Forest и Gradient Boosting: настройка, LogLoss, Early Stopping.
4. CatBoost: категориальные признаки, `Title`, `Deck`, `LogFare`, `TicketGroupSize`.
5. Калибровка вероятностей, Brier Score, проверка на holdout, Kaggle submission.

Ключевые эксперименты и ограничения собраны в [`RESULTS.md`](RESULTS.md).

## Структура

```text
notebooks/                # Ход работы по этапам
create_submission.py      # Воспроизводимый итоговый прогноз
submission.csv            # Готовая отправка на Kaggle
requirements.txt          # Зависимости
RESULTS.md                # Краткий журнал результатов
README.md                 # Этот файл
data/train.csv, test.csv   # Исходные данные (если доступны локально)
```

## Запуск

Python 3.11+ (для точного воспроизведения рекомендуется одинаковое окружение).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python create_submission.py
```

Для просмотра экспериментов: из корня проекта запусти `jupyter lab` и открой ноутбуки из `notebooks/`. В них сохранены основные результаты, а некоторые промежуточные ячейки показывают историю проб и изменений.

Скрипт читает `data/train.csv` и `data/test.csv`, обучает CatBoost на всех размеченных данных и сохраняет `submission.csv` (418 строк, колонки `PassengerId`, `Survived`).

**Датасет:** [Kaggle Titanic](https://www.kaggle.com/competitions/titanic). Целевая переменная `Survived`. `test.csv` не содержит ответов; реальный Kaggle score появится только после загрузки решения.


## Dataset

[Kaggle — Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic/data)

The repository includes the original `train.csv` and `test.csv` datasets for reproducibility.

## Kaggle Result

- Competition: Titanic — Machine Learning from Disaster
- Final model: CatBoost + Title
- Holdout Accuracy: 0.8324
- Holdout LogLoss: 0.4293
- Kaggle Public Score (Accuracy): **0.77511**

The difference between local validation and Kaggle results
highlights the importance of evaluating generalization on unseen data.