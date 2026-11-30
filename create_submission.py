"""Финальный Kaggle Titanic submission: CatBoost + Title.

Запуск из корня titanic-ml:
    python create_submission.py

Требуются: pandas, catboost, scikit-learn.
Ожидает data/train.csv и data/test.csv. Создаёт submission.csv.
"""

from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier


FEATURES = ['Age', 'Sex', 'Pclass', 'Fare', 'RelativesCount', 'Title']
CATEGORICAL_FEATURES = ['Sex', 'Pclass', 'Title']


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Те же построчные преобразования, что и в titanic_final_start.ipynb."""
    result = data[['Age', 'Sex', 'Pclass', 'Fare']].copy()
    result['Sex'] = result['Sex'].map({'male': 0, 'female': 1})
    result['RelativesCount'] = data['SibSp'] + data['Parch']
    result['Title'] = data['Name'].str.extract(r',\s*([^.]*)\.', expand=False)
    return result[FEATURES]


def main() -> None:
    train_path = Path('data/train.csv')
    test_path = Path('data/test.csv')
    for path in (train_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(f'Не найден {path}. Запускай скрипт из корня проекта titanic-ml.')

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    X_all = prepare_features(train_df)
    X_test = prepare_features(test_df)
    y_all = train_df['Survived']

    if X_all[CATEGORICAL_FEATURES].isna().any().any() or X_test[CATEGORICAL_FEATURES].isna().any().any():
        raise ValueError('В категориальных столбцах есть пропуски — проверь подготовку Sex/Pclass/Title.')
    if list(X_all.columns) != list(X_test.columns):
        raise ValueError('Набор признаков train и test различается.')

    model = CatBoostClassifier(random_state=42, verbose=False)
    model.fit(X_all, y_all, cat_features=CATEGORICAL_FEATURES)
    predictions = model.predict(X_test).reshape(-1).astype(int)

    submission = pd.DataFrame({
        'PassengerId': test_df['PassengerId'],
        'Survived': predictions,
    })
    assert len(submission) == len(test_df) == 418, 'Неожиданное число строк в test.csv.'
    assert submission.columns.tolist() == ['PassengerId', 'Survived']
    assert submission.notna().all().all(), 'В submission есть пропуски.'
    assert submission['PassengerId'].is_unique
    assert submission['Survived'].isin([0, 1]).all()
    submission.to_csv('submission.csv', index=False)

    print('Готово: submission.csv')
    print('Строк:', len(submission))
    print(submission.head().to_string(index=False))


if __name__ == '__main__':
    main()
