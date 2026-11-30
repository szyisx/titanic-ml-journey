# Краткий журнал экспериментов

**Схема:** 80/20 holdout (`random_state=42`), внутри Train — 5-fold Stratified CV. Подбор признаков и параметров проводился по CV; повторные эксперименты на одних фолдах могут давать оптимистичные оценки.

| Этап / конфигурация | CV Accuracy ↑ | CV LogLoss ↓ |
|---|---:|---:|
| Logistic Regression, scaled baseline | 0.7936 | 0.4466 |
| Decision Tree, depth=3, leaf=10 | 0.8104 | 0.5399 |
| Random Forest, depth=8, max_features=1 | 0.8329 | 0.4051 |
| Gradient Boosting, LR=0.05, 150 trees | 0.8301 | 0.4004 |
| CatBoost + Title | 0.8245 | 0.3993 |
| CatBoost + Title + Deck | 0.8203 | 0.4018 |
| CatBoost + Title + LogFare | 0.8231 | 0.3988 |
| CatBoost + Title + TicketGroupSize | 0.8273 | 0.3957 |

**CatBoost + Title, holdout (179):** Accuracy `0.8324`, LogLoss `0.4293`, Brier `0.1282`; confusion matrix `[[99, 11], [19, 50]]`.

**Почему финально выбран CatBoost + Title:** понятное построчное преобразование, нативная работа с категориями, близкий к лучшим CV LogLoss без усложнения. `LogFare` даёт ничтожную разницу; `Deck` не улучшил CV. У `TicketGroupSize` есть нюанс: признак, вычисляемый по train-фолду, даёт `0` неизвестным билетам на validation, тогда как на train нулей нет. Поэтому его не включали в финальную модель.

**Калибровка:** Sigmoid Calibration дала CV Accuracy `0.8301`, LogLoss `0.4013`, Brier `0.1233` — преимущества по вероятностным метрикам не обнаружено.

**Контроль воспроизводимости:** CSV-данные должны соответствовать Kaggle Titanic. Часть результатов в журнале сохранена из проведённых экспериментов и не пересчитывается при упаковке.
