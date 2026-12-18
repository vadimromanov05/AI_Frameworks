# Лабораторные работы 1–5: Исследование алгоритмов машинного обучения

**Датасеты:**
- **Классификация:** BEED — Bangalore EEG Epilepsy Dataset (UCI)  
  https://archive.ics.uci.edu/dataset/1134/beed:+bangalore+eeg+epilepsy+dataset  
  Задача: классификация ЭЭГ-сигналов на 4 класса (Healthy / Generalized / Focal / Seizure Events).  
  Практическая ценность: автоматическое обнаружение эпилептических приступов для помощи врачам-неврологам.

- **Регрессия:** Air Quality (UCI)  
  https://archive.ics.uci.edu/dataset/360/air+quality  
  Задача: предсказание концентрации бензола C6H6(GT) по показаниям химических сенсоров.  
  Практическая ценность: мониторинг качества воздуха в городе и оценка загрязнения.

## Структура репозитория

```
ml-labs-beed-airquality/
├── README.md
├── data/
│   ├── BEED_Data.csv
│   └── AirQualityUCI.csv
├── notebooks/
│   ├── 01_KNN.ipynb
│   ├── 02_Logistic_Linear_Regression.ipynb
│   ├── 03_Decision_Tree.ipynb
│   ├── 04_Random_Forest.ipynb
│   ├── 05_Gradient_Boosting.ipynb
│   └── 00_Summary_Comparison.ipynb
└── src/
    └── utils.py
```

## Метрики

**Классификация (BEED):**
- Accuracy
- Macro-F1
- Weighted-F1
- ROC-AUC (OvR)

**Регрессия (Air Quality):**
- MAE
- RMSE
- R²

## Как запустить

```bash
pip install -r requirements.txt
python -m notebook
```

## Результаты (кратко)

См. `notebooks/00_Summary_Comparison.ipynb` — полное сравнение sklearn vs собственной реализации + улучшенный бейзлайн для всех 5 алгоритмов.
