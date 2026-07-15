# AI Job Salary Predictor

Predicts salaries (USD) for AI/ML job postings using a scikit-learn pipeline trained
and compared across multiple regression models.

## Overview

- **Dataset:** 15,000 AI/ML job postings (job title, experience level, industry,
  required skills, location, remote ratio, etc.)
- **Models compared:** Linear Regression, Ridge Regression, Random Forest
- **Model selection:** 5-fold cross-validation on the training split (not a single
  train/test split), with a final honest evaluation on a held-out test set
- **Best model:** Random Forest — **R² = 0.88**, MAE ≈ $15,000 on unseen data


## Project structure

```
├── Build_model.ipynb        # Full analysis: EDA, cleaning, pipeline, model comparison
├── ai_job_dataset.csv         # Raw dataset (needed only to re-run the notebook)
└── README.md
```

## Tech stack

Python, Pandas, Scikit-learn, Streamlit, Joblib, Matplotlib, Seaborn

## Author

Rushani Sivakumar 
