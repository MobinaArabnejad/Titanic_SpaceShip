# Spaceship Titanic (Kaggle) — Binary Classification Pipeline

This repository contains an end-to-end machine learning solution for the Kaggle Spaceship Titanic competition.  
The goal is to predict whether a passenger was Transported (True/False) based on demographic, cabin, and spending features.

- Competition: Kaggle — Spaceship Titanic
- Task: Binary classification (`Transported`)
- Output: SUBMISSION.csv for Kaggle submission

> Note: This project is for educational/portfolio purposes.
---

## Results
- Kaggle Public Score: 0.79214 
  (Submission file: `SUBMISSION.csv`)

  
---


## Dataset

Download the dataset from Kaggle (competition page):
https://www.kaggle.com/competitions/spaceship-titanic

Files used:
- train.csv
- test.csv
- sample_submission.csv
---

## What this project does

### 1) Data loading & inspection
- Loads train.csv and test.csv
- Prints basic dataset information (shape, missing values, summary stats)

### 2) Feature engineering (custom transformer)
A custom scikit-learn transformer (`FeatureEngineer`) creates additional features:
- TotalSpending = sum of spending columns:
- RoomService, FoodCourt, ShoppingMall, Spa, VRDeck
- Splits Cabin into:
- Deck, CabinNum, Side
- Converts CabinNum to numeric (invalid parsing → NaN)

### 3) Preprocessing
Uses ColumnTransformer with separate pipelines:
- Numeric pipeline
- Median imputation
- Standard scaling
- Categorical pipeline
- Most-frequent imputation
- One-hot encoding (`handle_unknown="ignore"`)

### 4) Modeling & evaluation
- Trains a baseline model using a scikit-learn Pipeline
- Reports metrics on validation split (e.g., classification report)
- Performs cross-validation with:
- Accuracy
- ROC-AUC
- Runs GridSearchCV to tune model hyperparameters
- Optionally evaluates an alternative model (e.g., `HistGradientBoostingClassifier`) for comparison

### 5) Submission generation
- Predicts on Kaggle test.csv
- Creates and exports SUBMISSION.csv in the required format

---

## Tech Stack
- Python
- pandas, numpy
- scikit-learn
- (Optional) matplotlib/seaborn (if you add plots)

---
