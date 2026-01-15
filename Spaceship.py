import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score, cross_validate
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
pd.set_option('display.max_columns', None)
print("HEAD TRAIN", train.head())
print(test.shape)
print(train.shape)
print(train.describe())
print(test.describe())
print(train.info())
print(test.info())
print("MISSING VALUES IN TRAIN:", train.isnull().sum())
print("MISSING VALUES IN TEST:",test.isnull().sum() )
X = train.drop('Transported', axis=1)
y = train['Transported']
class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        spending_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
        X['TotalSpending'] = X[spending_cols].sum(axis=1)
        X[['Deck', 'CabinNum', 'Side']] = X['Cabin'].str.split('/', expand=True)
        X['CabinNum'] = pd.to_numeric(X['CabinNum'], errors='coerce')
        X= X.drop(columns=['Cabin'])
        return X
numeric_features = [
    'Age', 'RoomService', 'FoodCourt', 'ShoppingMall',
    'Spa', 'VRDeck', 'CabinNum', 'TotalSpending'
]

categorical_features = [
    'HomePlanet', 'Destination', 'CryoSleep',
    'VIP', 'Deck', 'Side'
]
numeric_pipeline =Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])
preprocessor = ColumnTransformer([
    ('num', numeric_pipeline, numeric_features),
    ('cat', categorical_pipeline, categorical_features)
])
pipeline = Pipeline([
    ('fe', FeatureEngineer()) ,
    ('preprocessor', preprocessor),
    ('model', LogisticRegression(max_iter=1000))
])


X = train.drop('Transported', axis=1)
y = train['Transported']

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_val)
print(classification_report(y_val, y_pred))
test_pred = pipeline.predict(test)
submission = pd.DataFrame({
    'PassengerId': test['PassengerId'],
    'Transported' : test_pred
})
cv = StratifiedShuffleSplit(n_splits=5, random_state=42)
scores = cross_validate(
    pipeline,
    X, y,
    cv=cv,
    scoring={'acc': 'accuracy', 'auc': 'roc_auc'},
    return_train_score=True)
print("CV Accuracy:", scores['test_acc'].mean(), "+/-", scores['test_acc'].std())
print("CV ROC-AUC:", scores['test_auc'].mean(), "+/-", scores['test_auc'].std())
param_grid = {
    'model__C': [0.01, 0.1, 1.0, 5, 10],
    'model__penalty': ['l2']
}
grid = GridSearchCV(
    pipeline,
    param_grid=param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1
)
grid.fit(X, y)
print("Best CV ROC_AUC:", grid.best_score_)
print("Best parameters:", grid.best_params_)
pipeline_hgb = Pipeline([
    ('fe', FeatureEngineer()) ,
    ('preprocessor', preprocessor),
    ('model', HistGradientBoostingClassifier(max_depth=6, learning_rate=0.05))
])
scores_hgb = cross_validate(
    pipeline_hgb,
    X, y,
    cv=5,
    scoring='roc_auc'
)
print("HGB ROC-AUC:", scores_hgb['test_score'].mean())
best_model = grid.best_estimator_
best_model.fit(X, y)
test_pred = best_model.predict(test)

submission = pd.DataFrame({
    'PassengerId': test['PassengerId'],
    'Transported' : test_pred
})
submission.to_csv("SUBMISSION.csv", index=False)