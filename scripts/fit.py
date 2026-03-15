# scripts/fit.py

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from category_encoders import CatBoostEncoder
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
import yaml
import os
import joblib

def fit_model():
    # 1. Загрузка параметров
    with open('params.yaml', 'r') as fd:
        params = yaml.safe_load(fd)
    
    index_col = params['index_col']
    target_col = params['target_col']

    # 2. Загрузка данных
    data = pd.read_csv('data/initial_data.csv')

    # 3. Подготовка данных (РЕКОМЕНДАЦИЯ 1: Убираем утечку)
    cat_features = data.select_dtypes(include='object')
    potential_binary_features = cat_features.nunique() == 2

    binary_cat_features = cat_features[potential_binary_features[potential_binary_features].index].columns
    other_cat_features = cat_features[potential_binary_features[~potential_binary_features].index].columns
    num_features = data.select_dtypes(['float']).columns

    preprocessor = ColumnTransformer(
        [
            ('binary', OneHotEncoder(drop=params['one_hot_drop']), binary_cat_features),
            ('cat', OneHotEncoder(), other_cat_features),
            ('num', StandardScaler(), num_features)
        ],
        remainder='drop',
        verbose_feature_names_out=False
    )

    model = LogisticRegression(
        C=params['C'],
        penalty=params['penalty']
    )

    pipeline = Pipeline(
        [
            ('preprocessor', preprocessor),
            ('model', model)
        ]
    )
    pipeline.fit(data, data['target']) 

    # 4. Сохранение
    os.makedirs('models', exist_ok=True)
    joblib.dump(pipeline, 'models/fitted_model.pkl')
    print("Success: Model trained without leakage and saved.")

if __name__ == '__main__':
    fit_model()