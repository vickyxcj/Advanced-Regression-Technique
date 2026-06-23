# ============================================================
# House Price Prediction - Kaggle Competition
# Project 4 - Supervised Machine Learning (Regression)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import os

# ============================================================
# STEP 1: LOAD DATASETS
# ============================================================
print("=" * 60)
print("STEP 1: Loading Datasets")
print("=" * 60)

train_df = pd.read_csv('train.csv')
test_df  = pd.read_csv('test.csv')

print(f"Training set shape : {train_df.shape}")
print(f"Test set shape     : {test_df.shape}")

test_ids = test_df['Id']

# ============================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Exploratory Data Analysis")
print("=" * 60)

print(f"\nTarget variable (SalePrice) stats:")
print(f"  Mean   : ${train_df['SalePrice'].mean():,.0f}")
print(f"  Median : ${train_df['SalePrice'].median():,.0f}")
print(f"  Min    : ${train_df['SalePrice'].min():,.0f}")
print(f"  Max    : ${train_df['SalePrice'].max():,.0f}")

os.makedirs('eda_plots', exist_ok=True)

# SalePrice distribution
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.histplot(train_df['SalePrice'], kde=True, color='steelblue')
plt.title('SalePrice Distribution')
plt.subplot(1, 2, 2)
sns.histplot(np.log1p(train_df['SalePrice']), kde=True, color='coral')
plt.title('Log(SalePrice) Distribution')
plt.tight_layout()
plt.savefig('eda_plots/saleprice_distribution.png', dpi=100)
plt.close()
print("Saved: eda_plots/saleprice_distribution.png")

# Correlation heatmap
numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
corr = train_df[numeric_cols].corr()
top_corr = corr['SalePrice'].abs().sort_values(ascending=False).head(16).index
plt.figure(figsize=(12, 10))
sns.heatmap(train_df[top_corr].corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('eda_plots/correlation_heatmap.png', dpi=100)
plt.close()
print("Saved: eda_plots/correlation_heatmap.png")

# ============================================================
# STEP 3: DATA PREPROCESSING
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Data Preprocessing")
print("=" * 60)

# Remove outliers
train_df = train_df[~((train_df['GrLivArea'] > 4000) & (train_df['SalePrice'] < 300000))]

# Log-transform target
y_train = np.log1p(train_df['SalePrice'])

# Combine train + test
train_features = train_df.drop(['Id', 'SalePrice'], axis=1)
test_features  = test_df.drop(['Id'], axis=1)
all_data = pd.concat([train_features, test_features], axis=0, ignore_index=True)

print(f"Combined dataset shape: {all_data.shape}")

# Fill NaN with 'None' for categorical features
none_fill_cols = [
    'PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
    'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
    'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
    'MasVnrType', 'MSSubClass'
]
for col in none_fill_cols:
    if col in all_data.columns:
        all_data[col] = all_data[col].fillna('None')

# Fill NaN with 0 for numeric features
zero_fill_cols = [
    'GarageYrBlt', 'GarageArea', 'GarageCars',
    'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
    'BsmtFullBath', 'BsmtHalfBath', 'MasVnrArea'
]
for col in zero_fill_cols:
    if col in all_data.columns:
        all_data[col] = all_data[col].fillna(0)

# LotFrontage: median per neighborhood
all_data['LotFrontage'] = all_data.groupby('Neighborhood')['LotFrontage'].transform(
    lambda x: x.fillna(x.median())
)

# Fill remaining missing values
for col in all_data.columns:
    if all_data[col].isnull().sum() > 0:
        if all_data[col].dtype == 'object':
            all_data[col] = all_data[col].fillna(all_data[col].mode()[0])
        elif all_data[col].dtype in ['float64', 'int64']:
            all_data[col] = all_data[col].fillna(all_data[col].median())
        else:
            all_data[col] = all_data[col].fillna(all_data[col].mode()[0])

print(f"Missing values remaining: {all_data.isnull().sum().sum()}")

# ============================================================
# STEP 4: FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Feature Engineering")
print("=" * 60)

all_data['TotalSF']      = all_data['TotalBsmtSF'] + all_data['1stFlrSF'] + all_data['2ndFlrSF']
all_data['TotalBaths']   = (all_data['FullBath'] + 0.5 * all_data['HalfBath'] +
                             all_data['BsmtFullBath'] + 0.5 * all_data['BsmtHalfBath'])
all_data['TotalPorchSF'] = (all_data['OpenPorchSF'] + all_data['EnclosedPorch'] +
                             all_data['3SsnPorch'] + all_data['ScreenPorch'])
all_data['HouseAge']     = all_data['YrSold'] - all_data['YearBuilt']
all_data['RemodAge']     = all_data['YrSold'] - all_data['YearRemodAdd']
all_data['HasPool']      = (all_data['PoolArea'] > 0).astype(int)
all_data['HasGarage']    = (all_data['GarageArea'] > 0).astype(int)
all_data['HasBasement']  = (all_data['TotalBsmtSF'] > 0).astype(int)
all_data['HasFireplace'] = (all_data['Fireplaces'] > 0).astype(int)

print("Feature engineering complete.")

# ============================================================
# STEP 5: ENCODE CATEGORICAL FEATURES
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Encoding Categorical Features")
print("=" * 60)

le = LabelEncoder()
for col in all_data.select_dtypes(include='object').columns:
    all_data[col] = le.fit_transform(all_data[col].astype(str))

print("Label encoding complete.")

# ============================================================
# STEP 6: SPLIT BACK INTO TRAIN / TEST
# ============================================================
n_train = train_features.shape[0]
X_train = all_data[:n_train]
X_test  = all_data[n_train:]

print(f"\nX_train shape : {X_train.shape}")
print(f"X_test shape  : {X_test.shape}")

# ============================================================
# STEP 7: MODEL TRAINING & COMPARISON
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: Model Training & Comparison")
print("=" * 60)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Linear Regression'          : LinearRegression(),
    'Ridge Regression'           : Ridge(alpha=10),
    'Lasso Regression'           : Lasso(alpha=0.001),
    'Decision Tree'              : DecisionTreeRegressor(max_depth=8, random_state=42),
    'Random Forest'              : RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    'Gradient Boosting'          : GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                              max_depth=4, random_state=42),
}

results = {}
print(f"\n{'Model':<25} {'CV RMSE':^12} {'Std':^10}")
print("-" * 50)

for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train,
                             scoring='neg_root_mean_squared_error', cv=kf, n_jobs=-1)
    rmse_mean = (-scores).mean()
    rmse_std  = (-scores).std()
    results[name] = rmse_mean
    print(f"{name:<25} {rmse_mean:^12.5f} {rmse_std:^10.5f}")

# ============================================================
# STEP 8: BEST MODEL & EVALUATION
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: Best Model & Evaluation")
print("=" * 60)

best_name  = min(results, key=results.get)
best_model = models[best_name]
print(f"\nBest model: {best_name}  (CV RMSE = {results[best_name]:.5f})")

best_model.fit(X_train, y_train)
train_preds   = np.expm1(best_model.predict(X_train))
y_train_orig  = np.expm1(y_train)

rmse = np.sqrt(mean_squared_error(y_train_orig, train_preds))
mae  = mean_absolute_error(y_train_orig, train_preds)
r2   = r2_score(y_train_orig, train_preds)

print(f"  RMSE : ${rmse:,.2f}")
print(f"  MAE  : ${mae:,.2f}")
print(f"  R²   : {r2:.4f}")

# Model comparison chart
plt.figure(figsize=(10, 5))
names  = list(results.keys())
values = list(results.values())
colors = ['red' if n == best_name else 'steelblue' for n in names]
plt.barh(names, values, color=colors)
plt.xlabel('CV RMSE (log scale)')
plt.title('Model Comparison (Best in Red)')
plt.tight_layout()
plt.savefig('eda_plots/model_comparison.png', dpi=100)
plt.close()
print("\nSaved: eda_plots/model_comparison.png")

# Feature importance
if hasattr(best_model, 'feature_importances_'):
    feat_imp = pd.Series(best_model.feature_importances_, index=X_train.columns)
    top20 = feat_imp.sort_values(ascending=False).head(20)
    plt.figure(figsize=(10, 6))
    top20.plot(kind='barh', color='steelblue')
    plt.title(f'Top 20 Feature Importances – {best_name}')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('eda_plots/feature_importance.png', dpi=100)
    plt.close()
    print("Saved: eda_plots/feature_importance.png")

# ============================================================
# STEP 9: GENERATE submission.csv
# ============================================================
print("\n" + "=" * 60)
print("STEP 9: Generating Kaggle Submission")
print("=" * 60)

test_preds = np.expm1(best_model.predict(X_test))
submission = pd.DataFrame({'Id': test_ids, 'SalePrice': test_preds})
submission.to_csv('submission.csv', index=False)

print("submission.csv created!")
print(submission.head(10).to_string(index=False))

# ============================================================
# STEP 10: SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("STEP 10: Summary")
print("=" * 60)
print(f"""
Best Model   : {best_name}
CV RMSE      : {results[best_name]:.5f}
Train RMSE   : ${rmse:,.2f}
Train MAE    : ${mae:,.2f}
Train R²     : {r2:.4f}

Files created:
  submission.csv
  eda_plots/
""")
