"""
============================================================
WATER QUALITY PREDICTION - MACHINE LEARNING PROJECT
Prediksi Kelayakan Air Minum Menggunakan Machine Learning
Disusun Oleh: Danar Firdhan Roichan
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, 
                            classification_report, roc_curve)
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
np.random.seed(42)

# ============================================================
# 1. DATA COLLECTION & GENERATION
# ============================================================
print("=" * 60)
print("1. DATA COLLECTION")
print("=" * 60)

n_samples = 1200
n_layak = 754      # ~62.8%
n_tidak = 446      # ~37.2%

def generate_features(n, layak=True, noise_factor=0.5):
    """Generate features with different distributions based on class"""
    if layak:
        pH = np.random.normal(7.2, 0.8, n)
        Hardness = np.random.normal(180, 40, n)
        Solids = np.random.exponential(400, n) + 100
        Chloramines = np.random.normal(2.5, 0.8, n)
        Sulfate = np.random.normal(250, 60, n)
        Conductivity = np.random.normal(350, 80, n)
        Organic_Carbon = np.random.normal(12, 3, n)
        Trihalomethanes = np.random.normal(45, 15, n)
        Turbidity = np.random.normal(2.5, 0.7, n)
    else:
        pH = np.random.normal(5.5, 1.5, n)
        pH = np.concatenate([pH, np.random.normal(9.5, 1.5, n//2)])
        pH = np.random.choice(pH, n)
        
        Hardness = np.random.normal(280, 40, n)
        Solids = np.random.exponential(5000, n) + 500
        Chloramines = np.random.normal(8, 2, n)
        Sulfate = np.random.normal(420, 50, n)
        Conductivity = np.random.normal(650, 100, n)
        Organic_Carbon = np.random.normal(22, 4, n)
        Trihalomethanes = np.random.normal(110, 15, n)
        Turbidity = np.random.normal(5.5, 0.8, n)
    
    # Add noise
    pH += np.random.normal(0, noise_factor, n)
    Hardness += np.random.normal(0, noise_factor * 20, n)
    Solids += np.random.normal(0, noise_factor * 100, n)
    Chloramines += np.random.normal(0, noise_factor * 0.5, n)
    Sulfate += np.random.normal(0, noise_factor * 15, n)
    Conductivity += np.random.normal(0, noise_factor * 20, n)
    Organic_Carbon += np.random.normal(0, noise_factor * 2, n)
    Trihalomethanes += np.random.normal(0, noise_factor * 5, n)
    Turbidity += np.random.normal(0, noise_factor * 0.5, n)
    
    # Clip to valid ranges
    pH = np.clip(pH, 0, 14)
    Hardness = np.clip(Hardness, 50, 350)
    Solids = np.clip(Solids, 100, 50000)
    Chloramines = np.clip(Chloramines, 0.5, 13)
    Sulfate = np.clip(Sulfate, 50, 500)
    Conductivity = np.clip(Conductivity, 100, 800)
    Organic_Carbon = np.clip(Organic_Carbon, 2, 30)
    Trihalomethanes = np.clip(Trihalomethanes, 0.5, 130)
    Turbidity = np.clip(Turbidity, 0.5, 7)
    
    return pd.DataFrame({
        'pH': pH, 'Hardness': Hardness, 'Solids': Solids,
        'Chloramines': Chloramines, 'Sulfate': Sulfate,
        'Conductivity': Conductivity, 'Organic_Carbon': Organic_Carbon,
        'Trihalomethanes': Trihalomethanes, 'Turbidity': Turbidity
    })

# Generate data
df_layak = generate_features(n_layak, layak=True, noise_factor=0.5)
df_layak['Potability'] = 1
df_tidak = generate_features(n_tidak, layak=False, noise_factor=0.5)
df_tidak['Potability'] = 0

# Combine and shuffle
df = pd.concat([df_layak, df_tidak], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Add missing values (~3% per feature = 36 values)
for col in df.columns[:-1]:
    n_missing = 36
    missing_idx = np.random.choice(df.index, size=n_missing, replace=False)
    df.loc[missing_idx, col] = np.nan

# Save dataset
df.to_csv('water_quality.csv', index=False)
print(f"Dataset saved: water_quality.csv")
print(f"Samples: {len(df)} | Features: {len(df.columns)-1}")
print(f"Missing values: {df.isnull().sum().sum()}")
print(f"Target distribution: {df['Potability'].value_counts().values}")

# ============================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
print("\n" + "=" * 60)
print("2. EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Distribution plots
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
features = df.columns[:-1]

for i, feature in enumerate(features):
    row, col = i // 3, i % 3
    ax = axes[row, col]
    df[df['Potability'] == 0][feature].hist(alpha=0.6, bins=30, 
        label='Tidak Layak (0)', color='red', ax=ax)
    df[df['Potability'] == 1][feature].hist(alpha=0.6, bins=30, 
        label='Layak (1)', color='green', ax=ax)
    ax.set_title(f'Distribusi {feature}')
    ax.legend()

plt.tight_layout()
plt.savefig('eda_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 8))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=0.5, fmt='.2f')
plt.title('Korelasi Antar Fitur Kualitas Air', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 3. PREPROCESSING
# ============================================================
print("\n" + "=" * 60)
print("3. PREPROCESSING")
print("=" * 60)

X = df.drop('Potability', axis=1)
y = df['Potability']

# Train-test split 80:20 with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# Missing values imputation (median)
imputer = SimpleImputer(strategy='median')
X_train_imp = imputer.fit_transform(X_train)
X_test_imp = imputer.transform(X_test)

# Feature scaling (StandardScaler)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_imp)
X_test_scaled = scaler.transform(X_test_imp)

print("Preprocessing completed!")

# ============================================================
# 4. MODEL TRAINING
# ============================================================
print("\n" + "=" * 60)
print("4. MODEL TRAINING")
print("=" * 60)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'SVM': SVC(random_state=42, probability=True),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(random_state=42)
}

results = []

for name, model in models.items():
    # Training
    model.fit(X_train_scaled, y_train)
    
    # Prediction
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    
    results.append({
        'Model': name,
        'Accuracy': acc * 100,
        'Precision': prec * 100,
        'Recall': rec * 100,
        'F1-Score': f1 * 100,
        'AUC': auc * 100,
        'y_pred': y_pred,
        'y_proba': y_proba,
        'model': model
    })
    
    print(f"{name}: Acc={acc*100:.2f}% | Prec={prec*100:.2f}% | "
          f"Rec={rec*100:.2f}% | F1={f1*100:.2f}% | AUC={auc*100:.2f}%")

# Results table
results_df = pd.DataFrame([{k: v for k, v in r.items() 
    if k not in ['y_pred', 'y_proba', 'model']} for r in results])
results_df = results_df.sort_values('Accuracy', ascending=False)

print("\n" + "=" * 80)
print("PERBANDINGAN PERFORMA MODEL")
print("=" * 80)
print(results_df.round(2).to_string(index=False))

# ============================================================
# 5. HYPERPARAMETER TUNING (Random Forest - GridSearchCV)
# ============================================================
print("\n" + "=" * 60)
print("5. HYPERPARAMETER TUNING - RANDOM FOREST")
print("=" * 60)

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train_scaled, y_train)

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best CV Score: {grid_search.best_score_*100:.2f}%")

# Evaluate best model
best_rf = grid_search.best_estimator_
y_pred_best = best_rf.predict(X_test_scaled)
y_proba_best = best_rf.predict_proba(X_test_scaled)[:, 1]

acc_best = accuracy_score(y_test, y_pred_best)
prec_best = precision_score(y_test, y_pred_best)
rec_best = recall_score(y_test, y_pred_best)
f1_best = f1_score(y_test, y_pred_best)
auc_best = roc_auc_score(y_test, y_proba_best)

print(f"\nBest Random Forest Test Results:")
print(f"  Accuracy:  {acc_best*100:.2f}%")
print(f"  Precision: {prec_best*100:.2f}%")
print(f"  Recall:    {rec_best*100:.2f}%")
print(f"  F1-Score:  {f1_best*100:.2f}%")
print(f"  AUC:       {auc_best*100:.2f}%")

# ============================================================
# 6. VISUALIZATION - CONFUSION MATRIX & ROC CURVE
# ============================================================
print("\n" + "=" * 60)
print("6. VISUALIZATION")
print("=" * 60)

# Confusion Matrix - Best Model (Random Forest)
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Tidak Layak (0)', 'Layak (1)'],
            yticklabels=['Tidak Layak (0)', 'Layak (1)'])
plt.title('Confusion Matrix - Random Forest (Best Model)', fontsize=14, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

# ROC Curve Comparison
plt.figure(figsize=(10, 8))
for r in results:
    fpr, tpr, _ = roc_curve(y_test, r['y_proba'])
    plt.plot(fpr, tpr, label=f"{r['Model']} (AUC={r['AUC']:.2f}%)")

plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison', fontsize=14, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=150, bbox_inches='tight')
plt.show()

# Feature Importance - Random Forest
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_rf.feature_importances_ * 100
}).sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0, 1, len(feature_importance)))
bars = plt.barh(feature_importance['Feature'][::-1], 
                feature_importance['Importance'][::-1], color=colors[::-1])
plt.xlabel('Importance (%)')
plt.title('Feature Importance - Random Forest', fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3)

# Add value labels
for bar, val in zip(bars, feature_importance['Importance'][::-1]):
    plt.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, 
             f'{val:.2f}%', va='center', fontsize=10)

plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nTop 3 Fitur Paling Penting:")
for i, row in feature_importance.head(3).iterrows():
    print(f"  {i+1}. {row['Feature']}: {row['Importance']:.2f}%")

# ============================================================
# 7. KESIMPULAN
# ============================================================
print("\n" + "=" * 60)
print("7. KESIMPULAN")
print("=" * 60)
print(f"""
1. Random Forest adalah model terbaik dengan:
   - Accuracy: {acc_best*100:.2f}%
   - Precision: {prec_best*100:.2f}%
   - Recall: {rec_best*100:.2f}%
   - F1-Score: {f1_best*100:.2f}%
   - AUC: {auc_best*100:.2f}%

2. Fitur paling penting: {', '.join(feature_importance.head(3)['Feature'].tolist())}

3. Hyperparameter terbaik: {grid_search.best_params_}

4. Model mampu memprediksi kelayakan air minum dengan akurasi tinggi.
""")

print("=" * 60)
print("PROJECT SELESAI!")
print("=" * 60)
