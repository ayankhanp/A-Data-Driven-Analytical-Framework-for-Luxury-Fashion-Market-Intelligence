
"""churn_model.py
Creates a synthetic customer table, trains a simple churn model (RandomForest),
outputs sample predictions and a feature importance plot.
"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import matplotlib.pyplot as plt
from pathlib import Path
root = Path(__file__).resolve().parents[1]

def generate_customers(n=2000, seed=10):
    np.random.seed(seed)
    customer_id = [f'C{{:05d}}'.format(i) for i in range(n)]
    recency_days = np.random.exponential(scale=180, size=n).astype(int)
    frequency = np.random.poisson(2, size=n)
    monetary = np.round(np.random.lognormal(mean=8, sigma=1.0, size=n),2)
    vip_flag = (monetary > np.percentile(monetary,90)).astype(int)
    web_engagement = np.random.beta(2,5,size=n)
    promo_sensitivity = np.random.beta(2,3,size=n)
    # churn probability (synthetic)
    churn_prob = 0.2 + 0.0005*recency_days - 0.05*(frequency>3) - 0.00001*monetary + 0.2*promo_sensitivity - 0.15*vip_flag
    churn = (np.random.rand(n) < churn_prob).astype(int)
    df = pd.DataFrame({
        'customer_id': customer_id,
        'recency_days': recency_days,
        'frequency': frequency,
        'monetary': monetary,
        'vip_flag': vip_flag,
        'web_engagement': web_engagement,
        'promo_sensitivity': promo_sensitivity,
        'churn': churn
    })
    return df

def train_model(df):
    features = ['recency_days','frequency','monetary','vip_flag','web_engagement','promo_sensitivity']
    X = df[features]
    y = df['churn']
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=42)
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    preds = model.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, preds)
    print('AUC:', auc)
    print(classification_report(y_test, model.predict(X_test)))
    # feature importances
    importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    plt.figure(figsize=(6,4))
    importances.plot(kind='bar')
    plt.title('Feature Importances (RandomForest)')
    plt.tight_layout()
    plt.savefig(root / 'images' / 'churn_feature_importance.png', dpi=150)
    df.to_csv(root / 'data' / 'synthetic_customers.csv', index=False)
    # save predictions sample
    preds_df = X_test.copy()
    preds_df['churn_prob'] = preds
    preds_df['churn_label'] = model.predict(X_test)
    preds_df.to_csv(root / 'data' / 'churn_predictions_sample.csv', index=False)
    print('Saved synthetic_customers.csv and churn predictions.')

def main():
    df = generate_customers()
    train_model(df)

if __name__ == '__main__':
    main()
