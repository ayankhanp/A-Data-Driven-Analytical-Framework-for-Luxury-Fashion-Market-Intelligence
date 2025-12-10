
"""index_builder.py
Builds a Market Mood Index from synthetic signals and outputs CSV + chart.
"""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
root = Path(__file__).resolve().parents[1]

def generate_synthetic_signals(n=104, seed=42):
    np.random.seed(seed)
    time = pd.date_range(end=pd.Timestamp.today(), periods=n, freq='W')
    sell_through = np.clip(np.cumsum(np.random.randn(n)*0.5 + 0.2), -3, 3)
    search_sentiment = np.clip(np.cumsum(np.random.randn(n)*0.4 + 0.1), -3, 3)
    travel_spend = np.clip(np.cumsum(np.random.randn(n)*0.6 + 0.15), -3, 3)
    influencer_index = np.clip(np.cumsum(np.random.randn(n)*0.7 + 0.05), -3, 3)
    df = pd.DataFrame({
        'week': time,
        'sell_through': sell_through,
        'search_sentiment': search_sentiment,
        'travel_spend': travel_spend,
        'influencer_index': influencer_index
    })
    return df

def build_market_mood_index(df):
    # simple z-score normalization and equal weighting
    signals = ['sell_through','search_sentiment','travel_spend','influencer_index']
    norm = (df[signals] - df[signals].mean())/df[signals].std()
    df['market_mood_index'] = norm.mean(axis=1)
    return df

def main():
    df = generate_synthetic_signals()
    df = build_market_mood_index(df)
    out_csv = root / 'data' / 'synthetic_market_mood.csv'
    df.to_csv(out_csv, index=False)
    # plot
    plt.figure(figsize=(10,4))
    plt.plot(df['week'], df['market_mood_index'], lw=2)
    plt.title('Synthetic Market Mood Index (weekly)')
    plt.xlabel('Week')
    plt.ylabel('Index (z-score)')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(root / 'images' / 'market_mood_index.png', dpi=150)
    print('Saved', out_csv, 'and chart.')

if __name__ == '__main__':
    main()
