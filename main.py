import pandas as pd
import numpy as np
import re
from catboost import CatBoostRanker, Pool

SEED = 993
MODEL_PARAMS = {
    'iterations': 120,
    'learning_rate': 0.1,
    'depth': 16, 
    'loss_function': 'YetiRank',
    'eval_metric': 'NDCG:top=10',
    'random_seed': SEED,
    'logging_level': 'Silent'
}

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower().strip()
    if text in ['none', 'nan', 'null', '']:
        return ""
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def calc_overlap(row, col_query, col_text):
    query_words = set(row[col_query].split())
    text_words = set(row[col_text].split())
    if not query_words or not text_words:
        return 0
    return len(query_words.intersection(text_words))

def prepare_features(df):
    print("  Processing text columns...")
    text_cols = ['query', 'product_title', 'product_description']
    for col in text_cols:
        df[f'{col}_clean'] = df[col].apply(clean_text)
    
    print("  Generating overlap features...")
    df['title_overlap'] = df.apply(lambda x: calc_overlap(x, 'query_clean', 'product_title_clean'), axis=1)
    df['desc_overlap'] = df.apply(lambda x: calc_overlap(x, 'query_clean', 'product_description_clean'), axis=1)
    
    df['query_len_clean'] = df['query_clean'].apply(lambda x: len(x.split()))
    df['title_len_clean'] = df['product_title_clean'].apply(lambda x: len(str(x).split()))
    
    # Ratio
    df['title_overlap_ratio'] = df['title_overlap'] / df['query_len_clean'].replace(0, 1)
    
    return df

def main():
    print("Loading data...")
    try:
        train_df = pd.read_csv('train.csv')
        test_df = pd.read_csv('test.csv')
    except FileNotFoundError:
        print("Error: train.csv or test.csv not found.")
        return

    train_df.fillna('', inplace=True)
    test_df.fillna('', inplace=True)

    print("Feature Engineering (Train)...")
    train_df = prepare_features(train_df)
    
    print("Feature Engineering (Test)...")
    test_df = prepare_features(test_df)

    features = ['title_overlap', 'title_overlap_ratio', 'desc_overlap', 'query_len_clean', 'title_len_clean']
    
    X_full = train_df[features]
    y_full = train_df['relevance']
    queries_full = train_df['query_id']

    full_pool = Pool(data=X_full, label=y_full, group_id=queries_full)
    test_pool = Pool(data=test_df[features], group_id=test_df['query_id'])

    print(f"Training CatBoostRanker (Depth={MODEL_PARAMS['depth']})...")
    final_model = CatBoostRanker(**MODEL_PARAMS)
    final_model.fit(full_pool)

    print("Predicting...")
    test_df['prediction'] = final_model.predict(test_pool)

    submission = test_df[['id', 'prediction']]
    submission.to_csv('submission.csv', index=False)
    
    print("submission.csv saved.")

if __name__ == '__main__':
    main()
