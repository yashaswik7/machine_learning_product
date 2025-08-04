import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import pickle

def create_tfidf_features(df, max_features=5000):
    """Create TF-IDF features from processed text"""
    tfidf = TfidfVectorizer(max_features=max_features, ngram_range=(1,2))
    tfidf_matrix = tfidf.fit_transform(df['processed_review'])
    
    # Save vectorizer for later use
    with open('models/tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    
    return tfidf_matrix, tfidf.get_feature_names_out()

def reduce_dimensionality(tfidf_matrix, n_components=100):
    """Reduce feature dimensionality using SVD"""
    svd = TruncatedSVD(n_components=n_components)
    reduced_features = svd.fit_transform(tfidf_matrix)
    return reduced_features

def main():
    # Load processed data
    df = pd.read_csv('data/processed/IMDB_processed.csv')
    
    # Create directory for models if not exists
    import os
    os.makedirs('models', exist_ok=True)
    
    # Create TF-IDF features
    tfidf_matrix, feature_names = create_tfidf_features(df)
    
    # Reduce dimensionality
    reduced_features = reduce_dimensionality(tfidf_matrix)
    
    # Create feature DataFrame
    features_df = pd.DataFrame(reduced_features, 
                             columns=[f'svd_{i}' for i in range(reduced_features.shape[1])])
    features_df['sentiment'] = df['sentiment']
    
    # Save features
    features_df.to_csv('data/processed/features.csv', index=False)
    print("Feature engineering complete. Features saved to data/processed/features.csv")

if __name__ == '__main__':
    main()
