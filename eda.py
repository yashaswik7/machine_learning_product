import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random

# Set random seed for reproducibility
random.seed(42)

def main():
    # Read dataset in chunks
    chunk_size = 10000
    chunks = pd.read_csv('data/raw/IMDB Dataset.csv', chunksize=chunk_size)
    
    # Get basic info from first chunk
    first_chunk = next(chunks)
    print('Dataset columns:', first_chunk.columns)
    print('\nFirst few rows:')
    print(first_chunk.head())

    # Basic statistics
    print('\nDataset info:')
    print(first_chunk.info())
    
    print('\nLabel distribution:')
    print(first_chunk['sentiment'].value_counts())
    
    # Plot label distribution
    sns.countplot(x='sentiment', data=first_chunk)
    plt.title('Sentiment Distribution')
    plt.savefig('results/sentiment_distribution.png')
    plt.close()

    # Example review analysis
    print('\nExample positive review:')
    print(first_chunk[first_chunk['sentiment'] == 'positive']['review'].iloc[0])
    
    print('\nExample negative review:')
    print(first_chunk[first_chunk['sentiment'] == 'negative']['review'].iloc[0])

if __name__ == '__main__':
    main()
