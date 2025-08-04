import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

def clean_text(text):
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Convert to lowercase
    text = text.lower()
    return text

def preprocess_text(text):
    # Tokenize
    tokens = word_tokenize(text)
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    # Lemmatize
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)

def main():
    # Read raw data
    df = pd.read_csv('data/raw/IMDB Dataset.csv')
    
    # Clean and preprocess text
    df['cleaned_review'] = df['review'].apply(clean_text)
    df['processed_review'] = df['cleaned_review'].apply(preprocess_text)
    
    # Save processed data
    df.to_csv('data/processed/IMDB_processed.csv', index=False)
    print("Preprocessing complete. Processed data saved to data/processed/IMDB_processed.csv")

if __name__ == '__main__':
    main()
