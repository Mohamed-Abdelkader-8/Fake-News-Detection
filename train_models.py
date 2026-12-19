"""Train and save the seven models using the workflow in project NLP(1).ipynb."""
from pathlib import Path
import json, re, string, pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import joblib

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'models'
OUT.mkdir(exist_ok=True)

# Download the same NLTK resources used in the notebook.
for resource in ('punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4'):
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def clean_tokens(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\d+', '', text)
    tokens = word_tokenize(text)
    sw = set(stopwords.words('english')) - {'not', 'no', 'nor'}
    tokens = [w for w in tokens if w not in sw]
    lem = WordNetLemmatizer()
    return ' '.join(lem.lemmatize(w) for w in tokens)


def main():
    true_path, fake_path = ROOT / 'True.csv', ROOT / 'Fake.csv'
    if not true_path.exists() or not fake_path.exists():
        raise FileNotFoundError('Put True.csv and Fake.csv in the same folder as train_models.py and app.py.')
    true = pd.read_csv(true_path)
    fake = pd.read_csv(fake_path)
    true['label'] = 1
    fake['label'] = 0
    df = pd.concat([fake, true], axis=0).sample(frac=1, random_state=42).reset_index(drop=True)
    df.drop_duplicates(inplace=True)
    df['content'] = df['title'].fillna('').astype(str) + ' ' + df['text'].fillna('').astype(str)
    X, Y = df['content'], df['label']  # Notebook used Y; this fixes its y/Y typo.
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42, stratify=Y
    )

    print('Preprocessing text for TF-IDF models...')
    X_train_clean = X_train.apply(clean_tokens)
    X_test_clean = X_test.apply(clean_tokens)
    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train_clean)
    X_test_tfidf = tfidf.transform(X_test_clean)
    joblib.dump(tfidf, OUT / 'tfidf.pkl')

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Naive Bayes': MultinomialNB(),
        'SVM': LinearSVC(),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    }
    metrics = {}
    for name, model in models.items():
        print(f'Training {name}...')
        model.fit(X_train_tfidf, y_train)
        pred = model.predict(X_test_tfidf)
        slug = name.lower().replace(' ', '_')
        joblib.dump(model, OUT / f'{slug}.pkl')
        p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average='weighted', zero_division=0)
        metrics[name] = {
            'accuracy': float(accuracy_score(y_test, pred)),
            'precision': float(p), 'recall': float(r), 'f1': float(f1),
            'confusion_matrix': confusion_matrix(y_test, pred).tolist(),
            'classification_report': classification_report(y_test, pred, output_dict=True, zero_division=0),
        }

    # Match the notebook's DL path: lowercase split text -> Keras Tokenizer -> pad to 500.
    print('Preparing tokenizer and padded sequences for ANN/RNN/LSTM...')
    import tensorflow as tf
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, Dense, Dropout, SimpleRNN, LSTM, GlobalMaxPooling1D

    X_train_lower = X_train.astype(str).str.lower()
    X_test_lower = X_test.astype(str).str.lower()
    max_words, max_len = 20000, 500
    tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
    tokenizer.fit_on_texts(X_train_lower)
    train_seq = tokenizer.texts_to_sequences(X_train_lower)
    test_seq = tokenizer.texts_to_sequences(X_test_lower)
    X_train_pad = pad_sequences(train_seq, maxlen=max_len, padding='post', truncating='post')
    X_test_pad = pad_sequences(test_seq, maxlen=max_len, padding='post', truncating='post')
    with open(OUT / 'tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    joblib.dump({'max_words': max_words, 'max_len': max_len}, OUT / 'dl_config.pkl')

    dl_models = {
        'ANN': Sequential([Embedding(max_words, 128), GlobalMaxPooling1D(), Dense(64, activation='relu'), Dropout(0.3), Dense(1, activation='sigmoid')]),
        'RNN': Sequential([Embedding(max_words, 128), SimpleRNN(64), Dropout(0.3), Dense(1, activation='sigmoid')]),
        'LSTM': Sequential([Embedding(max_words, 128), LSTM(64), Dense(1, activation='sigmoid')]),
    }
    for name, model in dl_models.items():
        print(f'Training {name} (5 epochs; this may take a while)...')
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        model.fit(X_train_pad, y_train, epochs=5, batch_size=64, validation_split=0.2, verbose=1)
        pred = (model.predict(X_test_pad, verbose=0) > 0.5).astype(int).ravel()
        model.save(OUT / f'{name.lower()}.keras')
        p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average='weighted', zero_division=0)
        metrics[name] = {
            'accuracy': float(accuracy_score(y_test, pred)),
            'precision': float(p), 'recall': float(r), 'f1': float(f1),
            'confusion_matrix': confusion_matrix(y_test, pred).tolist(),
            'classification_report': classification_report(y_test, pred, output_dict=True, zero_division=0),
        }

    with open(OUT / 'metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    print('\nFinished. Models and evaluation results saved in the models/ folder.')
    for name, values in metrics.items():
        print(f"{name}: accuracy={values['accuracy']:.4%}")

if __name__ == '__main__':
    main()
