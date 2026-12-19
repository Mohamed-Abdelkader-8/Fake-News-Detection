from pathlib import Path
import json, pickle, re, string
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'models'
LABELS = {0: 'Fake News', 1: 'Real News'}
ML_NAMES = ['Logistic Regression', 'Naive Bayes', 'SVM', 'Random Forest']
DL_NAMES = ['ANN', 'RNN', 'LSTM']

st.set_page_config(page_title='Fake News Detection', page_icon='📰', layout='wide')

@st.cache_resource
def load_assets():
    required = [MODEL_DIR / 'tfidf.pkl', MODEL_DIR / 'tokenizer.pkl', MODEL_DIR / 'metrics.json']
    if not all(p.exists() for p in required):
        return None
    tfidf = joblib.load(MODEL_DIR / 'tfidf.pkl')
    with open(MODEL_DIR / 'tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    with open(MODEL_DIR / 'metrics.json', encoding='utf-8') as f:
        metrics = json.load(f)
    ml = {}
    for name in ML_NAMES:
        path = MODEL_DIR / f"{name.lower().replace(' ', '_')}.pkl"
        if path.exists(): ml[name] = joblib.load(path)
    dl = {}
    try:
        import tensorflow as tf
        for name in DL_NAMES:
            path = MODEL_DIR / f'{name.lower()}.keras'
            if path.exists(): dl[name] = tf.keras.models.load_model(path)
    except Exception:
        pass
    cfg_path = MODEL_DIR / 'dl_config.pkl'
    cfg = joblib.load(cfg_path) if cfg_path.exists() else {'max_len': 500}
    return tfidf, tokenizer, metrics, ml, dl, cfg


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\d+', '', text)
    try:
        sw = set(stopwords.words('english')) - {'not', 'no', 'nor'}
    except LookupError:
        for resource in ('stopwords', 'punkt', 'punkt_tab', 'wordnet', 'omw-1.4'):
            nltk.download(resource, quiet=True)
        sw = set(stopwords.words('english')) - {'not', 'no', 'nor'}
    tokens = [w for w in word_tokenize(text) if w not in sw]
    lemmatizer = WordNetLemmatizer()
    return ' '.join(lemmatizer.lemmatize(w) for w in tokens)


def predict_one(text, name, assets):
    tfidf, tokenizer, _, ml, dl, cfg = assets
    if name in ml:
        vector = tfidf.transform([clean_text(text)])
        pred = int(ml[name].predict(vector)[0])
        return pred, None
    if name in dl:
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        seq = tokenizer.texts_to_sequences([str(text).lower()])
        padded = pad_sequences(seq, maxlen=int(cfg['max_len']), padding='post', truncating='post')
        probability = float(dl[name].predict(padded, verbose=0)[0][0])
        return int(probability > 0.5), probability
    raise RuntimeError(f'Model {name} was not found. Run train_models.py first.')

st.sidebar.title('📰 Fake News Detection')
page = st.sidebar.radio('Navigation', ['Home', 'News Prediction', 'Model Comparison', 'Model Evaluation'])
assets = load_assets()

if assets is None:
    st.title('Fake News Detection')
    st.warning('Model files are not ready yet. Run `python train_models.py` in the project terminal, then refresh this page.')
    st.stop()

tfidf, tokenizer, metrics, ml_models, dl_models, config = assets
available = list(ml_models) + list(dl_models)

if page == 'Home':
    st.title('📰 Fake News Detection')
    st.write('An NLP project that classifies news text as Fake or Real using traditional Machine Learning and Deep Learning models.')
    a, b, c = st.columns(3)
    a.metric('Available models', len(available))
    b.metric('ML models', len(ml_models))
    c.metric('Deep Learning models', len(dl_models))
    st.subheader('Models included')
    st.write(', '.join(available))
    st.info('The model predicts patterns learned from the dataset; it does not independently verify a news story or its source.')

elif page == 'News Prediction':
    st.title('🔎 News Prediction')
    model_name = st.selectbox('Choose a model', available)
    news = st.text_area('Paste the news title and/or article text', height=220, placeholder='Write or paste the news here...')
    if st.button('Analyze News', type='primary'):
        if len(news.strip()) < 20:
            st.warning('Please enter a longer news text (at least 20 characters).')
        else:
            try:
                pred, probability = predict_one(news, model_name, assets)
                if pred == 0: st.error('Prediction: Fake News')
                else: st.success('Prediction: Real News')
                if probability is not None:
                    st.caption(f'Model output for class Real: {probability:.2%} (not a calibrated confidence score).')
                st.caption(f'Model used: {model_name}')
            except Exception as e:
                st.error(f'Prediction failed: {e}')

elif page == 'Model Comparison':
    st.title('📊 Model Comparison')
    rows = [{'Model': name, **{k: metrics[name][k] for k in ['accuracy', 'precision', 'recall', 'f1']}} for name in metrics]
    table = pd.DataFrame(rows).sort_values('accuracy', ascending=False)
    st.dataframe(table.style.format({k: '{:.2%}' for k in ['accuracy', 'precision', 'recall', 'f1']}), use_container_width=True)
    st.bar_chart(table.set_index('Model')['accuracy'])
    st.caption('Metrics are calculated by train_models.py on its held-out test split, not hard-coded notebook figures.')

elif page == 'Model Evaluation':
    st.title('📈 Model Evaluation')
    name = st.selectbox('Select model', list(metrics.keys()))
    result = metrics[name]
    cols = st.columns(4)
    for col, key in zip(cols, ['accuracy', 'precision', 'recall', 'f1']):
        col.metric(key.title(), f"{result[key]:.2%}")
    st.subheader('Confusion Matrix')
    fig, ax = plt.subplots()
    cm = np.array(result['confusion_matrix'])
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Fake', 'Real']).plot(ax=ax, cmap='Blues', colorbar=False)
    st.pyplot(fig)
    plt.close(fig)
    st.subheader('Classification Report')
    report = result['classification_report']
    st.dataframe(pd.DataFrame(report).T, use_container_width=True)
