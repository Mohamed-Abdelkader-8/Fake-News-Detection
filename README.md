# Fake News Detection

An NLP project that classifies news text as **Fake News** or **Real News** using traditional Machine Learning and Deep Learning models. The repository includes a Streamlit application, a training script, the notebook, saved model artifacts, and evaluation results.

> **Important:** This is a text-pattern classifier trained on a particular dataset. It does not independently verify facts, publishers, or sources, so its output should not be treated as proof that a story is true or false.

## Models

### Traditional Machine Learning
- Logistic Regression
- Naive Bayes
- Support Vector Machine (LinearSVC)
- Random Forest

### Deep Learning
- Artificial Neural Network (ANN)
- Simple Recurrent Neural Network (RNN)
- Long Short-Term Memory (LSTM)

## Test-set results

Results below are taken from the saved `models/metrics.json` file. They are based on the held-out test split used by the training script.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| ANN | 99.85% | 99.85% | 99.85% | 99.85% |
| Random Forest | 99.75% | 99.75% | 99.75% | 99.75% |
| SVM | 99.60% | 99.60% | 99.60% | 99.60% |
| Logistic Regression | 99.00% | 99.01% | 99.00% | 99.00% |
| LSTM | 98.81% | 98.82% | 98.81% | 98.81% |
| Naive Bayes | 94.94% | 94.94% | 94.94% | 94.94% |
| RNN | 52.23% | 56.43% | 52.23% | 47.33% |

ANN achieved the highest accuracy in the saved evaluation. The RNN result is substantially weaker than the other models and should be discussed as a limitation rather than hidden.

## Project structure

```text
Fake-News-Detection/
├── app.py                 # Streamlit user interface
├── train_models.py        # Preprocessing, training, and evaluation
├── project NLP.ipynb      # Exploratory analysis and experiments
├── requirements.txt
└── models/
    ├── *.pkl              # Classical ML models and preprocessing assets
    ├── *.keras            # ANN, RNN, and LSTM models
    └── metrics.json       # Evaluation metrics and confusion matrices
```

## Setup

Tested on Python 3.12.

1. Clone the repository:

   ```bash
   git clone https://github.com/Mohamed-Abdelkader-8/Fake-News-Detection.git
   cd Fake-News-Detection
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the application:

   ```bash
   streamlit run app.py
   ```

## Retraining the models

The raw `True.csv` and `Fake.csv` datasets are intentionally not stored in this GitHub-ready package because they are large files. To retrain, obtain the same dataset used for the project and place these files in the repository root:

```text
True.csv
Fake.csv
```

Then run:

```bash
python train_models.py
```

The script creates/updates the files in `models/` and writes the evaluation metrics to `models/metrics.json`.

## Notes

- The Streamlit app loads the saved model files from the `models/` directory.
- The Deep Learning models require TensorFlow. If TensorFlow cannot be installed in the current environment, the app may still load the classical ML models, but ANN/RNN/LSTM predictions will not be available.
- The model files are relatively large. Keep them in the repository if you want the app to run immediately after cloning; alternatively, use Git LFS or external model hosting if repository size becomes a concern.
- `project NLP.ipynb` contains the notebook-based work; `train_models.py` provides a reproducible training entry point.

## Run locally

```bash
streamlit run app.py
```
## 📸 Application Screenshots

### 1. Model Comparison
Compare the performance of different Machine Learning and Deep Learning models.

![Model Comparison](screenshots/model-comparison.png)

### 2. Model Evaluation
Evaluate model performance using Accuracy, Precision, Recall, F1-score, and Confusion Matrix.

![Model Evaluation](screenshots/model-evaluation.png)

### 3. News Prediction
Test the application by entering news text and getting a prediction of whether the news is Real or Fake.

![News Prediction](screenshots/news-prediction.png)