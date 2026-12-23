# Sentiment Classifier

A Python command-line application that classifies text reviews as **positive** or **negative** using a **Naive Bayes** classifier implemented from scratch with the Python standard library.

## Features

- **Text Preprocessing (`src/text_cleaner.py`)**: Lowercases text, removes apostrophes and punctuation, tokenizes into words, and filters out common stop words via `TextCleaner`.
- **Naive Bayes Classifier (`src/NaiveBayesClassifer.py`)**:
  - Trains word frequency distributions for `positive` and `negative` classes.
  - Uses Laplace (add-1) smoothing and log-probabilities to prevent underflow.
  - Computes normalized confidence percentages and identifies the top contributing words for each prediction (`predict_with_details`).
  - Supports saving and loading trained models in JSON format (`save` / `load`).
- **Evaluation (`src/main.py`)**: Splits the dataset into 80% training and 20% test sets (`seed=42`) and reports test accuracy alongside a confusion matrix via `Evaluator`.
- **Interactive CLI (`src/main.py`)**: Automatically loads a saved model (or trains one if missing) and provides a menu to predict sentiment on new reviews or retrain the model.

## Project Structure

```text
sentiment_classifier/
├── src/
│   ├── __init__.py
│   ├── main.py                  # CLI entry point, data loading, splitting, and evaluation
│   ├── NaiveBayesClassifer.py   # NaiveBayesClassifier implementation & JSON persistence
│   ├── text_cleaner.py          # TextCleaner tokenizer and stop-word filter
│   ├── reviews.csv              # Labeled dataset of reviews (text, label)
│   └── model.json               # Saved model parameters and test accuracy
├── .gitignore
└── README.md
```

## Requirements

- Python 3.x (no third-party packages required; uses only the standard library).

## Usage

Run the application from the project root:

```bash
python3 src/main.py
```

If using the local virtual environment:

```bash
.venv/bin/python src/main.py
```

### Menu Options

1. **Predict sentiment for a review** — Enter a review to see the predicted label (`POSITIVE` / `NEGATIVE`), confidence percentage, top influential words, and the model's test accuracy.
2. **Retrain and evaluate model** — Reloads `src/reviews.csv`, retrains the classifier, prints the test accuracy and confusion matrix, and saves the updated model to `src/model.json`.
3. **Exit** — Exits the program.
