import csv
import json
import os
import random
from NaiveBayesClassifer import NaiveBayesClassifier


REVIEWS_FILE = "reviews.csv"
MODEL_FILE = "model.json"
VALID_LABELS = {"positive", "negative"}


class Evaluator:
    def accuracy(self, y_true, y_pred):
        if not y_true:
            return 0.0

        correct = 0
        for actual, predicted in zip(y_true, y_pred):
            if actual == predicted:
                correct += 1

        return correct / len(y_true)

    def confusion_matrix(self, y_true, y_pred):
        tp = 0
        fn = 0
        fp = 0
        tn = 0

        for actual, predicted in zip(y_true, y_pred):
            if actual == "positive" and predicted == "positive":
                tp += 1
            elif actual == "positive" and predicted == "negative":
                fn += 1
            elif actual == "negative" and predicted == "positive":
                fp += 1
            else:
                tn += 1

        return {
            "true_positive": tp,
            "false_negative": fn,
            "false_positive": fp,
            "true_negative": tn,
        }

    def print_report(self, y_true, y_pred):
        acc = self.accuracy(y_true, y_pred)
        matrix = self.confusion_matrix(y_true, y_pred)

        print(f"Test accuracy: {acc * 100:.1f}%")
        print("Confusion Matrix:")
        print("                  Predicted POS   Predicted NEG")
        print(f"Actual POS            {matrix['true_positive']:<14} {matrix['false_negative']}")
        print(f"Actual NEG            {matrix['false_positive']:<14} {matrix['true_negative']}")
        return acc


def load_reviews(csv_path):
    texts = []
    labels = []
    skipped_rows = 0

    with open(csv_path, "r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        if header is None:
            return texts, labels, skipped_rows

        for row in reader:
            if len(row) != 2:
                skipped_rows += 1
                continue

            text = row[0].strip()
            label = row[1].strip().lower()

            if not text or label not in VALID_LABELS:
                skipped_rows += 1
                continue

            texts.append(text)
            labels.append(label)

    return texts, labels, skipped_rows


def train_test_split(texts, labels, test_ratio=0.2, seed=42):
    paired = list(zip(texts, labels))
    rng = random.Random(seed)
    rng.shuffle(paired)

    split_index = int(len(paired) * (1 - test_ratio))
    train_pairs = paired[:split_index]
    test_pairs = paired[split_index:]

    train_texts = []
    train_labels = []
    for text, label in train_pairs:
        train_texts.append(text)
        train_labels.append(label)

    test_texts = []
    test_labels = []
    for text, label in test_pairs:
        test_texts.append(text)
        test_labels.append(label)

    return train_texts, test_texts, train_labels, test_labels


def evaluate_model(classifier, test_texts, test_labels):
    predictions = []
    for text in test_texts:
        predictions.append(classifier.predict(text))

    evaluator = Evaluator()
    return evaluator.print_report(test_labels, predictions)


def train_and_evaluate(csv_path, model_path):
    texts, labels, skipped_rows = load_reviews(csv_path)
    if skipped_rows > 0:
        print(f"Skipped {skipped_rows} invalid row(s) from {csv_path}.")

    if not texts:
        raise ValueError(f"No valid reviews found in {csv_path}.")

    train_texts, test_texts, train_labels, test_labels = train_test_split(texts, labels)

    classifier = NaiveBayesClassifier()
    classifier.train(train_texts, train_labels)

    total_trained = classifier.pos_review_count + classifier.neg_review_count
    print(f"Trained on {total_trained} reviews | Vocabulary: {len(classifier.vocabulary)} words")

    if test_texts:
        classifier.test_accuracy = evaluate_model(classifier, test_texts, test_labels)

    classifier.save(model_path)
    print(f"Model saved to {model_path}.")
    return classifier


def load_or_train_model(csv_path, model_path):
    if os.path.exists(model_path):
        try:
            classifier = NaiveBayesClassifier.load(model_path)
            if classifier.test_accuracy is None:
                texts, labels, _ = load_reviews(csv_path)
                _, test_texts, _, test_labels = train_test_split(texts, labels)
                if test_texts:
                    predictions = []
                    for text in test_texts:
                        predictions.append(classifier.predict(text))
                    evaluator = Evaluator()
                    classifier.test_accuracy = evaluator.accuracy(test_labels, predictions)
                    classifier.save(model_path)

            total_trained = classifier.pos_review_count + classifier.neg_review_count
            accuracy_text = (
                f" | Test accuracy: {classifier.test_accuracy * 100:.1f}%"
                if classifier.test_accuracy is not None
                else ""
            )
            print(
                f"Loaded saved model from {model_path} "
                f"(Trained on {total_trained} reviews | Vocabulary: {len(classifier.vocabulary)} words{accuracy_text})"
            )
            return classifier
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            print(f"Could not read {model_path}. Retraining model from {csv_path}...")

    return train_and_evaluate(csv_path, model_path)


def predict_review(classifier):
    review = input("Enter a review: ").strip()
    if not review:
        print("Please enter a non-empty review.")
        return

    label, confidence, top_words = classifier.predict_with_details(review)
    print(f"Prediction: {label.upper()} (confidence {confidence:.0f}%)")
    if top_words:
        print(f"Top words: {', '.join(top_words)}")
    else:
        print("Top words: none")
    if classifier.test_accuracy is not None:
        print(f"Test accuracy: {classifier.test_accuracy * 100:.1f}%")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, REVIEWS_FILE)
    model_path = os.path.join(base_dir, MODEL_FILE)

    classifier = load_or_train_model(csv_path, model_path)

    while True:
        print("\n--- Review Sentiment Classifier ---")
        print("1. Predict sentiment for a review")
        print("2. Retrain and evaluate model")
        print("3. Exit")

        choice = input("Choose an option (1-3): ").strip()

        if choice == "1":
            predict_review(classifier)
        elif choice == "2":
            classifier = train_and_evaluate(csv_path, model_path)
        elif choice == "3":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")


if __name__ == "__main__":
    main()
