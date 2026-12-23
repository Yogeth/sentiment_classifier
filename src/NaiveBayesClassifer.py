import json
import math
from text_cleaner import TextCleaner


def get_impact_score(item):
    return item[1]


class NaiveBayesClassifier:
    def __init__(self, cleaner=None):
        self.cleaner = cleaner or TextCleaner()
        self.pos = {}
        self.neg = {}
        self.vocabulary = set()
        self.pos_review_count = 0
        self.neg_review_count = 0
        self.total_pos_words = 0
        self.total_neg_words = 0
        self.p_of_pos = 0.0
        self.p_of_neg = 0.0
        self.test_accuracy = None

    def train(self, texts, labels):
        self.pos = {}
        self.neg = {}
        self.pos_review_count = 0
        self.neg_review_count = 0

        for text, label in zip(texts, labels):
            words = self.cleaner.tokenize(text)
            if label == "positive":
                self.pos_review_count += 1
                word_counts = self.pos
            else:
                self.neg_review_count += 1
                word_counts = self.neg

            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1

        self.vocabulary = set(self.pos) | set(self.neg)
        self.total_pos_words = sum(self.pos.values())
        self.total_neg_words = sum(self.neg.values())

        total_reviews = len(texts)
        self.p_of_pos = self.pos_review_count / total_reviews
        self.p_of_neg = self.neg_review_count / total_reviews

    def calculate_likelihood(self, word, label):
        if label == "positive":
            word_count = self.pos.get(word, 0)
            total_words = self.total_pos_words
        else:
            word_count = self.neg.get(word, 0)
            total_words = self.total_neg_words

        return (word_count + 1) / (total_words + len(self.vocabulary))

    def predict_with_details(self, text, top_n=3):
        words = self.cleaner.tokenize(text)

        pos_score = math.log(self.p_of_pos)
        neg_score = math.log(self.p_of_neg)

        for word in words:
            pos_score += math.log(self.calculate_likelihood(word, "positive"))
            neg_score += math.log(self.calculate_likelihood(word, "negative"))

        max_score = max(pos_score, neg_score)
        pos_exp = math.exp(pos_score - max_score)
        neg_exp = math.exp(neg_score - max_score)
        total_exp = pos_exp + neg_exp

        if pos_score >= neg_score:
            predicted_label = "positive"
            confidence = (pos_exp / total_exp) * 100
        else:
            predicted_label = "negative"
            confidence = (neg_exp / total_exp) * 100

        word_impacts = []
        for word in dict.fromkeys(words):
            pos_log = math.log(self.calculate_likelihood(word, "positive"))
            neg_log = math.log(self.calculate_likelihood(word, "negative"))

            if predicted_label == "positive":
                impact = pos_log - neg_log
            else:
                impact = neg_log - pos_log

            if impact > 0:
                word_impacts.append((word, impact))

        word_impacts.sort(key=get_impact_score, reverse=True)
        top_words = []
        for word, _ in word_impacts[:top_n]:
            top_words.append(word)

        return predicted_label, confidence, top_words

    def predict(self, text):
        predicted_label, _, _ = self.predict_with_details(text)
        return predicted_label

    def save(self, path):
        data = {
            "pos": self.pos,
            "neg": self.neg,
            "vocabulary": sorted(self.vocabulary),
            "pos_review_count": self.pos_review_count,
            "neg_review_count": self.neg_review_count,
            "total_pos_words": self.total_pos_words,
            "total_neg_words": self.total_neg_words,
            "p_of_pos": self.p_of_pos,
            "p_of_neg": self.p_of_neg,
            "test_accuracy": self.test_accuracy,
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        model = cls()
        model.pos = data["pos"]
        model.neg = data["neg"]
        model.vocabulary = set(data["vocabulary"])
        model.pos_review_count = data["pos_review_count"]
        model.neg_review_count = data["neg_review_count"]
        model.total_pos_words = data["total_pos_words"]
        model.total_neg_words = data["total_neg_words"]
        model.p_of_pos = data["p_of_pos"]
        model.p_of_neg = data["p_of_neg"]
        model.test_accuracy = data.get("test_accuracy")
        return model
