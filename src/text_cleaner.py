import re


class TextCleaner:
    def __init__(self):
        self.stop_words = {
            "the",
            "is",
            "was",
            "are",
            "were",
            "a",
            "an",
            "i",
            "you",
            "it",
            "that",
            "so",
            "he",
            "she",
            "with",
            "and",
            "of",
            "to",
            "in",
            "for",
            "on",
            "at",
            "by",
            "this",
            "my",
            "we",
            "they",
            "had",
            "have",
            "has",
            "be",
            "been",
        }

    def tokenize(self, text):
        cleaned = text.lower().replace("'", "")
        cleaned = re.sub(r"[^\w\s]|_", " ", cleaned)
        words = cleaned.split()

        tokens = []
        for word in words:
            if word not in self.stop_words:
                tokens.append(word)

        return tokens
