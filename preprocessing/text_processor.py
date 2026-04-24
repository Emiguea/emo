import re
import numpy as np
from typing import List, Dict, Tuple, Optional
from config.settings import EMOTION_DICT_PATH, STOPWORDS_PATH, MAX_SEQUENCE_LENGTH

try:
    import jieba
    JIEBA_AVAILABLE = True
except ImportError:
    JIEBA_AVAILABLE = False
    print("Warning: jieba not found. Using simple character-based tokenization instead.")


def simple_tokenize(text: str) -> List[str]:
    tokens = []
    i = 0
    while i < len(text):
        if '\u4e00' <= text[i] <= '\u9fff':
            tokens.append(text[i])
            i += 1
        elif text[i].isalnum():
            j = i
            while j < len(text) and (text[j].isalnum() or text[j] == '_'):
                j += 1
            tokens.append(text[i:j])
            i = j
        else:
            i += 1
    return tokens


class TextProcessor:
    def __init__(self):
        self.emotion_dict = self._load_emotion_dict()
        self.stopwords = self._load_stopwords()
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_size = 2

    def _load_emotion_dict(self) -> Dict[str, float]:
        emotion_dict = {}
        try:
            with open(EMOTION_DICT_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 2:
                            word = parts[0]
                            try:
                                score = float(parts[1])
                                emotion_dict[word] = score
                            except ValueError:
                                continue
        except FileNotFoundError:
            print(f"Warning: Emotion dictionary not found at {EMOTION_DICT_PATH}")
        return emotion_dict

    def _load_stopwords(self) -> set:
        stopwords = set()
        try:
            with open(STOPWORDS_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    word = line.strip()
                    if word:
                        stopwords.add(word)
        except FileNotFoundError:
            print(f"Warning: Stopwords file not found at {STOPWORDS_PATH}")
        return stopwords

    def clean_text(self, text: str) -> str:
        text = re.sub(r"http\S+", "", text)
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"#\w+", "", text)
        text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def tokenize(self, text: str) -> List[str]:
        if JIEBA_AVAILABLE:
            words = jieba.lcut(text)
        else:
            words = simple_tokenize(text)
        words = [w for w in words if w not in self.stopwords and w.strip()]
        return words

    def calculate_emotion_score(self, words: List[str]) -> float:
        score = 0.0
        word_count = 0
        for word in words:
            if word in self.emotion_dict:
                score += self.emotion_dict[word]
                word_count += 1
        return score / max(word_count, 1) if word_count > 0 else 0.0

    def classify_emotion(self, score: float) -> str:
        if score > 0.2:
            return "positive"
        elif score < -0.2:
            return "negative"
        else:
            return "neutral"

    def build_vocab(self, texts: List[str]) -> None:
        for text in texts:
            words = self.tokenize(self.clean_text(text))
            for word in words:
                if word not in self.word2idx:
                    self.word2idx[word] = self.vocab_size
                    self.idx2word[self.vocab_size] = word
                    self.vocab_size += 1

    def texts_to_sequences(self, texts: List[str]) -> List[List[int]]:
        sequences = []
        for text in texts:
            words = self.tokenize(self.clean_text(text))
            seq = [self.word2idx.get(w, self.word2idx["<UNK>"]) for w in words]
            sequences.append(seq)
        return sequences

    def pad_sequences(self, sequences: List[List[int]], maxlen: int = None) -> np.ndarray:
        maxlen = maxlen or MAX_SEQUENCE_LENGTH
        padded = np.zeros((len(sequences), maxlen), dtype=np.int32)
        for i, seq in enumerate(sequences):
            if len(seq) > maxlen:
                padded[i] = seq[:maxlen]
            else:
                padded[i, :len(seq)] = seq
        return padded

    def process_single(self, text: str) -> Dict:
        cleaned_text = self.clean_text(text)
        words = self.tokenize(cleaned_text)
        emotion_score = self.calculate_emotion_score(words)
        emotion_class = self.classify_emotion(emotion_score)
        sequence = self.texts_to_sequences([text])[0]
        
        return {
            "original_text": text,
            "cleaned_text": cleaned_text,
            "tokens": words,
            "emotion_score": emotion_score,
            "emotion_class": emotion_class,
            "sequence": sequence
        }

    def process_batch(self, texts: List[str]) -> List[Dict]:
        results = []
        for text in texts:
            results.append(self.process_single(text))
        return results

    def prepare_model_input(self, texts: List[str], maxlen: int = None) -> np.ndarray:
        sequences = self.texts_to_sequences(texts)
        return self.pad_sequences(sequences, maxlen)
