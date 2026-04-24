import re
import os
import numpy as np
from typing import List, Dict, Tuple, Optional
from config.settings import (
    EMOTION_DICT_PATH, STOPWORDS_PATH, MAX_SEQUENCE_LENGTH, DATA_DIR
)

JIEBA_AVAILABLE = False
jieba = None

try:
    import jieba
    JIEBA_AVAILABLE = True
except ImportError:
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


class IsolatedTokenizer:
    def __init__(self):
        self._tokenizer = None
        self._custom_words = set()
        
        if JIEBA_AVAILABLE:
            try:
                from jieba import Tokenizer
                self._tokenizer = Tokenizer()
                print("Isolated jieba tokenizer created successfully (not affected by global state)")
            except Exception as e:
                print(f"Warning: Failed to create isolated tokenizer: {e}")
                print("Falling back to global jieba (may be affected by global state)")
                self._tokenizer = None
    
    def lcut(self, text: str, cut_all: bool = False, HMM: bool = True) -> List[str]:
        if self._tokenizer is not None:
            return self._tokenizer.lcut(text, cut_all=cut_all, HMM=HMM)
        elif JIEBA_AVAILABLE and jieba is not None:
            return jieba.lcut(text, cut_all=cut_all, HMM=HMM)
        else:
            return simple_tokenize(text)
    
    def add_word(self, word: str, freq: Optional[int] = None, tag: Optional[str] = None):
        if self._tokenizer is not None:
            if word and word.strip():
                self._tokenizer.add_word(word, freq=freq, tag=tag)
                self._custom_words.add(word.strip())
    
    def load_userdict(self, dict_path: str):
        if not os.path.exists(dict_path):
            print(f"Warning: User dict file not found: {dict_path}")
            return
        
        if self._tokenizer is not None:
            try:
                self._tokenizer.load_userdict(dict_path)
                print(f"Loaded user dictionary from: {dict_path}")
                
                with open(dict_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            parts = line.split()
                            if parts:
                                self._custom_words.add(parts[0])
            except Exception as e:
                print(f"Warning: Failed to load user dict: {e}")
    
    def get_custom_words(self) -> List[str]:
        return list(self._custom_words)


class TextProcessor:
    def __init__(self, 
                 emotion_dict_path: Optional[str] = None,
                 stopwords_path: Optional[str] = None,
                 user_dict_path: Optional[str] = None,
                 custom_words: Optional[List[str]] = None):
        self.emotion_dict_path = emotion_dict_path or EMOTION_DICT_PATH
        self.stopwords_path = stopwords_path or STOPWORDS_PATH
        
        self.emotion_dict = self._load_emotion_dict()
        self.stopwords = self._load_stopwords()
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_size = 2
        
        self._tokenizer = IsolatedTokenizer()
        
        if user_dict_path:
            self.load_userdict(user_dict_path)
        
        if custom_words:
            for word in custom_words:
                self.add_word(word)
        
        self._add_emotion_words_to_tokenizer()
    
    def _add_emotion_words_to_tokenizer(self):
        for word in self.emotion_dict.keys():
            if word and len(word) > 1:
                self._tokenizer.add_word(word)
    
    def _load_emotion_dict(self) -> Dict[str, float]:
        emotion_dict = {}
        try:
            with open(self.emotion_dict_path, "r", encoding="utf-8") as f:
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
            print(f"Warning: Emotion dictionary not found at {self.emotion_dict_path}")
        return emotion_dict
    
    def _load_stopwords(self) -> set:
        stopwords = set()
        try:
            with open(self.stopwords_path, "r", encoding="utf-8") as f:
                for line in f:
                    word = line.strip()
                    if word:
                        stopwords.add(word)
        except FileNotFoundError:
            print(f"Warning: Stopwords file not found at {self.stopwords_path}")
        return stopwords
    
    def load_userdict(self, dict_path: str):
        self._tokenizer.load_userdict(dict_path)
    
    def add_word(self, word: str, freq: Optional[int] = None):
        if word and word.strip():
            self._tokenizer.add_word(word.strip(), freq=freq)
    
    def clean_text(self, text: str) -> str:
        if text is None:
            return ""
        text = str(text)
        text = re.sub(r"http\S+", "", text)
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"#\w+", "", text)
        text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()
    
    def tokenize(self, text: str, cut_all: bool = False, HMM: bool = True) -> List[str]:
        if text is None:
            return []
        
        words = self._tokenizer.lcut(text, cut_all=cut_all, HMM=HMM)
        words = [w for w in words if w not in self.stopwords and w.strip()]
        return words
    
    def calculate_emotion_score(self, words: List[str]) -> float:
        if not words:
            return 0.0
        
        score = 0.0
        word_count = 0
        
        max_match_len = 4
        i = 0
        while i < len(words):
            matched = False
            for n in range(min(max_match_len, len(words) - i), 0, -1):
                phrase = "".join(words[i:i+n])
                if phrase in self.emotion_dict:
                    score += self.emotion_dict[phrase]
                    word_count += 1
                    i += n
                    matched = True
                    break
            
            if not matched:
                word = words[i]
                if word in self.emotion_dict:
                    score += self.emotion_dict[word]
                    word_count += 1
                i += 1
        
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
    
    def get_tokenizer_info(self) -> Dict:
        return {
            "jieba_available": JIEBA_AVAILABLE,
            "using_isolated_tokenizer": self._tokenizer._tokenizer is not None,
            "custom_words_count": len(self._tokenizer.get_custom_words()),
            "custom_words": self._tokenizer.get_custom_words()[:20]
        }
