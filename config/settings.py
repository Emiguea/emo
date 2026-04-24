import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models", "saved")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

EMOTION_DICT_PATH = os.path.join(DATA_DIR, "emotion_dict", "BosonNLP_sentiment_score.txt")
STOPWORDS_PATH = os.path.join(DATA_DIR, "stopwords", "hit_stopwords.txt")

MAX_SEQUENCE_LENGTH = 100
EMBEDDING_DIM = 100
HIDDEN_UNITS = 128
DROPOUT_RATE = 0.2
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 10

REAL_TIME_BUFFER_SIZE = 100
EMOTION_CLASSES = ["positive", "neutral", "negative"]

BERT_CONFIG = {
    "default_model": "hfl/chinese-roberta-wwm-ext",
    "sentiment_models": [
        "hfl/chinese-roberta-wwm-ext-sentiment",
        "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment",
        "uer/roberta-base-finetuned-jd-binary-chinese",
    ],
    "max_length": 512,
    "device": None,
}

INTENSITY_CONFIG = {
    "positive_min": 50.0,
    "positive_max": 100.0,
    "neutral_min": 40.0,
    "neutral_max": 60.0,
    "negative_min": 0.0,
    "negative_max": 50.0,
}

VISUALIZATION = {
    "figure_size": (12, 8),
    "dpi": 100,
    "heatmap_gradient": "RdYlGn_r",
    "line_colors": {
        "positive": "#2ecc71",
        "neutral": "#95a5a6",
        "negative": "#e74c3c"
    }
}

for directory in [DATA_DIR, MODEL_DIR, OUTPUT_DIR]:
    os.makedirs(directory, exist_ok=True)
