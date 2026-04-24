from config.settings import *
from preprocessing.text_processor import TextProcessor
from data_processing.stream_processor import DanmakuStreamProcessor
from data_processing.batch_processor import BatchProcessor
from visualization.visualizer import EmotionVisualizer

try:
    from models.lstm_model import LSTMSentimentModel
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

__version__ = "1.0.0"
