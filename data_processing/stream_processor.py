import time
import threading
from typing import Dict, List, Callable, Optional
from collections import deque
from datetime import datetime
from config.settings import REAL_TIME_BUFFER_SIZE, EMOTION_CLASSES
from preprocessing.text_processor import TextProcessor


class DanmakuStreamProcessor:
    def __init__(self, text_processor: TextProcessor, 
                 sentiment_model=None,
                 buffer_size: int = None):
        self.text_processor = text_processor
        self.sentiment_model = sentiment_model
        self.buffer_size = buffer_size or REAL_TIME_BUFFER_SIZE
        self.danmaku_buffer = deque(maxlen=self.buffer_size)
        self.analysis_history = deque(maxlen=self.buffer_size * 10)
        self.is_running = False
        self.callbacks: List[Callable] = []
        self.stats = {
            "total_processed": 0,
            "emotion_counts": {cls: 0 for cls in EMOTION_CLASSES},
            "average_score": 0.0,
            "scores_history": []
        }

    def add_callback(self, callback: Callable):
        self.callbacks.append(callback)

    def remove_callback(self, callback: Callable):
        if callback in self.callbacks:
            self.callbacks.remove(callback)

    def process_danmaku(self, danmaku_text: str, 
                         timestamp: Optional[float] = None,
                         user_id: Optional[str] = None) -> Dict:
        timestamp = timestamp or time.time()
        dt = datetime.fromtimestamp(timestamp)
        
        processed = self.text_processor.process_single(danmaku_text)
        
        model_prediction = None
        if self.sentiment_model:
            try:
                X = self.text_processor.prepare_model_input([danmaku_text])
                model_prediction = self.sentiment_model.predict_single(X)
            except Exception as e:
                print(f"Model prediction error: {e}")
        
        result = {
            "id": self.stats["total_processed"],
            "text": danmaku_text,
            "timestamp": timestamp,
            "datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "user_id": user_id,
            "processed": processed,
            "model_prediction": model_prediction,
            "final_emotion": model_prediction["emotion_class"] if model_prediction else processed["emotion_class"]
        }
        
        self.danmaku_buffer.append(result)
        self.analysis_history.append(result)
        
        self._update_stats(result)
        self._notify_callbacks(result)
        
        return result

    def _update_stats(self, result: Dict):
        self.stats["total_processed"] += 1
        emotion = result["final_emotion"]
        self.stats["emotion_counts"][emotion] += 1
        
        score = result["processed"]["emotion_score"]
        self.stats["scores_history"].append(score)
        
        if len(self.stats["scores_history"]) > self.buffer_size * 10:
            self.stats["scores_history"] = self.stats["scores_history"][-self.buffer_size * 5:]
        
        self.stats["average_score"] = sum(self.stats["scores_history"]) / len(self.stats["scores_history"])

    def _notify_callbacks(self, result: Dict):
        for callback in self.callbacks:
            try:
                callback(result)
            except Exception as e:
                print(f"Callback error: {e}")

    def get_buffer_data(self) -> List[Dict]:
        return list(self.danmaku_buffer)

    def get_recent_emotions(self, n: int = 100) -> List[Dict]:
        history = list(self.analysis_history)
        return history[-n:] if n > 0 else []

    def get_emotion_distribution(self) -> Dict[str, float]:
        total = self.stats["total_processed"]
        if total == 0:
            return {cls: 0.0 for cls in EMOTION_CLASSES}
        
        return {
            cls: count / total 
            for cls, count in self.stats["emotion_counts"].items()
        }

    def get_sentiment_series(self, window_size: int = 50) -> List[Dict]:
        history = list(self.analysis_history)
        if not history:
            return []
        
        series = []
        for i in range(0, len(history), window_size // 2):
            window = history[i:i + window_size]
            if not window:
                continue
            
            pos_count = sum(1 for d in window if d["final_emotion"] == "positive")
            neg_count = sum(1 for d in window if d["final_emotion"] == "negative")
            neu_count = len(window) - pos_count - neg_count
            
            avg_score = sum(d["processed"]["emotion_score"] for d in window) / len(window)
            
            series.append({
                "start_time": window[0]["timestamp"],
                "end_time": window[-1]["timestamp"],
                "count": len(window),
                "positive_ratio": pos_count / len(window),
                "negative_ratio": neg_count / len(window),
                "neutral_ratio": neu_count / len(window),
                "average_score": avg_score
            })
        
        return series

    def start_simulated_stream(self, danmaku_list: List[Dict], 
                                delay: float = 0.5,
                                on_complete: Optional[Callable] = None):
        def stream_generator():
            self.is_running = True
            for danmaku in danmaku_list:
                if not self.is_running:
                    break
                text = danmaku.get("text", danmaku.get("content", ""))
                timestamp = danmaku.get("timestamp", time.time())
                user_id = danmaku.get("user_id")
                self.process_danmaku(text, timestamp, user_id)
                time.sleep(delay)
            self.is_running = False
            if on_complete:
                on_complete()
        
        thread = threading.Thread(target=stream_generator, daemon=True)
        thread.start()
        return thread

    def stop_stream(self):
        self.is_running = False

    def reset(self):
        self.danmaku_buffer.clear()
        self.analysis_history.clear()
        self.is_running = False
        self.stats = {
            "total_processed": 0,
            "emotion_counts": {cls: 0 for cls in EMOTION_CLASSES},
            "average_score": 0.0,
            "scores_history": []
        }
