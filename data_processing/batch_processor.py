import os
import json
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from config.settings import DATA_DIR, OUTPUT_DIR, EMOTION_CLASSES
from preprocessing.text_processor import TextProcessor


class BatchProcessor:
    def __init__(self, text_processor: TextProcessor, sentiment_model=None):
        self.text_processor = text_processor
        self.sentiment_model = sentiment_model
        self.results = []

    def load_from_csv(self, filepath: str, text_column: str = "text",
                      timestamp_column: Optional[str] = None) -> pd.DataFrame:
        df = pd.read_csv(filepath)
        if text_column not in df.columns:
            raise ValueError(f"Text column '{text_column}' not found in CSV")
        
        texts = df[text_column].astype(str).tolist()
        processed_list = self.text_processor.process_batch(texts)
        
        for i, processed in enumerate(processed_list):
            result = {
                "index": i,
                "original_text": processed["original_text"],
                "tokens": processed["tokens"],
                "emotion_score": processed["emotion_score"],
                "emotion_class": processed["emotion_class"],
                "model_prediction": None
            }
            
            if timestamp_column and timestamp_column in df.columns:
                result["timestamp"] = df.iloc[i][timestamp_column]
            
            if self.sentiment_model:
                try:
                    X = self.text_processor.prepare_model_input([processed["original_text"]])
                    model_pred = self.sentiment_model.predict_single(X)
                    result["model_prediction"] = model_pred
                    result["final_emotion"] = model_pred["emotion_class"]
                except Exception as e:
                    print(f"Model prediction error for index {i}: {e}")
                    result["final_emotion"] = processed["emotion_class"]
            else:
                result["final_emotion"] = processed["emotion_class"]
            
            self.results.append(result)
        
        return self._to_dataframe()

    def load_from_json(self, filepath: str, text_key: str = "text",
                       timestamp_key: Optional[str] = None) -> pd.DataFrame:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        if isinstance(data, dict):
            if "data" in data:
                data = data["data"]
            else:
                data = [data]
        
        texts = []
        timestamps = []
        
        for item in data:
            if isinstance(item, dict):
                texts.append(item.get(text_key, item.get("content", "")))
                if timestamp_key and timestamp_key in item:
                    timestamps.append(item[timestamp_key])
        
        processed_list = self.text_processor.process_batch(texts)
        
        for i, processed in enumerate(processed_list):
            result = {
                "index": i,
                "original_text": processed["original_text"],
                "tokens": processed["tokens"],
                "emotion_score": processed["emotion_score"],
                "emotion_class": processed["emotion_class"],
                "model_prediction": None
            }
            
            if timestamps and i < len(timestamps):
                result["timestamp"] = timestamps[i]
            
            if self.sentiment_model:
                try:
                    X = self.text_processor.prepare_model_input([processed["original_text"]])
                    model_pred = self.sentiment_model.predict_single(X)
                    result["model_prediction"] = model_pred
                    result["final_emotion"] = model_pred["emotion_class"]
                except Exception as e:
                    print(f"Model prediction error for index {i}: {e}")
                    result["final_emotion"] = processed["emotion_class"]
            else:
                result["final_emotion"] = processed["emotion_class"]
            
            self.results.append(result)
        
        return self._to_dataframe()

    def load_from_list(self, texts: List[str], 
                        timestamps: Optional[List] = None) -> pd.DataFrame:
        processed_list = self.text_processor.process_batch(texts)
        
        for i, processed in enumerate(processed_list):
            result = {
                "index": i,
                "original_text": processed["original_text"],
                "tokens": processed["tokens"],
                "emotion_score": processed["emotion_score"],
                "emotion_class": processed["emotion_class"],
                "model_prediction": None
            }
            
            if timestamps and i < len(timestamps):
                result["timestamp"] = timestamps[i]
            
            if self.sentiment_model:
                try:
                    X = self.text_processor.prepare_model_input([processed["original_text"]])
                    model_pred = self.sentiment_model.predict_single(X)
                    result["model_prediction"] = model_pred
                    result["final_emotion"] = model_pred["emotion_class"]
                except Exception as e:
                    print(f"Model prediction error for index {i}: {e}")
                    result["final_emotion"] = processed["emotion_class"]
            else:
                result["final_emotion"] = processed["emotion_class"]
            
            self.results.append(result)
        
        return self._to_dataframe()

    def _to_dataframe(self) -> pd.DataFrame:
        records = []
        for r in self.results:
            record = {
                "index": r["index"],
                "text": r["original_text"],
                "tokens": " ".join(r["tokens"]),
                "emotion_score": r["emotion_score"],
                "emotion_class": r["emotion_class"],
                "final_emotion": r["final_emotion"]
            }
            if "timestamp" in r:
                record["timestamp"] = r["timestamp"]
            if r["model_prediction"]:
                record["model_confidence"] = r["model_prediction"]["confidence"]
                for cls, prob in r["model_prediction"]["probabilities"].items():
                    record[f"prob_{cls}"] = prob
            records.append(record)
        
        return pd.DataFrame(records)

    def get_statistics(self) -> Dict:
        if not self.results:
            return {}
        
        total = len(self.results)
        emotion_counts = {cls: 0 for cls in EMOTION_CLASSES}
        scores = []
        
        for r in self.results:
            emotion = r["final_emotion"]
            emotion_counts[emotion] += 1
            scores.append(r["emotion_score"])
        
        return {
            "total_count": total,
            "emotion_distribution": {
                cls: {"count": count, "ratio": count / total}
                for cls, count in emotion_counts.items()
            },
            "average_score": sum(scores) / len(scores),
            "score_std": pd.Series(scores).std() if len(scores) > 1 else 0,
            "min_score": min(scores),
            "max_score": max(scores)
        }

    def get_time_series(self, window_minutes: int = 5) -> pd.DataFrame:
        df = self._to_dataframe()
        
        if "timestamp" not in df.columns:
            raise ValueError("No timestamp data available for time series analysis")
        
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp")
        df.set_index("timestamp", inplace=True)
        
        df["positive"] = (df["final_emotion"] == "positive").astype(int)
        df["negative"] = (df["final_emotion"] == "negative").astype(int)
        df["neutral"] = (df["final_emotion"] == "neutral").astype(int)
        
        resampled = df.resample(f"{window_minutes}min").agg({
            "positive": ["sum", "mean"],
            "negative": ["sum", "mean"],
            "neutral": ["sum", "mean"],
            "emotion_score": ["mean", "std", "count"]
        })
        
        resampled.columns = ["_".join(col).strip() for col in resampled.columns.values]
        resampled = resampled.rename(columns={
            "positive_mean": "positive_ratio",
            "negative_mean": "negative_ratio",
            "neutral_mean": "neutral_ratio",
            "emotion_score_mean": "average_score",
            "emotion_score_std": "score_std",
            "emotion_score_count": "danmaku_count"
        })
        
        return resampled.reset_index()

    def export_results(self, output_path: str, format: str = "csv"):
        df = self._to_dataframe()
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        if format.lower() == "csv":
            df.to_csv(output_path, index=False, encoding="utf-8-sig")
        elif format.lower() == "json":
            df.to_json(output_path, orient="records", force_ascii=False, indent=2)
        elif format.lower() == "excel":
            df.to_excel(output_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        return output_path

    def reset(self):
        self.results = []
