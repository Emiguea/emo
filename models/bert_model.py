import os
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from config.settings import MODEL_DIR, EMOTION_CLASSES

TRANSFORMERS_AVAILABLE = False
transformers = None
torch = None

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not found. BERT model requires PyTorch.")

try:
    import transformers
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification,
        BertTokenizer, BertForSequenceClassification,
        pipeline, Pipeline
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers not found. BERT model requires transformers library.")


DEFAULT_BERT_MODEL = "hfl/chinese-roberta-wwm-ext"
DEFAULT_SENTIMENT_MODEL = "hfl/chinese-roberta-wwm-ext-sentiment"
ALT_SENTIMENT_MODELS = [
    "uer/roberta-base-finetuned-jd-binary-chinese",
    "thu-coai/coliee-roberta-large",
    "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment",
]


class SentimentIntensityScaler:
    def __init__(self):
        self._neutral_center = 0.5
        self._extreme_factor = 2.0
    
    def scale_to_0_100(self, 
                         probabilities: np.ndarray,
                         emotion_classes: List[str] = None) -> Tuple[float, str, Dict[str, float]]:
        if emotion_classes is None:
            emotion_classes = EMOTION_CLASSES
        
        prob_dict = {cls: float(prob) for cls, prob in zip(emotion_classes, probabilities)}
        
        pos_prob = prob_dict.get("positive", 0.0)
        neg_prob = prob_dict.get("negative", 0.0)
        neu_prob = prob_dict.get("neutral", 0.0)
        
        raw_intensity = (pos_prob - neg_prob + 1.0) / 2.0
        
        if pos_prob > neg_prob and pos_prob > neu_prob:
            intensity = 50.0 + (pos_prob - 0.33) * 75.0
            intensity = min(100.0, max(50.0, intensity))
            emotion = "positive"
        elif neg_prob > pos_prob and neg_prob > neu_prob:
            intensity = 50.0 - (neg_prob - 0.33) * 75.0
            intensity = min(50.0, max(0.0, intensity))
            emotion = "negative"
        else:
            intensity = 40.0 + neu_prob * 30.0
            intensity = min(60.0, max(40.0, intensity))
            emotion = "neutral"
        
        intensity = max(0.0, min(100.0, intensity))
        
        return float(intensity), emotion, prob_dict
    
    def scale_regression(self, 
                          regression_value: float,
                          min_val: float = -1.0,
                          max_val: float = 1.0) -> float:
        normalized = (regression_value - min_val) / (max_val - min_val)
        intensity = normalized * 100.0
        return max(0.0, min(100.0, intensity))


class BERTSentimentModel:
    def __init__(self, 
                 model_name: str = None,
                 use_sentiment_pipeline: bool = True,
                 device: str = None):
        self.model_name = model_name or DEFAULT_BERT_MODEL
        self.use_sentiment_pipeline = use_sentiment_pipeline
        self.device = device or self._get_default_device()
        
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.intensity_scaler = SentimentIntensityScaler()
        
        self._is_ready = False
        
        if TRANSFORMERS_AVAILABLE and TORCH_AVAILABLE:
            self._load_model()
        else:
            print("Warning: BERT model dependencies not available.")
            print("Please install: pip install torch transformers")
    
    def _get_default_device(self) -> str:
        if TORCH_AVAILABLE:
            if torch.cuda.is_available():
                return "cuda:0"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
        return "cpu"
    
    def _load_model(self):
        print(f"Loading BERT model: {self.model_name}")
        print(f"Using device: {self.device}")
        
        try:
            if self.use_sentiment_pipeline:
                sentiment_models_to_try = [
                    self.model_name,
                    "hfl/chinese-roberta-wwm-ext-sentiment",
                    "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment",
                    "uer/roberta-base-finetuned-jd-binary-chinese",
                ]
                
                for model_name in sentiment_models_to_try:
                    try:
                        print(f"Trying sentiment model: {model_name}")
                        self.pipeline = pipeline(
                            "text-classification",
                            model=model_name,
                            tokenizer=model_name,
                            device=self.device,
                            return_all_scores=True
                        )
                        self.model_name = model_name
                        print(f"Successfully loaded sentiment model: {model_name}")
                        self._is_ready = True
                        return
                    except Exception as e:
                        print(f"Failed to load {model_name}: {e}")
                        continue
                
                print("Falling back to generic BERT model...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=len(EMOTION_CLASSES)
            )
            self.model.to(self.device)
            self.model.eval()
            
            self._is_ready = True
            print(f"Successfully loaded BERT model: {self.model_name}")
            
        except Exception as e:
            print(f"Error loading BERT model: {e}")
            print("Will use rule-based sentiment analysis as fallback.")
    
    def is_ready(self) -> bool:
        return self._is_ready
    
    def _predict_with_pipeline(self, text: str) -> Dict:
        if self.pipeline is None:
            return None
        
        try:
            results = self.pipeline(text, truncation=True, max_length=512)
            
            if isinstance(results, list) and len(results) > 0:
                result = results[0] if isinstance(results[0], dict) else results
                
                if isinstance(result, list):
                    labels = []
                    scores = []
                    for item in result:
                        labels.append(item.get("label", "unknown"))
                        scores.append(item.get("score", 0.0))
                    
                    label_map = {
                        "positive": "positive", "LABEL_1": "positive", "1": "positive",
                        "negative": "negative", "LABEL_0": "negative", "0": "negative",
                        "neutral": "neutral", "LABEL_2": "neutral"
                    }
                    
                    probs = np.zeros(len(EMOTION_CLASSES))
                    for label, score in zip(labels, scores):
                        mapped_label = label_map.get(label.lower(), "neutral")
                        if mapped_label in EMOTION_CLASSES:
                            idx = EMOTION_CLASSES.index(mapped_label)
                            probs[idx] = score
                    
                    probs = probs / probs.sum() if probs.sum() > 0 else np.ones(3)/3
                    
                else:
                    label = result.get("label", "neutral")
                    score = result.get("score", 0.5)
                    
                    label_map = {
                        "positive": "positive", "LABEL_1": "positive", "1": "positive",
                        "negative": "negative", "LABEL_0": "negative", "0": "negative",
                        "neutral": "neutral", "LABEL_2": "neutral"
                    }
                    
                    pred_label = label_map.get(label.lower(), "neutral")
                    
                    probs = np.ones(len(EMOTION_CLASSES)) * 0.1
                    if pred_label in EMOTION_CLASSES:
                        idx = EMOTION_CLASSES.index(pred_label)
                        probs[idx] = score
                    probs = probs / probs.sum()
                
                intensity, emotion, prob_dict = self.intensity_scaler.scale_to_0_100(probs)
                
                return {
                    "emotion_class": emotion,
                    "emotion_index": EMOTION_CLASSES.index(emotion),
                    "confidence": float(max(probs)),
                    "intensity": intensity,
                    "intensity_percentage": f"{intensity:.1f}%",
                    "probabilities": prob_dict,
                    "model_used": self.model_name
                }
                
        except Exception as e:
            print(f"Pipeline prediction error: {e}")
        
        return None
    
    def _predict_with_model(self, text: str) -> Optional[Dict]:
        if self.tokenizer is None or self.model is None:
            return None
        
        try:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            
            intensity, emotion, prob_dict = self.intensity_scaler.scale_to_0_100(probs)
            
            return {
                "emotion_class": emotion,
                "emotion_index": EMOTION_CLASSES.index(emotion),
                "confidence": float(max(probs)),
                "intensity": intensity,
                "intensity_percentage": f"{intensity:.1f}%",
                "probabilities": prob_dict,
                "model_used": self.model_name
            }
            
        except Exception as e:
            print(f"Model prediction error: {e}")
        
        return None
    
    def predict_single(self, text: str) -> Dict:
        if not self._is_ready:
            return self._fallback_prediction(text)
        
        if self.pipeline is not None:
            result = self._predict_with_pipeline(text)
            if result is not None:
                return result
        
        result = self._predict_with_model(text)
        if result is not None:
            return result
        
        return self._fallback_prediction(text)
    
    def _fallback_prediction(self, text: str) -> Dict:
        from preprocessing.text_processor import TextProcessor
        
        processor = TextProcessor()
        processed = processor.process_single(text)
        
        score = processed["emotion_score"]
        emotion_class = processed["emotion_class"]
        
        if emotion_class == "positive":
            intensity = 50.0 + min(50.0, abs(score) * 50)
        elif emotion_class == "negative":
            intensity = 50.0 - min(50.0, abs(score) * 50)
        else:
            intensity = 50.0
        
        intensity = max(0.0, min(100.0, intensity))
        
        base_prob = 1.0 / len(EMOTION_CLASSES)
        probs = {cls: base_prob for cls in EMOTION_CLASSES}
        probs[emotion_class] = 0.6
        total = sum(probs.values())
        probs = {k: v / total for k, v in probs.items()}
        
        return {
            "emotion_class": emotion_class,
            "emotion_index": EMOTION_CLASSES.index(emotion_class),
            "confidence": 0.6,
            "intensity": intensity,
            "intensity_percentage": f"{intensity:.1f}%",
            "probabilities": probs,
            "model_used": "rule-based_fallback"
        }
    
    def predict_batch(self, texts: List[str]) -> List[Dict]:
        results = []
        for text in texts:
            results.append(self.predict_single(text))
        return results
    
    def extract_features(self, text: str) -> Optional[np.ndarray]:
        if not self._is_ready or self.tokenizer is None or self.model is None:
            return None
        
        try:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)
                hidden_states = outputs.hidden_states
                cls_embedding = hidden_states[-1][:, 0, :].cpu().numpy()[0]
            
            return cls_embedding
            
        except Exception as e:
            print(f"Feature extraction error: {e}")
            return None
    
    def save(self, save_dir: str = None):
        if not self._is_ready:
            print("Model not ready, cannot save.")
            return
        
        save_dir = save_dir or os.path.join(MODEL_DIR, "bert_model")
        os.makedirs(save_dir, exist_ok=True)
        
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(save_dir)
        
        if self.model is not None:
            self.model.save_pretrained(save_dir)
        
        print(f"Model saved to: {save_dir}")
    
    def load(self, load_dir: str):
        if not TRANSFORMERS_AVAILABLE or not TORCH_AVAILABLE:
            print("Dependencies not available, cannot load model.")
            return
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(load_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(load_dir)
            self.model.to(self.device)
            self.model.eval()
            self._is_ready = True
            print(f"Model loaded from: {load_dir}")
        except Exception as e:
            print(f"Error loading model: {e}")
    
    def get_model_info(self) -> Dict:
        return {
            "model_name": self.model_name,
            "device": self.device,
            "is_ready": self._is_ready,
            "using_pipeline": self.pipeline is not None,
            "emotion_classes": EMOTION_CLASSES
        }


def create_bert_model(model_name: str = None, 
                      use_pipeline: bool = True) -> BERTSentimentModel:
    return BERTSentimentModel(model_name=model_name, use_sentiment_pipeline=use_pipeline)
