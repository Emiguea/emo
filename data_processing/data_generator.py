import random
import time
import json
import os
from typing import List, Dict, Optional, Callable
from datetime import datetime
from config.settings import DATA_DIR


POSITIVE_TEMPLATES = [
    "这个游戏太好玩了",
    "画面真的超级好看",
    "666666",
    "终于学会了！开心",
    "这个角色太帅了",
    "特效真的很棒",
    "背景音乐也很好听",
    "不过游戏确实很好玩",
    "推荐大家来玩",
    "太爽了！",
    "这个操作真的6",
    "厉害了我的哥",
    "神操作！",
    "这波可以",
    "不错不错",
    "这游戏真的上瘾",
    "根本停不下来",
    "太好玩了！",
    "不过值这个价",
    "买了不亏",
    "香啊",
    "真香警告",
    "哈哈哈哈哈",
    "笑死我了",
    "这个玩家太搞笑了",
    "太逗了",
    "哈哈哈哈哈哈",
    "这个操作绝了",
    "牛逼",
    "太强了",
    "继续加油",
    "画面精美",
    "操作流畅",
    "设计用心",
    "体验很好",
    "剧情精彩",
    "战斗爽快",
    "优化很棒",
    "支持一下",
]

NEGATIVE_TEMPLATES = [
    "操作有点复杂啊",
    "学习成本有点高",
    "卡了一下，烦死了",
    "加载有点慢",
    "就是有点贵",
    "感觉一般般",
    "还好吧",
    "好无聊",
    "想睡觉",
    "气死我了",
    "这什么破东西",
    "太烂了",
    "浪费时间",
    "失望透顶",
    "怎么这么卡",
    "闪退了",
    "bug 太多了",
    "客服不理人",
    "骗钱的吧",
    "再也不玩了",
    "退钱",
    "服了",
    "什么玩意儿",
    "恶心",
    "垃圾",
    "差劲",
    "没意思",
    "无聊死了",
    "太坑了",
    "无语",
]

NEUTRAL_TEMPLATES = [
    "进来看看",
    "第一次玩",
    "新手报到",
    "有人吗",
    "现在几点了",
    "主播好",
    "晚上好",
    "大家好",
    "在吗",
    "来了",
    "看看",
    "试试",
    "了解一下",
    "学习学习",
    "先看看再说",
    "观望中",
    "等更新",
    "等等看",
    "先这样吧",
    "再说吧",
    "嗯嗯",
    "哦哦",
    "原来如此",
    "这样啊",
    "知道了",
    "明白",
    "好吧",
    "行吧",
    "可以",
    "还行",
]

EMOJIS = ["😂", "😍", "👍", "🎉", "🔥", "💪", "😊", "😎", "🤔", "😢", "😠", "💔", "😴", "👋"]


class DanmakuGenerator:
    def __init__(self, 
                 positive_ratio: float = 0.5,
                 negative_ratio: float = 0.2,
                 neutral_ratio: float = 0.3,
                 seed: Optional[int] = None):
        self.positive_ratio = positive_ratio
        self.negative_ratio = negative_ratio
        self.neutral_ratio = neutral_ratio
        
        if seed is not None:
            random.seed(seed)
        
        self._user_counter = 0
        self._templates = {
            "positive": POSITIVE_TEMPLATES,
            "negative": NEGATIVE_TEMPLATES,
            "neutral": NEUTRAL_TEMPLATES,
        }
    
    def _generate_user_id(self) -> str:
        self._user_counter += 1
        return f"user_{self._user_counter:04d}"
    
    def _add_variation(self, template: str, emotion: str) -> str:
        variations = []
        
        if random.random() < 0.3:
            repeat_count = random.randint(1, 4)
            if emotion == "positive":
                variations.append("6" * random.randint(3, 8))
            elif emotion == "negative":
                variations.append("!" * random.randint(1, 3))
        
        if random.random() < 0.2:
            emoji = random.choice(EMOJIS)
            variations.append(emoji)
        
        if random.random() < 0.15:
            suffixes = ["啊", "呀", "哦", "呢", "哈", "吧"]
            variations.append(random.choice(suffixes))
        
        if random.random() < 0.2:
            prefixes = ["真的", "确实", "太", "好", "很", "非常"]
            template = random.choice(prefixes) + template
        
        result = template + "".join(variations)
        return result
    
    def generate_single(self, 
                        timestamp: Optional[float] = None,
                        force_emotion: Optional[str] = None) -> Dict:
        if timestamp is None:
            timestamp = time.time()
        
        if force_emotion:
            emotion = force_emotion
        else:
            r = random.random()
            if r < self.positive_ratio:
                emotion = "positive"
            elif r < self.positive_ratio + self.negative_ratio:
                emotion = "negative"
            else:
                emotion = "neutral"
        
        template = random.choice(self._templates[emotion])
        text = self._add_variation(template, emotion)
        
        return {
            "text": text,
            "timestamp": timestamp,
            "user_id": self._generate_user_id(),
            "target_emotion": emotion,
        }
    
    def generate_batch(self, 
                       count: int,
                       start_time: Optional[float] = None,
                       time_interval: float = 1.0) -> List[Dict]:
        if start_time is None:
            start_time = time.time() - count * time_interval
        
        results = []
        for i in range(count):
            timestamp = start_time + i * time_interval
            results.append(self.generate_single(timestamp=timestamp))
        
        return results
    
    def generate_stream(self, 
                        duration: float = 60.0,
                        messages_per_second: float = 2.0) -> List[Dict]:
        count = int(duration * messages_per_second)
        start_time = time.time() - duration
        
        results = []
        for i in range(count):
            timestamp = start_time + i / messages_per_second
            results.append(self.generate_single(timestamp=timestamp))
        
        return results
    
    def generate_with_emotion_distribution(self,
                                            count: int,
                                            positive: Optional[int] = None,
                                            negative: Optional[int] = None,
                                            neutral: Optional[int] = None,
                                            start_time: Optional[float] = None,
                                            time_interval: float = 1.0) -> List[Dict]:
        total = count
        if positive is None:
            positive = int(total * self.positive_ratio)
        if negative is None:
            negative = int(total * self.negative_ratio)
        if neutral is None:
            neutral = total - positive - negative
        
        if start_time is None:
            start_time = time.time() - total * time_interval
        
        results = []
        index = 0
        
        for _ in range(positive):
            timestamp = start_time + index * time_interval
            results.append(self.generate_single(timestamp=timestamp, force_emotion="positive"))
            index += 1
        
        for _ in range(negative):
            timestamp = start_time + index * time_interval
            results.append(self.generate_single(timestamp=timestamp, force_emotion="negative"))
            index += 1
        
        for _ in range(neutral):
            timestamp = start_time + index * time_interval
            results.append(self.generate_single(timestamp=timestamp, force_emotion="neutral"))
            index += 1
        
        random.shuffle(results)
        
        for i, r in enumerate(results):
            r["timestamp"] = start_time + i * time_interval
        
        results.sort(key=lambda x: x["timestamp"])
        
        return results


class LiveDanmakuSimulator:
    def __init__(self, 
                 generator: Optional[DanmakuGenerator] = None,
                 messages_per_second: float = 1.5,
                 burst_probability: float = 0.1,
                 burst_multiplier: float = 3.0):
        self.generator = generator or DanmakuGenerator()
        self.messages_per_second = messages_per_second
        self.burst_probability = burst_probability
        self.burst_multiplier = burst_multiplier
        
        self._is_running = False
        self._callbacks: List[Callable] = []
        self._message_count = 0
        self._start_time = None
    
    def add_callback(self, callback: Callable):
        self._callbacks.append(callback)
    
    def remove_callback(self, callback: Callable):
        if callback in self._callbacks:
            self._callbacks.remove(callback)
    
    def _generate_next_delay(self) -> float:
        if random.random() < self.burst_probability:
            delay = 1.0 / (self.messages_per_second * self.burst_multiplier)
        else:
            delay = 1.0 / self.messages_per_second
        
        delay *= random.uniform(0.5, 1.5)
        return delay
    
    def _notify_callbacks(self, danmaku: Dict):
        for callback in self._callbacks:
            try:
                callback(danmaku)
            except Exception as e:
                print(f"Callback error: {e}")
    
    def start(self, duration: Optional[float] = None):
        if self._is_running:
            return
        
        self._is_running = True
        self._start_time = time.time()
        self._message_count = 0
        
        import threading
        
        def run_simulation():
            while self._is_running:
                if duration is not None:
                    elapsed = time.time() - self._start_time
                    if elapsed >= duration:
                        self._is_running = False
                        break
                
                danmaku = self.generator.generate_single(timestamp=time.time())
                self._message_count += 1
                self._notify_callbacks(danmaku)
                
                delay = self._generate_next_delay()
                time.sleep(delay)
        
        thread = threading.Thread(target=run_simulation, daemon=True)
        thread.start()
        return thread
    
    def stop(self):
        self._is_running = False
    
    def get_stats(self) -> Dict:
        elapsed = time.time() - self._start_time if self._start_time else 0
        return {
            "is_running": self._is_running,
            "message_count": self._message_count,
            "elapsed_seconds": elapsed,
            "messages_per_second": self._message_count / elapsed if elapsed > 0 else 0,
        }


def save_danmaku_to_json(danmaku_list: List[Dict], filepath: str):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    serializable = []
    for d in danmaku_list:
        d_copy = d.copy()
        if "timestamp" in d_copy and isinstance(d_copy["timestamp"], float):
            d_copy["datetime"] = datetime.fromtimestamp(d_copy["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
        serializable.append(d_copy)
    
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    
    return filepath


def load_danmaku_from_json(filepath: str) -> List[Dict]:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def create_sample_dataset(save_path: Optional[str] = None,
                          count: int = 1000,
                          positive_ratio: float = 0.5,
                          negative_ratio: float = 0.2,
                          neutral_ratio: float = 0.3) -> List[Dict]:
    generator = DanmakuGenerator(
        positive_ratio=positive_ratio,
        negative_ratio=negative_ratio,
        neutral_ratio=neutral_ratio,
        seed=42
    )
    
    dataset = generator.generate_batch(count=count)
    
    if save_path:
        save_danmaku_to_json(dataset, save_path)
    
    return dataset
