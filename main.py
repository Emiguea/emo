import time
import pandas as pd
from datetime import datetime
from typing import List, Dict, Optional

from config.settings import OUTPUT_DIR, BERT_CONFIG
from preprocessing.text_processor import TextProcessor
from data_processing.stream_processor import DanmakuStreamProcessor
from data_processing.batch_processor import BatchProcessor
from data_processing.data_generator import (
    DanmakuGenerator,
    LiveDanmakuSimulator,
    save_danmaku_to_json,
    load_danmaku_from_json,
    create_sample_dataset,
)
from visualization.visualizer import EmotionVisualizer

try:
    from models.bert_model import (
        BERTSentimentModel, 
        SentimentIntensityScaler,
        TRANSFORMERS_AVAILABLE,
        TORCH_AVAILABLE
    )
    BERT_AVAILABLE = TRANSFORMERS_AVAILABLE and TORCH_AVAILABLE
except ImportError:
    BERT_AVAILABLE = False
    TRANSFORMERS_AVAILABLE = False
    TORCH_AVAILABLE = False


TEST_SENTENCES = [
    "这个游戏太好玩了，画面精美，操作流畅！",
    "今天天气真好，心情愉快",
    "这个电影太烂了，浪费时间",
    "一般般吧，没什么特别的",
    "666666，太厉害了",
    "好无聊，想睡觉",
    "期待已久，终于等到了",
    "气死我了，这什么破东西",
]


def get_danmaku_data(count: int = 50, 
                      seed: int = 42,
                      positive_ratio: float = 0.55,
                      negative_ratio: float = 0.15,
                      neutral_ratio: float = 0.30,
                      use_existing: Optional[str] = None) -> List[Dict]:
    if use_existing:
        return load_danmaku_from_json(use_existing)
    
    generator = DanmakuGenerator(
        positive_ratio=positive_ratio,
        negative_ratio=negative_ratio,
        neutral_ratio=neutral_ratio,
        seed=seed
    )
    
    dataset = generator.generate_batch(
        count=count,
        time_interval=30.0
    )
    
    return dataset


def demo_batch_processing(count: int = 100, data_file: Optional[str] = None):
    print("\n" + "=" * 60)
    print("Demo 1: 批量历史数据分析")
    print("=" * 60)
    
    print(f"\n生成样本弹幕数据 (数量: {count})...")
    danmaku_data = get_danmaku_data(count=count, use_existing=data_file)
    
    print(f"  数据时间范围:")
    if danmaku_data:
        start_ts = min(d["timestamp"] for d in danmaku_data)
        end_ts = max(d["timestamp"] for d in danmaku_data)
        print(f"    开始: {datetime.fromtimestamp(start_ts)}")
        print(f"    结束: {datetime.fromtimestamp(end_ts)}")
    
    text_processor = TextProcessor()
    batch_processor = BatchProcessor(text_processor)
    
    texts = [d["text"] for d in danmaku_data]
    timestamps = [d["timestamp"] for d in danmaku_data]
    
    print("\n处理弹幕数据...")
    df = batch_processor.load_from_list(texts, timestamps)
    
    print(f"\n处理完成！共 {len(df)} 条弹幕")
    
    print("\n" + "-" * 60)
    print("前5条处理结果：")
    print(df[["text", "tokens", "emotion_score", "emotion_class", "final_emotion"]].head())
    
    print("\n" + "-" * 60)
    statistics = batch_processor.get_statistics()
    print("统计信息：")
    print(f"  总弹幕数: {statistics['total_count']}")
    print(f"  平均情感分数: {statistics['average_score']:.3f}")
    print(f"  分数标准差: {statistics['score_std']:.3f}")
    print(f"  情感分布:")
    for cls, data in statistics["emotion_distribution"].items():
        print(f"    {cls}: {data['count']} ({data['ratio']*100:.1f}%)")
    
    print("\n" + "-" * 60)
    print("生成时间序列分析...")
    try:
        time_series = batch_processor.get_time_series(window_minutes=5)
        print(f"生成 {len(time_series)} 个时间窗口")
        if len(time_series) > 0:
            print(time_series[["timestamp", "danmaku_count", "average_score", 
                               "positive_ratio", "negative_ratio"]].head())
    except ValueError as e:
        print(f"时间序列分析跳过: {e}")
        time_series = None
    
    print("\n" + "-" * 60)
    print("导出结果...")
    csv_path = batch_processor.export_results(
        f"{OUTPUT_DIR}/batch_results.csv",
        format="csv"
    )
    json_path = save_danmaku_to_json(
        danmaku_data,
        f"{OUTPUT_DIR}/sample_danmaku.json"
    )
    print(f"  CSV 结果: {csv_path}")
    print(f"  JSON 原始数据: {json_path}")
    
    return batch_processor, statistics, time_series, danmaku_data


def demo_bert_sentiment():
    print("\n" + "=" * 60)
    print("Demo 4: BERT 情感分类与情感强度量化")
    print("=" * 60)
    
    print(f"\n依赖检查:")
    print(f"  PyTorch 可用: {TORCH_AVAILABLE}")
    print(f"  Transformers 可用: {TRANSFORMERS_AVAILABLE}")
    print(f"  BERT 模型可用: {BERT_AVAILABLE}")
    
    if not BERT_AVAILABLE:
        print("\n[WARNING] BERT 依赖未安装，将使用回退方案")
        print("安装命令: pip install torch transformers")
    
    print("\n" + "-" * 60)
    print("情感强度量化说明:")
    print("  - 积极情感: 50% ~ 100% (越高越积极)")
    print("  - 中性情感: 40% ~ 60% (中间范围)")
    print("  - 消极情感: 0% ~ 50% (越低越消极)")
    print("  - 50% 为绝对中性")
    
    print("\n" + "-" * 60)
    print("加载 BERT 模型...")
    
    bert_model = BERTSentimentModel(
        model_name=BERT_CONFIG["default_model"],
        use_sentiment_pipeline=True
    )
    
    print(f"\n模型信息: {bert_model.get_model_info()}")
    print(f"模型就绪: {bert_model.is_ready()}")
    
    print("\n" + "-" * 60)
    print("测试情感强度量化:")
    print("-" * 60)
    
    results = []
    for text in TEST_SENTENCES:
        prediction = bert_model.predict_single(text)
        
        results.append({
            "text": text,
            "emotion": prediction["emotion_class"],
            "intensity": prediction["intensity"],
            "intensity_pct": prediction["intensity_percentage"],
            "confidence": prediction["confidence"],
        })
        
        intensity_display = ""
        intensity = prediction["intensity"]
        if intensity >= 70:
            intensity_display = "+++ 非常积极"
        elif intensity >= 55:
            intensity_display = "++ 积极"
        elif intensity > 45:
            intensity_display = "~ 中性"
        elif intensity > 30:
            intensity_display = "-- 消极"
        else:
            intensity_display = "--- 非常消极"
        
        print(f"\n文本: {text}")
        print(f"  情感分类: {prediction['emotion_class'].upper()}")
        print(f"  情感强度: {prediction['intensity_percentage']} ({intensity_display})")
        print(f"  置信度: {prediction['confidence']:.1%}")
        print(f"  概率分布: {prediction['probabilities']}")
        print(f"  使用模型: {prediction['model_used']}")
    
    print("\n" + "-" * 60)
    print("情感强度汇总:")
    df_results = pd.DataFrame(results)
    print(df_results[["text", "emotion", "intensity_pct", "confidence"]].to_string())
    
    print("\n" + "-" * 60)
    print("测试 BERT 特征提取...")
    
    sample_text = "这个游戏太好玩了，画面精美，操作流畅！"
    features = bert_model.extract_features(sample_text)
    
    if features is not None:
        print(f"  特征向量形状: {features.shape}")
        print(f"  特征向量前10维: {features[:10]}")
    else:
        print("  特征提取不可用 (需要 BERT 模型)")
    
    return bert_model, results


def demo_live_stream(bert_model=None, duration: float = 15.0):
    print("\n" + "=" * 60)
    print("Demo 2: 实时弹幕流模拟 (真正的实时数据)")
    print("=" * 60)
    
    print(f"\n模拟设置:")
    print(f"  持续时间: {duration} 秒")
    print(f"  消息速率: ~2 条/秒")
    print(f"  突发概率: 10% (突发时速率 x3)")
    print(f"  开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    text_processor = TextProcessor()
    stream_processor = DanmakuStreamProcessor(text_processor, sentiment_model=bert_model)
    
    processed_count = [0]
    
    def my_callback(result):
        processed_count[0] += 1
        emotion = result["final_emotion"]
        score = result["processed"]["emotion_score"]
        
        intensity_info = ""
        if result.get("model_prediction"):
            intensity = result["model_prediction"].get("intensity", 50.0)
            intensity_info = f" | 强度: {intensity:.1f}%"
        
        now = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"  [{now}] [{emotion.upper():8s}] 分数: {score:+.3f}{intensity_info} | {result['text'][:25]}")
    
    stream_processor.add_callback(my_callback)
    
    print("\n" + "-" * 60)
    print(f"开始实时弹幕流模拟 ({duration} 秒)...")
    print("-" * 60)
    
    generator = DanmakuGenerator(
        positive_ratio=0.6,
        negative_ratio=0.15,
        neutral_ratio=0.25,
        seed=int(time.time())
    )
    
    live_simulator = LiveDanmakuSimulator(
        generator=generator,
        messages_per_second=2.0,
        burst_probability=0.1,
        burst_multiplier=3.0
    )
    
    def live_callback(danmaku):
        stream_processor.process_danmaku(
            text=danmaku["text"],
            timestamp=danmaku["timestamp"],
            user_id=danmaku["user_id"]
        )
    
    live_simulator.add_callback(live_callback)
    
    import threading
    stop_event = threading.Event()
    
    def on_complete():
        stop_event.set()
    
    live_simulator.start(duration=duration)
    
    wait_count = 0
    max_wait = int(duration * 10) + 50
    while not stop_event.is_set() and wait_count < max_wait:
        time.sleep(0.1)
        wait_count += 1
    
    live_simulator.stop()
    
    print("\n" + "-" * 60)
    print("实时流处理统计：")
    
    live_stats = live_simulator.get_stats()
    print(f"  模拟器状态:")
    print(f"    运行中: {live_stats['is_running']}")
    print(f"    发送消息数: {live_stats['message_count']}")
    print(f"    实际耗时: {live_stats['elapsed_seconds']:.1f} 秒")
    print(f"    实际速率: {live_stats['messages_per_second']:.1f} 条/秒")
    
    stats = stream_processor.stats
    print(f"\n  处理统计:")
    print(f"    总处理数: {stats['total_processed']}")
    print(f"    情感计数: {stats['emotion_counts']}")
    print(f"    平均分数: {stats['average_score']:.3f}")
    
    distribution = stream_processor.get_emotion_distribution()
    print(f"    情感分布: {distribution}")
    
    print("\n" + "-" * 60)
    print("最近5条弹幕的情感：")
    recent = stream_processor.get_recent_emotions(n=5)
    for r in recent:
        intensity_str = ""
        if r.get("model_prediction"):
            intensity = r["model_prediction"].get("intensity", 0.0)
            intensity_str = f" (强度: {intensity:.1f}%)"
        print(f"  [{r['final_emotion']}] {r['text'][:20]}...{intensity_str}")
    
    return stream_processor, live_simulator


def demo_visualization(batch_processor, statistics, time_series):
    print("\n" + "=" * 60)
    print("Demo 3: 情感可视化")
    print("=" * 60)
    
    visualizer = EmotionVisualizer()
    
    print("\n生成可视化图表...")
    
    output_files = visualizer.generate_report(
        results=batch_processor.results,
        statistics=statistics,
        time_series_df=time_series
    )
    
    print("\n" + "-" * 60)
    print("已生成的可视化文件：")
    for name, path in output_files.items():
        print(f"  {name}: {path}")
    
    print("\n" + "-" * 60)
    print("可视化说明：")
    print("  1. 情感分布饼图：显示积极/中性/消极弹幕的比例")
    print("  2. 情感分数直方图：显示分数的分布情况")
    print("  3. 情感强度曲线：显示情感随时间的变化趋势")
    print("  4. 情感热力图：显示不同时间段的情感分布（按小时/星期）")
    
    return output_files


def print_usage_guide():
    print("\n" + "=" * 60)
    print("使用指南")
    print("=" * 60)
    
    print("\n【数据生成器使用】")
    print("")
    print("  # 生成指定数量的弹幕数据")
    print("  from data_processing.data_generator import DanmakuGenerator")
    print("  generator = DanmakuGenerator(positive_ratio=0.6, negative_ratio=0.2)")
    print("  data = generator.generate_batch(count=100, time_interval=30.0)")
    print("")
    print("  # 保存/加载数据")
    print("  from data_processing.data_generator import save_danmaku_to_json, load_danmaku_from_json")
    print("  save_danmaku_to_json(data, 'my_data.json')")
    print("  data = load_danmaku_from_json('my_data.json')")
    print("")
    print("  # 实时弹幕流模拟")
    print("  simulator = LiveDanmakuSimulator(messages_per_second=3.0)")
    print("  simulator.add_callback(my_callback_function)")
    print("  simulator.start(duration=60.0)  # 运行60秒")
    
    print("\n【情感强度说明】")
    print("")
    print("  强度范围    情感等级    说明")
    print("  0% ~ 30%   非常消极    强烈负面情感")
    print("  30% ~ 45%  消极        负面情感")
    print("  45% ~ 55%  中性        无明显情感倾向")
    print("  55% ~ 70%  积极        正面情感")
    print("  70% ~ 100% 非常积极    强烈正面情感")
    print("")
    print("  * 50% 为绝对中性基准线")


def main():
    print("=" * 60)
    print("弹幕情感分析系统 - 演示程序")
    print(f"版本: 2.1.0 (支持动态数据生成)")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    print("\n系统功能介绍：")
    print("  1. 【改进】动态数据生成器 - 不再硬编码，支持扩展")
    print("  2. 【改进】实时弹幕流 - 使用真正的时间戳，不再是回放历史")
    print("  3. jieba分词 + 情感词典进行文本预处理")
    print("  4. BERT 预训练模型情感分类 (替代 LSTM)")
    print("  5. 情感强度量化 (0-100%)")
    print("  6. 支持实时弹幕流接入和批量历史数据分析")
    print("  7. 输出情感倾向分类、情感强度曲线、弹幕情感热力图")
    
    print("\n" + "=" * 60)
    print("模型对比:")
    print("-" * 60)
    print("LSTM 模型:")
    print("  - 需要自行训练")
    print("  - 依赖自定义词表")
    print("  - 适合特定领域微调")
    print("")
    print("BERT 模型 (推荐):")
    print("  - 使用预训练中文模型")
    print("  - 无需自行训练即可使用")
    print("  - 特征提取能力更强")
    print("  - 支持情感强度量化 (0-100%)")
    print("=" * 60)
    
    batch_processor, statistics, time_series, raw_data = demo_batch_processing(count=100)
    
    bert_model, bert_results = demo_bert_sentiment()
    
    stream_processor, live_simulator = demo_live_stream(bert_model=bert_model, duration=10.0)
    
    output_files = demo_visualization(batch_processor, statistics, time_series)
    
    print_usage_guide()
    
    print("\n" + "=" * 60)
    print("演示完成！")
    print("=" * 60)
    
    print("\n你可以：")
    print("  1. 查看 output/ 目录下生成的可视化图表")
    print("  2. 查看 output/sample_danmaku.json 了解数据格式")
    print("  3. 使用自己的数据: load_danmaku_from_json('your_data.json')")
    print("  4. 运行 pip install -r requirements.txt 安装所有依赖")
    print("  5. 【推荐】安装 BERT 依赖: pip install torch transformers")
    
    print("\n情感强度量化说明:")
    print("  - 0% ~ 30%: 非常消极")
    print("  - 30% ~ 45%: 消极")
    print("  - 45% ~ 55%: 中性")
    print("  - 55% ~ 70%: 积极")
    print("  - 70% ~ 100%: 非常积极")


if __name__ == "__main__":
    main()
