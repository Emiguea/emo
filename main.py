import time
import pandas as pd
from datetime import datetime
from typing import List, Dict, Optional

from config.settings import OUTPUT_DIR, BERT_CONFIG
from preprocessing.text_processor import TextProcessor
from data_processing.stream_processor import DanmakuStreamProcessor
from data_processing.batch_processor import BatchProcessor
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


SAMPLE_DANMAKUS = [
    {"text": "这个游戏太好玩了！", "timestamp": time.time() - 3600, "user_id": "user_001"},
    {"text": "画面真的超级好看", "timestamp": time.time() - 3500, "user_id": "user_002"},
    {"text": "66666666", "timestamp": time.time() - 3400, "user_id": "user_003"},
    {"text": "操作有点复杂啊", "timestamp": time.time() - 3300, "user_id": "user_004"},
    {"text": "学习成本有点高", "timestamp": time.time() - 3200, "user_id": "user_005"},
    {"text": "终于学会了！开心", "timestamp": time.time() - 3100, "user_id": "user_001"},
    {"text": "这个角色太帅了", "timestamp": time.time() - 3000, "user_id": "user_002"},
    {"text": "特效真的很棒", "timestamp": time.time() - 2900, "user_id": "user_003"},
    {"text": "背景音乐也很好听", "timestamp": time.time() - 2800, "user_id": "user_004"},
    {"text": "卡了一下，烦死了", "timestamp": time.time() - 2700, "user_id": "user_005"},
    {"text": "加载有点慢", "timestamp": time.time() - 2600, "user_id": "user_001"},
    {"text": "不过游戏确实很好玩", "timestamp": time.time() - 2500, "user_id": "user_001"},
    {"text": "推荐大家来玩", "timestamp": time.time() - 2400, "user_id": "user_002"},
    {"text": "太爽了！", "timestamp": time.time() - 2300, "user_id": "user_003"},
    {"text": "这个操作真的6", "timestamp": time.time() - 2200, "user_id": "user_004"},
    {"text": "厉害了我的哥", "timestamp": time.time() - 2100, "user_id": "user_005"},
    {"text": "神操作！", "timestamp": time.time() - 2000, "user_id": "user_001"},
    {"text": "这波可以", "timestamp": time.time() - 1900, "user_id": "user_002"},
    {"text": "不错不错", "timestamp": time.time() - 1800, "user_id": "user_003"},
    {"text": "感觉一般般", "timestamp": time.time() - 1700, "user_id": "user_004"},
    {"text": "还好吧", "timestamp": time.time() - 1600, "user_id": "user_005"},
    {"text": "这游戏真的上瘾", "timestamp": time.time() - 1500, "user_id": "user_001"},
    {"text": "根本停不下来", "timestamp": time.time() - 1400, "user_id": "user_002"},
    {"text": "太好玩了！", "timestamp": time.time() - 1300, "user_id": "user_003"},
    {"text": "就是有点贵", "timestamp": time.time() - 1200, "user_id": "user_004"},
    {"text": "不过值这个价", "timestamp": time.time() - 1100, "user_id": "user_004"},
    {"text": "买了不亏", "timestamp": time.time() - 1000, "user_id": "user_005"},
    {"text": "香啊", "timestamp": time.time() - 900, "user_id": "user_001"},
    {"text": "真香警告", "timestamp": time.time() - 800, "user_id": "user_002"},
    {"text": "哈哈哈哈哈", "timestamp": time.time() - 700, "user_id": "user_003"},
    {"text": "笑死我了", "timestamp": time.time() - 600, "user_id": "user_004"},
    {"text": "这个玩家太搞笑了", "timestamp": time.time() - 500, "user_id": "user_005"},
    {"text": "太逗了", "timestamp": time.time() - 400, "user_id": "user_001"},
    {"text": "哈哈哈哈哈哈", "timestamp": time.time() - 300, "user_id": "user_002"},
    {"text": "这个操作绝了", "timestamp": time.time() - 200, "user_id": "user_003"},
    {"text": "牛逼", "timestamp": time.time() - 100, "user_id": "user_004"},
    {"text": "太强了", "timestamp": time.time() - 50, "user_id": "user_005"},
    {"text": "继续加油", "timestamp": time.time(), "user_id": "user_001"},
]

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


def demo_batch_processing():
    print("\n" + "=" * 60)
    print("Demo 1: 批量历史数据分析")
    print("=" * 60)
    
    text_processor = TextProcessor()
    
    batch_processor = BatchProcessor(text_processor)
    
    texts = [d["text"] for d in SAMPLE_DANMAKUS]
    timestamps = [d["timestamp"] for d in SAMPLE_DANMAKUS]
    
    print("\n处理样本弹幕数据...")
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
        print(time_series[["timestamp", "danmaku_count", "average_score", 
                           "positive_ratio", "negative_ratio"]].head())
    except ValueError as e:
        print(f"时间序列分析跳过: {e}")
    
    print("\n" + "-" * 60)
    print("导出结果...")
    csv_path = batch_processor.export_results(
        f"{OUTPUT_DIR}/batch_results.csv",
        format="csv"
    )
    print(f"结果已导出到: {csv_path}")
    
    return batch_processor, statistics, time_series if 'time_series' in locals() else None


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


def demo_stream_processing(bert_model=None):
    print("\n" + "=" * 60)
    print("Demo 2: 实时弹幕流处理")
    print("=" * 60)
    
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
        
        print(f"  [{emotion.upper():8s}] 分数: {score:+.3f}{intensity_info} | {result['text'][:30]}...")
    
    stream_processor.add_callback(my_callback)
    
    print("\n开始模拟弹幕流（延迟0.3秒/条）...\n")
    
    import threading
    stop_event = threading.Event()
    
    thread = stream_processor.start_simulated_stream(
        SAMPLE_DANMAKUS,
        delay=0.3,
        on_complete=lambda: stop_event.set()
    )
    
    timeout = 30
    wait_count = 0
    while not stop_event.is_set() and wait_count < timeout * 10:
        time.sleep(0.1)
        wait_count += 1
    
    print("\n" + "-" * 60)
    print("实时流处理统计：")
    stats = stream_processor.stats
    print(f"  总处理数: {stats['total_processed']}")
    print(f"  情感计数: {stats['emotion_counts']}")
    print(f"  平均分数: {stats['average_score']:.3f}")
    
    distribution = stream_processor.get_emotion_distribution()
    print(f"  情感分布: {distribution}")
    
    print("\n" + "-" * 60)
    print("最近5条弹幕的情感：")
    recent = stream_processor.get_recent_emotions(n=5)
    for r in recent:
        intensity_str = ""
        if r.get("model_prediction"):
            intensity = r["model_prediction"].get("intensity", 0.0)
            intensity_str = f" (强度: {intensity:.1f}%)"
        print(f"  [{r['final_emotion']}] {r['text'][:20]}...{intensity_str}")
    
    return stream_processor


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


def main():
    print("=" * 60)
    print("弹幕情感分析系统 - 演示程序")
    print(f"版本: 2.0.0 (支持 BERT 情感分类)")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    print("\n系统功能介绍：")
    print("  1. jieba分词 + 情感词典进行文本预处理")
    print("  2. 【新增】BERT 预训练模型情感分类 (替代 LSTM)")
    print("  3. 【新增】情感强度量化 (0-100%)")
    print("  4. 支持实时弹幕流接入和批量历史数据分析")
    print("  5. 输出情感倾向分类、情感强度曲线、弹幕情感热力图")
    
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
    
    batch_processor, statistics, time_series = demo_batch_processing()
    
    bert_model, bert_results = demo_bert_sentiment()
    
    stream_processor = demo_stream_processing(bert_model)
    
    output_files = demo_visualization(batch_processor, statistics, time_series)
    
    print("\n" + "=" * 60)
    print("演示完成！")
    print("=" * 60)
    
    print("\n你可以：")
    print("  1. 查看 output/ 目录下生成的可视化图表")
    print("  2. 运行 pip install -r requirements.txt 安装所有依赖")
    print("  3. 【推荐】安装 BERT 依赖: pip install torch transformers")
    print("  4. 使用自己的弹幕数据进行分析")
    
    print("\n情感强度量化说明:")
    print("  - 0% ~ 30%: 非常消极")
    print("  - 30% ~ 45%: 消极")
    print("  - 45% ~ 55%: 中性")
    print("  - 55% ~ 70%: 积极")
    print("  - 70% ~ 100%: 非常积极")


if __name__ == "__main__":
    main()
