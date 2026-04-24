import os
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from config.settings import OUTPUT_DIR, VISUALIZATION, EMOTION_CLASSES

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.patches import Rectangle
    from matplotlib.colors import LinearSegmentedColormap
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Matplotlib not available. Visualization functionality will be limited.")

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False
    print("Seaborn not available. Some visualizations may be limited.")


class EmotionVisualizer:
    def __init__(self, output_dir: str = None):
        self.output_dir = output_dir or OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.figure_size = VISUALIZATION.get("figure_size", (12, 8))
        self.dpi = VISUALIZATION.get("dpi", 100)
        self.heatmap_gradient = VISUALIZATION.get("heatmap_gradient", "RdYlGn_r")
        self.line_colors = VISUALIZATION.get("line_colors", {
            "positive": "#2ecc71",
            "neutral": "#95a5a6",
            "negative": "#e74c3c"
        })
        
        if MATPLOTLIB_AVAILABLE:
            self._setup_style()

    def _setup_style(self):
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
        plt.rcParams["axes.unicode_minus"] = False
        plt.rcParams["figure.dpi"] = self.dpi
        plt.rcParams["figure.figsize"] = self.figure_size

    def plot_emotion_curve(self, time_series_df: pd.DataFrame,
                            save_path: str = None,
                            show_score: bool = True) -> str:
        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError("Matplotlib is required for plotting")
        
        fig, ax1 = plt.subplots(figsize=self.figure_size)
        
        if "timestamp" in time_series_df.columns:
            time_series_df = time_series_df.copy()
            time_series_df["timestamp"] = pd.to_datetime(time_series_df["timestamp"])
            time_series_df.set_index("timestamp", inplace=True)
        
        x = range(len(time_series_df))
        x_labels = time_series_df.index if hasattr(time_series_df.index, "__iter__") else x
        
        pos_ratios = time_series_df.get("positive_ratio", time_series_df.get("positive_mean", []))
        neg_ratios = time_series_df.get("negative_ratio", time_series_df.get("negative_mean", []))
        neu_ratios = time_series_df.get("neutral_ratio", time_series_df.get("neutral_mean", []))
        
        ax1.fill_between(x, pos_ratios, alpha=0.3, color=self.line_colors["positive"])
        ax1.plot(x, pos_ratios, label="Positive", color=self.line_colors["positive"], 
                 linewidth=2, marker="o", markersize=4)
        
        ax1.fill_between(x, neg_ratios, alpha=0.3, color=self.line_colors["negative"])
        ax1.plot(x, neg_ratios, label="Negative", color=self.line_colors["negative"], 
                 linewidth=2, marker="s", markersize=4)
        
        ax1.fill_between(x, neu_ratios, alpha=0.2, color=self.line_colors["neutral"])
        ax1.plot(x, neu_ratios, label="Neutral", color=self.line_colors["neutral"], 
                 linewidth=2, marker="^", markersize=4)
        
        ax1.set_xlabel("Time")
        ax1.set_ylabel("Ratio")
        ax1.set_title("Emotion Distribution Over Time")
        ax1.legend(loc="upper left")
        ax1.grid(True, alpha=0.3)
        
        if show_score and "average_score" in time_series_df.columns:
            ax2 = ax1.twinx()
            avg_scores = time_series_df["average_score"]
            ax2.plot(x, avg_scores, label="Emotion Score", color="#3498db", 
                     linewidth=1.5, linestyle="--")
            ax2.set_ylabel("Emotion Score", color="#3498db")
            ax2.tick_params(axis="y", labelcolor="#3498db")
            
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(self.output_dir, f"emotion_curve_{timestamp}.png")
        
        plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        
        return save_path

    def plot_heatmap(self, results: List[Dict],
                     grid_size: Tuple[int, int] = (24, 7),
                     save_path: str = None) -> str:
        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError("Matplotlib is required for plotting")
        
        rows, cols = grid_size
        heatmap_data = np.zeros((rows, cols))
        count_data = np.zeros((rows, cols))
        
        for result in results:
            timestamp = result.get("timestamp")
            if timestamp is None:
                continue
            
            try:
                dt = pd.to_datetime(timestamp)
                hour = dt.hour
                weekday = dt.weekday()
                
                if 0 <= hour < rows and 0 <= weekday < cols:
                    if "processed" in result:
                        score = result["processed"]["emotion_score"]
                    elif "emotion_score" in result:
                        score = result["emotion_score"]
                    else:
                        score = 0.0
                    heatmap_data[hour, weekday] += score
                    count_data[hour, weekday] += 1
            except:
                continue
        
        with np.errstate(divide="ignore", invalid="ignore"):
            avg_heatmap = np.where(count_data > 0, heatmap_data / count_data, 0)
        
        fig, ax = plt.subplots(figsize=self.figure_size)
        
        if SEABORN_AVAILABLE:
            sns.heatmap(
                avg_heatmap,
                cmap=self.heatmap_gradient,
                center=0,
                ax=ax,
                cbar_kws={"label": "Emotion Score"},
                annot=False,
                fmt=".2f",
                linewidths=0.5
            )
        else:
            im = ax.imshow(
                avg_heatmap,
                cmap=self.heatmap_gradient,
                vmin=-1,
                vmax=1,
                aspect="auto"
            )
            plt.colorbar(im, ax=ax, label="Emotion Score")
        
        ax.set_xlabel("Weekday")
        ax.set_ylabel("Hour of Day")
        ax.set_title("Danmaku Emotion Heatmap by Time")
        
        weekday_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        ax.set_xticks(np.arange(cols) + 0.5)
        ax.set_xticklabels(weekday_labels[:cols])
        ax.set_yticks(np.arange(0, rows, 3) + 0.5)
        ax.set_yticklabels([f"{h}:00" for h in range(0, rows, 3)])
        
        plt.tight_layout()
        
        if save_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(self.output_dir, f"emotion_heatmap_{timestamp}.png")
        
        plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        
        return save_path

    def plot_emotion_distribution(self, statistics: Dict,
                                   save_path: str = None) -> str:
        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError("Matplotlib is required for plotting")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        ax1 = axes[0]
        distribution = statistics.get("emotion_distribution", {})
        labels = []
        sizes = []
        colors = []
        
        for cls in EMOTION_CLASSES:
            if cls in distribution:
                labels.append(cls.capitalize())
                sizes.append(distribution[cls]["ratio"] * 100)
                colors.append(self.line_colors[cls])
        
        wedges, texts, autotexts = ax1.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct="%1.1f%%",
            startangle=90,
            shadow=True
        )
        ax1.set_title("Emotion Class Distribution")
        ax1.axis("equal")
        
        ax2 = axes[1]
        stats_text = (
            f"Total Danmaku: {statistics.get('total_count', 0)}\n"
            f"Average Score: {statistics.get('average_score', 0):.3f}\n"
            f"Score Std Dev: {statistics.get('score_std', 0):.3f}\n"
            f"Min Score: {statistics.get('min_score', 0):.3f}\n"
            f"Max Score: {statistics.get('max_score', 0):.3f}"
        )
        
        ax2.text(0.1, 0.5, stats_text, fontsize=12, verticalalignment="center",
                 transform=ax2.transAxes, bbox=dict(boxstyle="round", facecolor="#f0f0f0", alpha=0.8))
        ax2.set_title("Statistics Summary")
        ax2.axis("off")
        
        plt.tight_layout()
        
        if save_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(self.output_dir, f"emotion_distribution_{timestamp}.png")
        
        plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        
        return save_path

    def plot_score_histogram(self, results: List[Dict],
                              save_path: str = None,
                              bins: int = 20) -> str:
        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError("Matplotlib is required for plotting")
        
        scores = []
        for r in results:
            if "processed" in r:
                scores.append(r["processed"]["emotion_score"])
            elif "emotion_score" in r:
                scores.append(r["emotion_score"])
            else:
                scores.append(0.0)
        
        fig, ax = plt.subplots(figsize=self.figure_size)
        
        if SEABORN_AVAILABLE:
            sns.histplot(scores, bins=bins, kde=True, ax=ax, color="#3498db")
        else:
            ax.hist(scores, bins=bins, edgecolor="black", color="#3498db", alpha=0.7)
            ax.axvline(x=0, color="gray", linestyle="--", linewidth=1.5)
        
        ax.set_xlabel("Emotion Score")
        ax.set_ylabel("Frequency")
        ax.set_title("Distribution of Emotion Scores")
        ax.grid(True, alpha=0.3)
        
        ax.axvspan(-1, -0.2, alpha=0.2, color=self.line_colors["negative"], label="Negative")
        ax.axvspan(-0.2, 0.2, alpha=0.2, color=self.line_colors["neutral"], label="Neutral")
        ax.axvspan(0.2, 1, alpha=0.2, color=self.line_colors["positive"], label="Positive")
        ax.legend()
        
        plt.tight_layout()
        
        if save_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(self.output_dir, f"score_histogram_{timestamp}.png")
        
        plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()
        
        return save_path

    def generate_report(self, results: List[Dict],
                        statistics: Dict,
                        time_series_df: pd.DataFrame = None,
                        save_dir: str = None) -> Dict[str, str]:
        output_files = {}
        
        output_files["distribution"] = self.plot_emotion_distribution(statistics)
        
        output_files["histogram"] = self.plot_score_histogram(results)
        
        if time_series_df is not None and len(time_series_df) > 0:
            output_files["curve"] = self.plot_emotion_curve(time_series_df)
        
        if any("timestamp" in r for r in results):
            output_files["heatmap"] = self.plot_heatmap(results)
        
        return output_files
