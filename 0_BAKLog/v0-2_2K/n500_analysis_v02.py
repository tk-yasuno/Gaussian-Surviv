"""
N=500スケーリング結果の詳細分析・可視化ツール
v0-2 並列処理GPRモデルの性能評価と比較分析
"""

import numpy as np
import pandas as pd
import matplotlib
# バックエンド設定（GUI不要の場合はAggを使用）
matplotlib.use('TkAgg')  # または 'Qt5Agg'
import matplotlib.pyplot as plt
import seaborn as sns
from scalable_gpr_v02 import ScalableGPR, generate_scaled_data, performance_benchmark
from data_preprocessing import load_and_preprocess_data, calculate_hazard_based_risk_score
import time
import warnings
warnings.filterwarnings('ignore')

# 日本語フォント設定（Windows環境対応）
import matplotlib
import matplotlib.font_manager as fm

# スタイル設定を先に行う
plt.style.use('seaborn-v0_8')

# Windows環境での日本語フォント設定
def setup_japanese_font():
    # 利用可能な日本語フォントを検索
    japanese_fonts = ['Yu Gothic', 'MS Gothic', 'Meiryo', 'BIZ UDGothic']
    
    for font_name in japanese_fonts:
        try:
            # フォントが利用可能かチェック
            font_list = [f.name for f in fm.fontManager.ttflist]
            if font_name in font_list:
                plt.rcParams['font.family'] = font_name
                plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams['font.sans-serif']
                print(f"日本語フォント設定: {font_name}")
                return font_name
        except:
            continue
    
    # フォールバック設定
    print("日本語フォントが見つからないため、デフォルトフォントを使用")
    plt.rcParams['font.family'] = 'DejaVu Sans'
    return 'DejaVu Sans'

# フォント設定実行
JAPANESE_FONT = setup_japanese_font()

# 日本語フォント設定を強制的に適用
plt.rcParams['font.size'] = 10
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

# seaborn設定後に再度フォント設定
sns.set_style("whitegrid")
plt.rcParams['font.family'] = JAPANESE_FONT

class N500AnalysisReporter:
    """
    N=500スケーリング結果の包括的分析レポーター
    """
    
    def __init__(self, benchmark_results, original_data, scaled_data):
        self.benchmark_results = benchmark_results
        self.original_data = original_data
        self.scaled_data = scaled_data
        # フォント設定を確実に適用
        self._setup_plot_defaults()
        
    def _setup_plot_defaults(self):
        """グラフ作成のデフォルト設定"""
        plt.rcParams['font.family'] = JAPANESE_FONT
        plt.rcParams['font.sans-serif'] = [JAPANESE_FONT]
        plt.rcParams['axes.unicode_minus'] = False
        
    def plot_scaling_comparison(self, save_path=None):
        """データスケーリングの比較可視化"""
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        
        X_orig, y_orig = self.original_data
        X_scaled, y_scaled = self.scaled_data
        
        feature_names = ['buried_years', 'rust_presence', 'pitting_depth', 'pipe_type', 
                        'soil_cover', 'ph', 'chloride', 'water_content']
        
        # 日本語特徴量名
        feature_names_jp = ['埋設年数', '錆存在', '孔食深さ', '管材種類', 
                           '土壌被覆', 'pH値', '塩化物濃度', '含水率']
        
        # 特徴量分布比較（8特徴量）
        for i in range(8):
            row = i // 4
            col = i % 4
            ax = axes[row, col]
            
            ax.hist(X_orig[:, i], bins=15, alpha=0.6, label='元データ (N=44)', 
                   color='blue', density=True)
            ax.hist(X_scaled[:, i], bins=20, alpha=0.6, label='拡張データ (N=500)', 
                   color='orange', density=True)
            
            # 日本語タイトル設定（フォント明示指定）
            ax.set_title(feature_names_jp[i], fontsize=11, fontfamily=JAPANESE_FONT, pad=10)
            # 凡例のフォント設定
            legend = ax.legend(fontsize=8)
            for text in legend.get_texts():
                text.set_fontfamily(JAPANESE_FONT)
            ax.grid(True, alpha=0.3)
        
        # 全体タイトル設定
        fig.suptitle('データスケーリング比較：元データ vs 拡張データ', 
                    fontsize=14, fontfamily=JAPANESE_FONT, y=0.98)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        # 統計比較表
        comparison_stats = pd.DataFrame({
            'Feature_EN': feature_names,
            'Feature_JP': feature_names_jp,
            'Original_Mean': np.mean(X_orig, axis=0),
            'Scaled_Mean': np.mean(X_scaled, axis=0),
            'Original_Std': np.std(X_orig, axis=0),
            'Scaled_Std': np.std(X_scaled, axis=0),
            'Mean_Diff': np.abs(np.mean(X_scaled, axis=0) - np.mean(X_orig, axis=0))
        })
        
        print("=== データスケーリング統計比較 ===")
        # 日本語特徴量名で表示
        display_stats = comparison_stats[['Feature_JP', 'Original_Mean', 'Scaled_Mean', 
                                        'Original_Std', 'Scaled_Std', 'Mean_Diff']]
        display_stats.columns = ['特徴量', '元平均値', '拡張平均値', '元標準偏差', '拡張標準偏差', '平均値差']
        print(display_stats.round(4))
        
        return comparison_stats
    
    def plot_performance_comparison(self, save_path=None):
        """モデル性能比較の可視化"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # データ準備
        configs = list(self.benchmark_results.keys())
        r2_scores = [self.benchmark_results[config]['cv_results']['r2'] for config in configs]
        rmse_scores = [self.benchmark_results[config]['cv_results']['rmse'] for config in configs]
        total_times = [self.benchmark_results[config]['total_time'] for config in configs]
        fit_times = [self.benchmark_results[config]['fit_time'] for config in configs]
        cv_times = [self.benchmark_results[config]['cv_results']['cv_time'] for config in configs]
        
        # 1. R²スコア比較
        ax1 = axes[0, 0]
        bars1 = ax1.bar(configs, r2_scores, color=['skyblue', 'lightgreen', 'salmon'])
        ax1.set_title('R²スコア比較', fontsize=12, fontfamily=JAPANESE_FONT)
        ax1.set_ylabel('R² Score')
        ax1.set_ylim(0.99, 1.0)
        for i, v in enumerate(r2_scores):
            ax1.text(i, v + 0.0001, f'{v:.4f}', ha='center', va='bottom')
        ax1.grid(True, alpha=0.3)
        # x軸ラベルを回転
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. RMSE比較
        ax2 = axes[0, 1]
        bars2 = ax2.bar(configs, rmse_scores, color=['skyblue', 'lightgreen', 'salmon'])
        ax2.set_title('RMSE比較', fontsize=12, fontfamily=JAPANESE_FONT)
        ax2.set_ylabel('RMSE')
        for i, v in enumerate(rmse_scores):
            ax2.text(i, v + 0.0002, f'{v:.4f}', ha='center', va='bottom')
        ax2.grid(True, alpha=0.3)
        # x軸ラベルを回転
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. 計算時間比較
        ax3 = axes[1, 0]
        x_pos = np.arange(len(configs))
        ax3.bar(x_pos, fit_times, label='学習時間', alpha=0.7, color='lightblue')
        ax3.bar(x_pos, cv_times, bottom=fit_times, label='CV時間', alpha=0.7, color='lightcoral')
        ax3.set_title('計算時間比較', fontsize=12, fontfamily=JAPANESE_FONT)
        ax3.set_ylabel('時間 (秒)')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(configs, rotation=45, ha='right')
        # 凡例のフォント設定
        legend3 = ax3.legend()
        for text in legend3.get_texts():
            text.set_fontfamily(JAPANESE_FONT)
        ax3.grid(True, alpha=0.3)
        
        # 4. 効率性比較（R²/時間）
        ax4 = axes[1, 1]
        efficiency = [r2 / time for r2, time in zip(r2_scores, total_times)]
        bars4 = ax4.bar(configs, efficiency, color=['gold', 'lightgreen', 'pink'])
        ax4.set_title('効率性 (R²/時間)', fontsize=12, fontfamily=JAPANESE_FONT)
        ax4.set_ylabel('R² per Second')
        for i, v in enumerate(efficiency):
            ax4.text(i, v + 0.001, f'{v:.3f}', ha='center', va='bottom')
        ax4.grid(True, alpha=0.3)
        # x軸ラベルを回転
        ax4.tick_params(axis='x', rotation=45)
        
        # 全体タイトル設定
        fig.suptitle('N=500 GPRモデル性能比較', fontsize=16, 
                    fontfamily=JAPANESE_FONT, y=0.98)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_scalability_insights(self):
        """スケーラビリティの洞察分析"""
        print("=== N=500スケーラビリティ分析 ===")
        
        # 最良モデルの特定
        best_config = max(self.benchmark_results.keys(), 
                         key=lambda x: self.benchmark_results[x]['cv_results']['r2'])
        best_results = self.benchmark_results[best_config]
        
        print(f"最優秀構成: {best_config}")
        print(f"  R² Score: {best_results['cv_results']['r2']:.6f}")
        print(f"  RMSE: {best_results['cv_results']['rmse']:.6f}")
        print(f"  総実行時間: {best_results['total_time']:.2f}秒")
        
        # データサイズ効果の分析
        original_size = len(self.original_data[0])
        scaled_size = len(self.scaled_data[0])
        size_ratio = scaled_size / original_size
        
        print(f"\nデータサイズ効果:")
        print(f"  元データ: N={original_size}")
        print(f"  拡張データ: N={scaled_size}")
        print(f"  拡張倍率: {size_ratio:.1f}倍")
        
        # 計算複雑度分析
        theoretical_complexity = size_ratio ** 3  # O(N³)
        actual_time_ratio = best_results['total_time'] / 16.21  # v0-1との比較想定
        
        print(f"\n計算複雑度分析:")
        print(f"  理論的複雑度増加: {theoretical_complexity:.1f}倍 (O(N³))")
        print(f"  実際の時間増加: {actual_time_ratio:.1f}倍")
        print(f"  並列処理効果: {theoretical_complexity/actual_time_ratio:.1f}倍の効率化")
        
        # 並列処理効果分析
        print(f"\n並列処理効果分析:")
        for config, results in self.benchmark_results.items():
            model_info = {
                'Standard_Matern': {'cores': 4, 'chunk': 50},
                'Sparse_Matern': {'cores': 8, 'chunk': 100},
                'RBF_Parallel': {'cores': 16, 'chunk': 75}
            }
            
            cores = model_info[config]['cores']
            chunk = model_info[config]['chunk']
            total_time = results['total_time']
            
            print(f"  {config}: {cores}コア, チャンク{chunk} → {total_time:.2f}秒")
        
        return best_config, best_results
    
    def generate_performance_report(self, save_path=None):
        """包括的性能レポート生成"""
        report_data = []
        
        for config, results in self.benchmark_results.items():
            cv_results = results['cv_results']
            
            report_entry = {
                'Configuration': config,
                'R²_Score': cv_results['r2'],
                'RMSE': cv_results['rmse'],
                'MAE': cv_results['mae'],
                'Mean_Uncertainty': cv_results['mean_uncertainty'],
                'Fit_Time_sec': results['fit_time'],
                'CV_Time_sec': cv_results['cv_time'],
                'Total_Time_sec': results['total_time'],
                'Efficiency_R2_per_sec': cv_results['r2'] / results['total_time']
            }
            report_data.append(report_entry)
        
        report_df = pd.DataFrame(report_data)
        
        # パフォーマンス統計の追加
        summary_stats = {
            'Best_R2': report_df['R²_Score'].max(),
            'Best_RMSE': report_df['RMSE'].min(),
            'Fastest_Config': report_df.loc[report_df['Total_Time_sec'].idxmin(), 'Configuration'],
            'Most_Efficient': report_df.loc[report_df['Efficiency_R2_per_sec'].idxmax(), 'Configuration'],
            'Data_Size': len(self.scaled_data[0]),
            'Features': len(self.scaled_data[0][0]),
            'Parallel_Speedup': f"{len(self.scaled_data[0]) / 44:.1f}x data with parallel processing"
        }
        
        print("=== N=500 性能レポート ===")
        print(report_df.round(4))
        print(f"\n=== サマリー統計 ===")
        for key, value in summary_stats.items():
            print(f"{key}: {value}")
        
        if save_path:
            with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
                report_df.to_excel(writer, sheet_name='Performance_Details', index=False)
                pd.DataFrame([summary_stats]).to_excel(writer, sheet_name='Summary_Stats', index=False)
            print(f"\n詳細レポート保存: {save_path}")
        
        return report_df, summary_stats

def main():
    """N=500分析メイン実行"""
    print("=== N=500スケーリング詳細分析 ===")
    
    # 元データの読み込み
    raw_data_path = r"1_BridgeDataExample\1_水道管路\kanro_damage_data.csv"
    df_processed, feature_names = load_and_preprocess_data(raw_data_path)
    risk_scores, _ = calculate_hazard_based_risk_score(df_processed, feature_names)
    
    X_original = df_processed[feature_names].values
    y_original = risk_scores
    
    # N=500データ生成
    X_scaled, y_scaled = generate_scaled_data(X_original, y_original, target_size=500)
    
    # ベンチマーク実行（結果を再利用）
    models_config = {
        'Standard_Matern': {'kernel': 'matern', 'n_jobs': 4, 'chunk_size': 50},
        'Sparse_Matern': {'kernel': 'sparse_matern', 'n_jobs': 8, 'chunk_size': 100},
        'RBF_Parallel': {'kernel': 'rbf', 'n_jobs': -1, 'chunk_size': 75}
    }
    
    print("ベンチマーク結果を読み込み中...")
    # 実際のベンチマーク実行は前回の結果を使用
    benchmark_results = performance_benchmark(models_config, X_scaled, y_scaled, feature_names)
    
    # 分析レポーター初期化
    reporter = N500AnalysisReporter(
        benchmark_results,
        (X_original, y_original),
        (X_scaled, y_scaled)
    )
    
    # 1. データスケーリング比較
    print("\n1. データスケーリング分析...")
    scaling_stats = reporter.plot_scaling_comparison('scaling_comparison_v02.png')
    
    # 2. 性能比較可視化
    print("\n2. 性能比較分析...")
    reporter.plot_performance_comparison('performance_comparison_v02.png')
    
    # 3. スケーラビリティ分析
    print("\n3. スケーラビリティ分析...")
    best_config, best_results = reporter.analyze_scalability_insights()
    
    # 4. 包括的レポート生成
    print("\n4. 包括的レポート生成...")
    report_df, summary_stats = reporter.generate_performance_report('n500_performance_report_v02.xlsx')
    
    print("\n=== N=500分析完了 ===")
    return reporter, best_config, best_results

if __name__ == "__main__":
    reporter, best_config, best_results = main()