"""
N=6000スケーリング 並列処理性能評価 v03
超大規模データでの計算時間比較とボトルネック分析
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import seaborn as sns
from scalable_gpr_v02 import ScalableGPR, generate_scaled_data
from data_preprocessing import load_and_preprocess_data, calculate_hazard_based_risk_score
import time
import psutil
import warnings
warnings.filterwarnings('ignore')

# 日本語フォント設定
import matplotlib.font_manager as fm

def setup_japanese_font():
    japanese_fonts = ['Yu Gothic', 'MS Gothic', 'Meiryo', 'BIZ UDGothic']
    for font_name in japanese_fonts:
        try:
            font_list = [f.name for f in fm.fontManager.ttflist]
            if font_name in font_list:
                plt.rcParams['font.family'] = font_name
                plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams['font.sans-serif']
                return font_name
        except:
            continue
    return 'DejaVu Sans'

JAPANESE_FONT = setup_japanese_font()
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (16, 12)

class N6000ScalingAnalyzer:
    """
    N=6000スケーリング分析器
    """
    
    def __init__(self, original_data):
        self.original_data = original_data
        self.system_info = self._get_system_info()
        
    def _get_system_info(self):
        """システム情報取得"""
        return {
            'cpu_count': psutil.cpu_count(),
            'cpu_count_logical': psutil.cpu_count(logical=True),
            'memory_gb': psutil.virtual_memory().total / (1024**3)
        }
    
    def generate_n6000_benchmark(self):
        """N=6000データ生成とベンチマーク"""
        print("=== N=6000 大規模スケーリング評価 ===")
        print(f"システム情報:")
        print(f"  物理CPU: {self.system_info['cpu_count']}コア")
        print(f"  論理CPU: {self.system_info['cpu_count_logical']}コア")
        print(f"  メモリ: {self.system_info['memory_gb']:.1f}GB")
        
        X_orig, y_orig = self.original_data
        
        # N=6000データ生成
        start_time = time.time()
        X_6000, y_6000 = generate_scaled_data(X_orig, y_orig, target_size=6000)
        data_gen_time = time.time() - start_time
        
        print(f"\nデータ生成時間: {data_gen_time:.2f}秒")
        print(f"データサイズ: {X_6000.shape}")
        
        # 並列処理構成の定義
        parallel_configs = {
            'Light_4core': {'kernel': 'matern', 'n_jobs': 4, 'chunk_size': 100},
            'Medium_8core': {'kernel': 'matern', 'n_jobs': 8, 'chunk_size': 200},
            'Heavy_16core': {'kernel': 'matern', 'n_jobs': 16, 'chunk_size': 300},
            'Max_parallel': {'kernel': 'matern', 'n_jobs': -1, 'chunk_size': 500},
        }
        
        results = {}
        
        for config_name, config in parallel_configs.items():
            print(f"\n=== {config_name} 構成テスト ===")
            print(f"並列度: {config['n_jobs']}コア, チャンク: {config['chunk_size']}")
            
            try:
                # メモリ使用量モニタリング開始
                process = psutil.Process()
                initial_memory = process.memory_info().rss / (1024**2)  # MB
                
                # GPRモデル作成と学習
                start_time = time.time()
                
                gpr = ScalableGPR(
                    kernel_type=config['kernel'],
                    n_jobs=config['n_jobs'],
                    chunk_size=config['chunk_size']
                )
                
                # 学習実行
                gpr.fit(X_6000, y_6000)
                fit_time = time.time() - start_time
                
                # メモリ使用量チェック
                peak_memory = process.memory_info().rss / (1024**2)  # MB
                memory_used = peak_memory - initial_memory
                
                # 予測性能評価（サンプルのみ）
                pred_start = time.time()
                sample_indices = np.random.choice(len(X_6000), size=100, replace=False)
                X_sample = X_6000[sample_indices]
                
                # ScalableGPRのgprオブジェクトを直接使用
                if hasattr(gpr, 'gpr') and gpr.gpr is not None:
                    # 正規化されたデータで予測
                    X_sample_scaled = gpr.scaler_X.transform(X_sample)
                    y_pred, y_std = gpr.gpr.predict(X_sample_scaled, return_std=True)
                    pred_time = time.time() - pred_start
                else:
                    pred_time = 0.0
                    print("    予測メソッドが利用できません")
                
                # 結果記録
                results[config_name] = {
                    'fit_time': fit_time,
                    'pred_time_per_100': pred_time,
                    'memory_used_mb': memory_used,
                    'peak_memory_mb': peak_memory,
                    'config': config,
                    'success': True
                }
                
                print(f"  学習時間: {fit_time:.2f}秒")
                print(f"  予測時間(100サンプル): {pred_time:.4f}秒")
                print(f"  メモリ使用量: {memory_used:.1f}MB")
                print(f"  ピークメモリ: {peak_memory:.1f}MB")
                
            except Exception as e:
                print(f"  エラー発生: {str(e)}")
                results[config_name] = {
                    'fit_time': None,
                    'pred_time_per_100': None,
                    'memory_used_mb': None,
                    'peak_memory_mb': None,
                    'config': config,
                    'success': False,
                    'error': str(e)
                }
        
        return results, X_6000, y_6000
    
    def theoretical_complexity_analysis(self, results):
        """理論的計算複雑度分析"""
        print("\n=== 理論的計算複雑度分析 ===")
        
        # データサイズ比較
        sizes = [44, 500, 6000]
        size_ratios = [s/44 for s in sizes]
        theoretical_times = [r**3 for r in size_ratios]  # O(N³)
        
        print("データサイズ効果 (理論値):")
        for i, (size, ratio, theory_time) in enumerate(zip(sizes, size_ratios, theoretical_times)):
            print(f"  N={size}: {ratio:.1f}倍データ → {theory_time:.1f}倍計算時間 (理論)")
        
        # 実測値との比較（成功した構成のみ）
        successful_results = {k: v for k, v in results.items() if v['success']}
        
        if successful_results:
            print(f"\n実測値 (N=6000):")
            for config_name, result in successful_results.items():
                fit_time = result['fit_time']
                # N=500時の時間を15秒と仮定
                estimated_n500_time = 15.0
                actual_ratio = fit_time / estimated_n500_time if fit_time else 0
                efficiency = (12**3) / actual_ratio if actual_ratio > 0 else 0  # 6000/500 = 12
                
                print(f"  {config_name}: {fit_time:.1f}秒 (N=500比: {actual_ratio:.1f}倍)")
                print(f"    並列化効率: {efficiency:.1f}倍効率化")
        
        return {
            'theoretical': theoretical_times,
            'sizes': sizes,
            'size_ratios': size_ratios
        }
    
    def plot_scaling_performance(self, results, save_path=None):
        """スケーリング性能の可視化"""
        successful_results = {k: v for k, v in results.items() if v['success']}
        
        if not successful_results:
            print("成功した構成がないため、グラフを作成できません")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        configs = list(successful_results.keys())
        fit_times = [successful_results[k]['fit_time'] for k in configs]
        memory_usage = [successful_results[k]['memory_used_mb'] for k in configs]
        n_jobs = [successful_results[k]['config']['n_jobs'] if successful_results[k]['config']['n_jobs'] != -1 
                 else psutil.cpu_count() for k in configs]
        chunk_sizes = [successful_results[k]['config']['chunk_size'] for k in configs]
        
        # 1. 学習時間比較
        ax1 = axes[0, 0]
        bars1 = ax1.bar(configs, fit_times, color='skyblue')
        ax1.set_title('N=6000 学習時間比較', fontsize=12, fontfamily=JAPANESE_FONT)
        ax1.set_ylabel('学習時間 (秒)', fontfamily=JAPANESE_FONT)
        ax1.tick_params(axis='x', rotation=45)
        for i, v in enumerate(fit_times):
            ax1.text(i, v + max(fit_times)*0.01, f'{v:.1f}s', ha='center', va='bottom')
        ax1.grid(True, alpha=0.3)
        
        # 2. メモリ使用量
        ax2 = axes[0, 1]
        bars2 = ax2.bar(configs, memory_usage, color='lightgreen')
        ax2.set_title('メモリ使用量比較', fontsize=12, fontfamily=JAPANESE_FONT)
        ax2.set_ylabel('メモリ使用量 (MB)', fontfamily=JAPANESE_FONT)
        ax2.tick_params(axis='x', rotation=45)
        for i, v in enumerate(memory_usage):
            ax2.text(i, v + max(memory_usage)*0.01, f'{v:.0f}MB', ha='center', va='bottom')
        ax2.grid(True, alpha=0.3)
        
        # 3. 並列度 vs 性能
        ax3 = axes[1, 0]
        scatter = ax3.scatter(n_jobs, fit_times, c=chunk_sizes, s=100, cmap='viridis')
        ax3.set_title('並列度 vs 学習時間', fontsize=12, fontfamily=JAPANESE_FONT)
        ax3.set_xlabel('並列コア数', fontfamily=JAPANESE_FONT)
        ax3.set_ylabel('学習時間 (秒)', fontfamily=JAPANESE_FONT)
        ax3.grid(True, alpha=0.3)
        
        # カラーバー追加
        cbar = plt.colorbar(scatter, ax=ax3)
        cbar.set_label('チャンクサイズ', fontfamily=JAPANESE_FONT)
        
        # 4. 効率性指標
        ax4 = axes[1, 1]
        efficiency = [6000 / (t * cores) for t, cores in zip(fit_times, n_jobs)]
        bars4 = ax4.bar(configs, efficiency, color='salmon')
        ax4.set_title('並列処理効率性', fontsize=12, fontfamily=JAPANESE_FONT)
        ax4.set_ylabel('効率性 (サンプル/秒/コア)', fontfamily=JAPANESE_FONT)
        ax4.tick_params(axis='x', rotation=45)
        for i, v in enumerate(efficiency):
            ax4.text(i, v + max(efficiency)*0.01, f'{v:.1f}', ha='center', va='bottom')
        ax4.grid(True, alpha=0.3)
        
        # 全体タイトル
        fig.suptitle('N=6000 並列処理スケーリング性能分析', 
                    fontsize=16, fontfamily=JAPANESE_FONT, y=0.98)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_scaling_report(self, results, complexity_analysis, save_path=None):
        """スケーリングレポート生成"""
        
        # 成功した構成の詳細レポート
        successful_results = {k: v for k, v in results.items() if v['success']}
        failed_results = {k: v for k, v in results.items() if not v['success']}
        
        report_data = []
        for config_name, result in successful_results.items():
            config = result['config']
            actual_cores = config['n_jobs'] if config['n_jobs'] != -1 else psutil.cpu_count()
            
            report_data.append({
                'Configuration': config_name,
                'Cores': actual_cores,
                'Chunk_Size': config['chunk_size'],
                'Fit_Time_sec': result['fit_time'],
                'Memory_Used_MB': result['memory_used_mb'],
                'Peak_Memory_MB': result['peak_memory_mb'],
                'Pred_Time_per_100': result['pred_time_per_100'],
                'Efficiency_samples_per_sec_per_core': 6000 / (result['fit_time'] * actual_cores)
            })
        
        report_df = pd.DataFrame(report_data)
        
        print("\n=== N=6000 スケーリング性能レポート ===")
        print(report_df.round(3))
        
        # 失敗した構成
        if failed_results:
            print(f"\n=== 失敗した構成 ===")
            for config_name, result in failed_results.items():
                print(f"{config_name}: {result.get('error', '不明なエラー')}")
        
        # 推奨構成
        if successful_results:
            best_time = min([r['fit_time'] for r in successful_results.values()])
            best_config = [k for k, v in successful_results.items() if v['fit_time'] == best_time][0]
            
            best_memory = min([r['memory_used_mb'] for r in successful_results.values()])
            memory_efficient = [k for k, v in successful_results.items() if v['memory_used_mb'] == best_memory][0]
            
            print(f"\n=== 推奨構成 ===")
            print(f"最速構成: {best_config} ({best_time:.1f}秒)")
            print(f"省メモリ構成: {memory_efficient} ({successful_results[memory_efficient]['memory_used_mb']:.1f}MB)")
        
        # Excel保存
        if save_path:
            with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
                report_df.to_excel(writer, sheet_name='N6000_Performance', index=False)
                
                # システム情報シート
                system_df = pd.DataFrame([self.system_info])
                system_df.to_excel(writer, sheet_name='System_Info', index=False)
                
                # 理論分析シート
                theory_df = pd.DataFrame({
                    'Data_Size': complexity_analysis['sizes'],
                    'Size_Ratio': complexity_analysis['size_ratios'], 
                    'Theoretical_Time_Ratio': complexity_analysis['theoretical']
                })
                theory_df.to_excel(writer, sheet_name='Theoretical_Analysis', index=False)
            
            print(f"\n詳細レポート保存: {save_path}")
        
        return report_df

def main():
    """N=6000スケーリング分析メイン実行"""
    print("=== N=6000 大規模スケーリング分析開始 ===")
    
    # 元データ読み込み
    raw_data_path = r"1_BridgeDataExample\1_水道管路\kanro_damage_data.csv"
    df_processed, feature_names = load_and_preprocess_data(raw_data_path)
    risk_scores, _ = calculate_hazard_based_risk_score(df_processed, feature_names)
    
    X_original = df_processed[feature_names].values
    y_original = risk_scores
    
    # 分析器初期化
    analyzer = N6000ScalingAnalyzer((X_original, y_original))
    
    # N=6000ベンチマーク実行
    results, X_6000, y_6000 = analyzer.generate_n6000_benchmark()
    
    # 理論的複雑度分析
    complexity_analysis = analyzer.theoretical_complexity_analysis(results)
    
    # 性能可視化
    analyzer.plot_scaling_performance(results, 'n6000_scaling_performance_v03.png')
    
    # レポート生成
    report_df = analyzer.generate_scaling_report(
        results, complexity_analysis, 'n6000_scaling_report_v03.xlsx'
    )
    
    print("\n=== N=6000 分析完了 ===")
    return analyzer, results, complexity_analysis

if __name__ == "__main__":
    analyzer, results, complexity_analysis = main()