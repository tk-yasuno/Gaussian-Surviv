"""
水道管漏水リスク予測GPRモデル v0-2
N=500データスケーリング対応 + 並列処理最適化
"""

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from multiprocessing import Pool, cpu_count
import joblib
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import warnings
warnings.filterwarnings('ignore')

class ScalableGPR:
    """
    スケーラブルなGPRモデル（N=500対応）
    並列処理とメモリ効率化を実装
    """
    
    def __init__(self, kernel_type='matern', n_jobs=-1, chunk_size=50):
        """
        Args:
            kernel_type (str): カーネルタイプ
            n_jobs (int): 並列処理数（-1で全CPU使用）
            chunk_size (int): バッチ処理のチャンクサイズ
        """
        self.kernel_type = kernel_type
        self.n_jobs = n_jobs if n_jobs != -1 else cpu_count()
        self.chunk_size = chunk_size
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.gpr = None
        self.feature_names = None
        self.training_scores = {}
        
        print(f"並列処理設定: {self.n_jobs}コア使用")
        print(f"チャンクサイズ: {self.chunk_size}")
        
        self._setup_kernel()
    
    def _setup_kernel(self):
        """カーネル設定（大規模データ用に最適化）"""
        if self.kernel_type == 'rbf':
            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(0.1)
        elif self.kernel_type == 'matern':
            # Maternカーネル（nu=1.5で計算効率化）
            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(0.1)
        elif self.kernel_type == 'sparse_matern':
            # スパースマテルンカーネル（計算効率重視）
            kernel = ConstantKernel(0.5, (1e-3, 1e2)) * Matern(length_scale=0.5, nu=0.5) + WhiteKernel(0.05)
        else:
            raise ValueError(f"Unknown kernel type: {self.kernel_type}")
        
        # 大規模データ用GPR設定
        self.gpr = GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-6,  # 数値安定性向上
            n_restarts_optimizer=5,  # 計算時間短縮のため削減
            normalize_y=False,
            copy_X_train=False  # メモリ効率化
        )
    
    def fit(self, X, y, feature_names=None):
        """並列処理対応の学習"""
        start_time = time.time()
        
        self.feature_names = feature_names if feature_names else [f'Feature_{i}' for i in range(X.shape[1])]
        
        print(f"データサイズ: {X.shape}")
        print("データ正規化中...")
        
        # データ正規化
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()
        
        print("GPRモデル学習開始...")
        
        # メモリ効率化のためのサブサンプリング（必要に応じて）
        if len(X_scaled) > 1000:
            print("大規模データ検出: サブサンプリング実行")
            subsample_idx = np.random.choice(len(X_scaled), 1000, replace=False)
            X_train = X_scaled[subsample_idx]
            y_train = y_scaled[subsample_idx]
        else:
            X_train = X_scaled
            y_train = y_scaled
        
        # モデル学習
        self.gpr.fit(X_train, y_train)
        
        fit_time = time.time() - start_time
        print(f"学習完了時間: {fit_time:.2f}秒")
        
        # 学習性能評価
        y_pred_scaled, y_std_scaled = self.gpr.predict(X_scaled, return_std=True)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        y_std = y_std_scaled * self.scaler_y.scale_[0]
        
        self.training_scores = {
            'rmse': np.sqrt(mean_squared_error(y, y_pred)),
            'mae': mean_absolute_error(y, y_pred),
            'r2': r2_score(y, y_pred),
            'mean_uncertainty': np.mean(y_std),
            'fit_time': fit_time
        }
        
        print(f"学習データ性能:")
        for metric, score in self.training_scores.items():
            if metric != 'fit_time':
                print(f"  {metric.upper()}: {score:.4f}")
    
    def predict_batch(self, X, return_std=True, batch_size=None):
        """バッチ予測（メモリ効率化）"""
        if batch_size is None:
            batch_size = self.chunk_size
        
        X_scaled = self.scaler_X.transform(X)
        n_samples = len(X_scaled)
        
        y_pred_all = []
        y_std_all = [] if return_std else None
        
        print(f"バッチ予測実行: {n_samples}サンプルを{batch_size}バッチで処理")
        
        for i in range(0, n_samples, batch_size):
            end_idx = min(i + batch_size, n_samples)
            X_batch = X_scaled[i:end_idx]
            
            if return_std:
                y_pred_batch, y_std_batch = self.gpr.predict(X_batch, return_std=True)
                y_std_all.extend(y_std_batch)
            else:
                y_pred_batch = self.gpr.predict(X_batch, return_std=False)
            
            y_pred_all.extend(y_pred_batch)
        
        # スケール復元
        y_pred = self.scaler_y.inverse_transform(np.array(y_pred_all).reshape(-1, 1)).ravel()
        
        if return_std:
            y_std = np.array(y_std_all) * self.scaler_y.scale_[0]
            return y_pred, y_std
        else:
            return y_pred
    
    def cross_validate_parallel(self, X, y, cv_folds=5):
        """並列クロスバリデーション"""
        start_time = time.time()
        
        print(f"並列クロスバリデーション開始: {cv_folds}フォールド")
        print(f"使用CPU数: {self.n_jobs}")
        
        # K-Fold交差検証（LOOは大規模データには非効率）
        kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        # データ正規化
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()
        
        # 並列処理用のタスク作成
        tasks = []
        for fold_idx, (train_idx, test_idx) in enumerate(kfold.split(X_scaled)):
            task = {
                'fold_idx': fold_idx,
                'X_train': X_scaled[train_idx],
                'y_train': y_scaled[train_idx],
                'X_test': X_scaled[test_idx],
                'y_test': y_scaled[test_idx],
                'kernel': self.gpr.kernel
            }
            tasks.append(task)
        
        # 並列実行
        with ProcessPoolExecutor(max_workers=self.n_jobs) as executor:
            future_to_fold = {executor.submit(self._cv_fold_worker, task): task['fold_idx'] 
                             for task in tasks}
            
            results = {}
            for future in as_completed(future_to_fold):
                fold_idx = future_to_fold[future]
                try:
                    result = future.result()
                    results[fold_idx] = result
                    print(f"フォールド {fold_idx + 1} 完了")
                except Exception as exc:
                    print(f"フォールド {fold_idx + 1} でエラー: {exc}")
        
        # 結果集約
        y_true_all = []
        y_pred_all = []
        y_std_all = []
        
        for fold_idx in sorted(results.keys()):
            result = results[fold_idx]
            y_true_all.extend(result['y_true'])
            y_pred_all.extend(result['y_pred'])
            y_std_all.extend(result['y_std'])
        
        # スケール復元
        y_true_orig = self.scaler_y.inverse_transform(np.array(y_true_all).reshape(-1, 1)).ravel()
        y_pred_orig = self.scaler_y.inverse_transform(np.array(y_pred_all).reshape(-1, 1)).ravel()
        y_std_orig = np.array(y_std_all) * self.scaler_y.scale_[0]
        
        cv_time = time.time() - start_time
        
        cv_results = {
            'rmse': np.sqrt(mean_squared_error(y_true_orig, y_pred_orig)),
            'mae': mean_absolute_error(y_true_orig, y_pred_orig),
            'r2': r2_score(y_true_orig, y_pred_orig),
            'mean_uncertainty': np.mean(y_std_orig),
            'cv_time': cv_time,
            'y_true': y_true_orig,
            'y_pred': y_pred_orig,
            'y_std': y_std_orig
        }
        
        print(f"\nクロスバリデーション完了時間: {cv_time:.2f}秒")
        print(f"CV結果:")
        for metric in ['rmse', 'mae', 'r2', 'mean_uncertainty']:
            print(f"  {metric.upper()}: {cv_results[metric]:.4f}")
        
        return cv_results
    
    @staticmethod
    def _cv_fold_worker(task):
        """クロスバリデーション用ワーカー関数"""
        try:
            # 一時的なGPRモデル作成
            temp_gpr = GaussianProcessRegressor(
                kernel=task['kernel'],
                alpha=1e-6,
                n_restarts_optimizer=3,
                normalize_y=False
            )
            
            # 学習
            temp_gpr.fit(task['X_train'], task['y_train'])
            
            # 予測
            y_pred, y_std = temp_gpr.predict(task['X_test'], return_std=True)
            
            return {
                'y_true': task['y_test'],
                'y_pred': y_pred,
                'y_std': y_std
            }
        except Exception as e:
            print(f"ワーカーエラー: {e}")
            return None

def generate_scaled_data(original_X, original_y, target_size=500, noise_level=0.05):
    """
    N=44から N=500 への合成データ生成
    """
    print(f"データスケーリング: {len(original_X)} → {target_size}")
    
    # 元データの統計情報
    feature_means = np.mean(original_X, axis=0)
    feature_stds = np.std(original_X, axis=0)
    feature_mins = np.min(original_X, axis=0)
    feature_maxs = np.max(original_X, axis=0)
    
    # 合成データ生成
    np.random.seed(42)
    
    # 既存データをベースにガウシアンノイズを追加
    n_repeats = target_size // len(original_X) + 1
    scaled_X = np.tile(original_X, (n_repeats, 1))[:target_size]
    scaled_y = np.tile(original_y, n_repeats)[:target_size]
    
    # ノイズ追加（特徴量ごとの分布を維持）
    for i in range(scaled_X.shape[1]):
        noise = np.random.normal(0, feature_stds[i] * noise_level, target_size)
        scaled_X[:, i] += noise
        # 範囲制限
        scaled_X[:, i] = np.clip(scaled_X[:, i], feature_mins[i], feature_maxs[i])
    
    # yにもわずかなノイズ追加
    y_noise = np.random.normal(0, np.std(original_y) * noise_level, target_size)
    scaled_y += y_noise
    scaled_y = np.clip(scaled_y, 0, 1)  # リスクスコアは0-1範囲
    
    print(f"合成データ生成完了: {scaled_X.shape}")
    print(f"元データとの統計比較:")
    print(f"  X平均値差: {np.mean(np.abs(np.mean(scaled_X, axis=0) - feature_means)):.4f}")
    print(f"  y平均値差: {np.abs(np.mean(scaled_y) - np.mean(original_y)):.4f}")
    
    return scaled_X, scaled_y

def performance_benchmark(models_config, X, y, feature_names):
    """
    複数モデル構成の性能ベンチマーク
    """
    results = {}
    
    for config_name, config in models_config.items():
        print(f"\n=== {config_name} ベンチマーク ===")
        
        model = ScalableGPR(
            kernel_type=config['kernel'],
            n_jobs=config.get('n_jobs', -1),
            chunk_size=config.get('chunk_size', 50)
        )
        
        # 学習
        start_time = time.time()
        model.fit(X, y, feature_names)
        fit_time = time.time() - start_time
        
        # クロスバリデーション
        cv_results = model.cross_validate_parallel(X, y, cv_folds=5)
        
        results[config_name] = {
            'model': model,
            'cv_results': cv_results,
            'fit_time': fit_time,
            'total_time': fit_time + cv_results['cv_time']
        }
        
        print(f"総実行時間: {results[config_name]['total_time']:.2f}秒")
    
    return results

def main():
    """v0-2メイン実行"""
    print("=== 水道管漏水リスク予測GPRモデル v0-2 ===")
    print("N=500スケーリング + 並列処理対応")
    
    # 元データの読み込み
    from data_preprocessing import load_and_preprocess_data, calculate_leak_risk_score
    
    raw_data_path = r"1_BridgeDataExample\1_水道管路\kanro_damage_data.csv"
    df_processed, feature_names = load_and_preprocess_data(raw_data_path)
    risk_scores = calculate_leak_risk_score(df_processed, feature_names)
    
    X_original = df_processed[feature_names].values
    y_original = risk_scores
    
    print(f"元データ: {X_original.shape}")
    
    # N=500への拡張
    X_scaled, y_scaled = generate_scaled_data(X_original, y_original, target_size=500)
    
    # 複数構成でのベンチマーク
    models_config = {
        'Standard_Matern': {
            'kernel': 'matern',
            'n_jobs': 4,
            'chunk_size': 50
        },
        'Sparse_Matern': {
            'kernel': 'sparse_matern', 
            'n_jobs': 8,
            'chunk_size': 100
        },
        'RBF_Parallel': {
            'kernel': 'rbf',
            'n_jobs': -1,
            'chunk_size': 75
        }
    }
    
    benchmark_results = performance_benchmark(models_config, X_scaled, y_scaled, feature_names)
    
    # 結果比較
    print(f"\n=== 性能比較サマリー ===")
    comparison_df = pd.DataFrame({
        config: {
            'R²': results['cv_results']['r2'],
            'RMSE': results['cv_results']['rmse'],
            '総時間(秒)': results['total_time'],
            '学習時間(秒)': results['fit_time'],
            'CV時間(秒)': results['cv_results']['cv_time']
        }
        for config, results in benchmark_results.items()
    }).T
    
    print(comparison_df.round(4))
    
    # 最適構成の選定
    best_config = max(benchmark_results.keys(), 
                     key=lambda x: benchmark_results[x]['cv_results']['r2'])
    print(f"\n最適構成: {best_config}")
    print(f"R² = {benchmark_results[best_config]['cv_results']['r2']:.4f}")
    
    # 結果保存
    output_path = "scalable_gpr_results_v02.csv"
    comparison_df.to_csv(output_path)
    print(f"\nベンチマーク結果保存: {output_path}")
    
    return benchmark_results

if __name__ == "__main__":
    results = main()