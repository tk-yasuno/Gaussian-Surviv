"""
ガウス過程回帰（GPR）による水道管漏水リスク予測モデル
N=44限定データ環境に最適化されたMVP実装
"""

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class PipeLeakageGPR:
    """
    水道管漏水リスク予測用GPRモデル
    """
    
    def __init__(self, kernel_type='matern'):
        """
        Initialize GPR model with specified kernel
        
        Args:
            kernel_type (str): 'rbf', 'matern', or 'combined'
        """
        self.kernel_type = kernel_type
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.gpr = None
        self.feature_names = None
        self.training_scores = {}
        
        # カーネル設計
        self._setup_kernel()
    
    def _setup_kernel(self):
        """
        カーネルの設定（限定データに適した設計）
        """
        if self.kernel_type == 'rbf':
            # RBFカーネル（滑らかな変化に適している）
            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2)) + WhiteKernel(0.1, (1e-3, 1e1))
        
        elif self.kernel_type == 'matern':
            # Maternカーネル（より柔軟性があり、限定データに適している）
            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=1.5, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(0.1, (1e-3, 1e1))
        
        elif self.kernel_type == 'combined':
            # 複合カーネル（異なるスケールの特徴量に対応）
            kernel = (ConstantKernel(1.0) * RBF(1.0) + 
                     ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + 
                     WhiteKernel(0.1))
        
        else:
            raise ValueError(f"Unsupported kernel type: {self.kernel_type}")
        
        # GPRモデルの初期化
        self.gpr = GaussianProcessRegressor(
            kernel=kernel,
            alpha=0.0,  # ノイズはWhiteKernelで制御
            n_restarts_optimizer=10,  # ハイパーパラメータ最適化の試行回数
            normalize_y=False  # 手動で正規化を行う
        )
    
    def fit(self, X, y, feature_names=None):
        """
        GPRモデルの学習
        
        Args:
            X (array-like): 特徴量行列
            y (array-like): 目的変数（リスクスコア）
            feature_names (list): 特徴量名
        """
        # 特徴量名の保存
        self.feature_names = feature_names if feature_names else [f'Feature_{i}' for i in range(X.shape[1])]
        
        # データの正規化
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()
        
        # モデル学習
        print("GPRモデル学習中...")
        self.gpr.fit(X_scaled, y_scaled)
        
        # 学習後のカーネルパラメータ表示
        print(f"\n最適化されたカーネル: {self.gpr.kernel_}")
        print(f"対数尤度: {self.gpr.log_marginal_likelihood_value_:.3f}")
        
        # 学習データでの予測性能
        y_pred_scaled, y_std_scaled = self.gpr.predict(X_scaled, return_std=True)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        y_std = y_std_scaled * self.scaler_y.scale_[0]  # 標準偏差のスケーリング
        
        # 学習性能の記録
        self.training_scores = {
            'rmse': np.sqrt(mean_squared_error(y, y_pred)),
            'mae': mean_absolute_error(y, y_pred),
            'r2': r2_score(y, y_pred),
            'mean_uncertainty': np.mean(y_std)
        }
        
        print(f"\n学習データでの性能:")
        for metric, score in self.training_scores.items():
            print(f"{metric.upper()}: {score:.4f}")
    
    def predict(self, X, return_std=True):
        """
        予測実行（不確実性付き）
        
        Args:
            X (array-like): 予測対象の特徴量
            return_std (bool): 不確実性を返すかどうか
            
        Returns:
            y_pred (array): 予測値
            y_std (array): 予測の不確実性（return_std=Trueの場合）
        """
        if self.gpr is None:
            raise ValueError("モデルが学習されていません。先にfit()を実行してください。")
        
        # データの正規化
        X_scaled = self.scaler_X.transform(X)
        
        # 予測実行
        if return_std:
            y_pred_scaled, y_std_scaled = self.gpr.predict(X_scaled, return_std=True)
            # スケールを元に戻す
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
            y_std = y_std_scaled * self.scaler_y.scale_[0]
            return y_pred, y_std
        else:
            y_pred_scaled = self.gpr.predict(X_scaled, return_std=False)
            y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
            return y_pred
    
    def cross_validate(self, X, y, cv_folds=None):
        """
        クロスバリデーション（Leave-One-Out推奨）
        
        Args:
            X (array-like): 特徴量行列
            y (array-like): 目的変数
            cv_folds: クロスバリデーション設定（Noneの場合はLOO）
            
        Returns:
            cv_results (dict): CV結果
        """
        if cv_folds is None:
            cv_folds = LeaveOneOut()
        
        print("クロスバリデーション実行中...")
        
        # データの正規化
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()
        
        # クロスバリデーションの実行
        y_true_all = []
        y_pred_all = []
        y_std_all = []
        
        for train_idx, test_idx in cv_folds.split(X_scaled):
            # 学習・テストデータの分割
            X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
            y_train, y_test = y_scaled[train_idx], y_scaled[test_idx]
            
            # 一時的なGPRモデルで学習
            temp_gpr = GaussianProcessRegressor(
                kernel=self.gpr.kernel,
                alpha=0.0,
                n_restarts_optimizer=5,
                normalize_y=False
            )
            temp_gpr.fit(X_train, y_train)
            
            # 予測
            y_pred_scaled, y_std_scaled = temp_gpr.predict(X_test, return_std=True)
            
            # 結果の保存
            y_true_all.extend(y_test)
            y_pred_all.extend(y_pred_scaled)
            y_std_all.extend(y_std_scaled)
        
        # スケールを元に戻す
        y_true_all = np.array(y_true_all)
        y_pred_all = np.array(y_pred_all)
        y_std_all = np.array(y_std_all)
        
        y_true_orig = self.scaler_y.inverse_transform(y_true_all.reshape(-1, 1)).ravel()
        y_pred_orig = self.scaler_y.inverse_transform(y_pred_all.reshape(-1, 1)).ravel()
        y_std_orig = y_std_all * self.scaler_y.scale_[0]
        
        # 評価指標の計算
        cv_results = {
            'rmse': np.sqrt(mean_squared_error(y_true_orig, y_pred_orig)),
            'mae': mean_absolute_error(y_true_orig, y_pred_orig),
            'r2': r2_score(y_true_orig, y_pred_orig),
            'mean_uncertainty': np.mean(y_std_orig),
            'y_true': y_true_orig,
            'y_pred': y_pred_orig,
            'y_std': y_std_orig
        }
        
        print(f"\nクロスバリデーション結果:")
        for metric in ['rmse', 'mae', 'r2', 'mean_uncertainty']:
            print(f"{metric.upper()}: {cv_results[metric]:.4f}")
        
        return cv_results

def load_preprocessed_data(file_path):
    """
    前処理済みデータの読み込み
    """
    df = pd.read_csv(file_path)
    
    # 特徴量と目的変数の分離
    feature_columns = [col for col in df.columns if col not in ['sample_id', 'leak_risk_score']]
    X = df[feature_columns].values
    y = df['leak_risk_score'].values
    
    return X, y, feature_columns

def main():
    """
    メイン実行関数
    """
    print("=== 水道管漏水リスク予測GPRモデル ===")
    
    # データの読み込み
    data_path = r"C:\Users\yasun\Gaussian-Surviv\preprocessed_pipe_data.csv"
    X, y, feature_names = load_preprocessed_data(data_path)
    
    print(f"データサイズ: {X.shape}")
    print(f"特徴量: {feature_names}")
    print(f"リスクスコア範囲: {y.min():.3f} - {y.max():.3f}")
    
    # GPRモデルの初期化と学習
    model = PipeLeakageGPR(kernel_type='matern')
    model.fit(X, y, feature_names)
    
    # クロスバリデーション実行
    cv_results = model.cross_validate(X, y)
    
    # 結果の可視化準備
    results_summary = {
        'model': model,
        'cv_results': cv_results,
        'feature_names': feature_names,
        'X': X,
        'y': y
    }
    
    return results_summary

if __name__ == "__main__":
    results = main()