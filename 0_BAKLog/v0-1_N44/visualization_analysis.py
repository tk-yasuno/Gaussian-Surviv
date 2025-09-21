"""
水道管漏水リスク予測結果の可視化・分析ツール
GPRモデルの予測結果、不確実性、特徴量重要度の可視化
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance
from gpr_model import PipeLeakageGPR, load_preprocessed_data
import warnings
warnings.filterwarnings('ignore')

# 日本語フォント設定
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 8)
plt.style.use('seaborn-v0_8')

class GPRResultsAnalyzer:
    """
    GPR結果の可視化と分析クラス
    """
    
    def __init__(self, model, cv_results, feature_names, X, y):
        self.model = model
        self.cv_results = cv_results
        self.feature_names = feature_names
        self.X = X
        self.y = y
        
    def plot_prediction_results(self, save_path=None):
        """
        予測結果の可視化（実測値 vs 予測値）
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 実測値 vs 予測値（クロスバリデーション）
        ax1 = axes[0, 0]
        y_true = self.cv_results['y_true']
        y_pred = self.cv_results['y_pred']
        y_std = self.cv_results['y_std']
        
        ax1.scatter(y_true, y_pred, alpha=0.7, c='blue', s=50)
        ax1.errorbar(y_true, y_pred, yerr=y_std, fmt='none', alpha=0.5, color='blue')
        
        # 理想的な予測線
        min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=2)
        
        ax1.set_xlabel('True Risk Score')
        ax1.set_ylabel('Predicted Risk Score')
        ax1.set_title(f'Cross-Validation Results (R² = {self.cv_results["r2"]:.3f})')
        ax1.grid(True, alpha=0.3)
        
        # 2. 予測の不確実性分布
        ax2 = axes[0, 1]
        ax2.hist(y_std, bins=15, alpha=0.7, color='green', edgecolor='black')
        ax2.axvline(y_std.mean(), color='red', linestyle='--', linewidth=2, 
                   label=f'Mean Uncertainty: {y_std.mean():.4f}')
        ax2.set_xlabel('Prediction Uncertainty (Std)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Distribution of Prediction Uncertainty')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 残差プロット
        ax3 = axes[1, 0]
        residuals = y_true - y_pred
        ax3.scatter(y_pred, residuals, alpha=0.7, c='orange', s=50)
        ax3.axhline(y=0, color='red', linestyle='--', linewidth=2)
        ax3.set_xlabel('Predicted Risk Score')
        ax3.set_ylabel('Residuals (True - Predicted)')
        ax3.set_title('Residual Plot')
        ax3.grid(True, alpha=0.3)
        
        # 4. リスクスコア分布（実測値 vs 予測値）
        ax4 = axes[1, 1]
        ax4.hist(y_true, bins=12, alpha=0.6, label='True Values', color='blue', edgecolor='black')
        ax4.hist(y_pred, bins=12, alpha=0.6, label='Predicted Values', color='orange', edgecolor='black')
        ax4.set_xlabel('Risk Score')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Distribution Comparison')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"予測結果プロットを保存: {save_path}")
        
        plt.show()
        
    def analyze_feature_importance(self, save_path=None):
        """
        特徴量重要度の分析と可視化
        """
        print("特徴量重要度分析中...")
        
        # Permutation Importanceの計算
        perm_importance = permutation_importance(
            self.model.gpr, 
            self.model.scaler_X.transform(self.X),
            self.model.scaler_y.transform(self.y.reshape(-1, 1)).ravel(),
            n_repeats=10,
            random_state=42
        )
        
        # 結果をDataFrameに整理
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance_Mean': perm_importance.importances_mean,
            'Importance_Std': perm_importance.importances_std
        }).sort_values('Importance_Mean', ascending=False)
        
        # 可視化
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1. 特徴量重要度バープロット
        ax1 = axes[0]
        bars = ax1.barh(importance_df['Feature'], importance_df['Importance_Mean'], 
                       xerr=importance_df['Importance_Std'], capsize=5, 
                       color='skyblue', edgecolor='navy', alpha=0.8)
        ax1.set_xlabel('Permutation Importance')
        ax1.set_title('Feature Importance (Permutation-based)')
        ax1.grid(True, alpha=0.3)
        
        # 2. 特徴量間の相関ヒートマップ
        ax2 = axes[1]
        feature_df = pd.DataFrame(self.X, columns=self.feature_names)
        correlation_matrix = feature_df.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, ax=ax2, cbar_kws={'label': 'Correlation'})
        ax2.set_title('Feature Correlation Matrix')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"特徴量重要度プロットを保存: {save_path}")
        
        plt.show()
        
        # 重要度ランキングの表示
        print("\n=== 特徴量重要度ランキング ===")
        for i, row in importance_df.iterrows():
            print(f"{row['Feature']:20}: {row['Importance_Mean']:.4f} (±{row['Importance_Std']:.4f})")
        
        return importance_df
    
    def generate_risk_assessment_report(self, save_path=None):
        """
        リスク評価レポートの生成
        """
        # 予測結果とリスクレベルの分類
        y_pred, y_std = self.model.predict(self.X, return_std=True)
        
        # リスクレベルの分類
        def classify_risk(score, uncertainty):
            if score > 0.5:
                return "High Risk"
            elif score > 0.3:
                return "Medium Risk" 
            else:
                return "Low Risk"
        
        # レポート用データフレーム作成
        report_df = pd.DataFrame({
            'Sample_ID': range(1, len(self.X) + 1),
            'True_Risk_Score': self.y,
            'Predicted_Risk_Score': y_pred,
            'Prediction_Uncertainty': y_std,
            'Risk_Level': [classify_risk(pred, std) for pred, std in zip(y_pred, y_std)]
        })
        
        # 各特徴量の値も追加
        for i, feature in enumerate(self.feature_names):
            report_df[feature] = self.X[:, i]
        
        # 統計サマリー
        print("\n=== リスク評価サマリー ===")
        print(f"総サンプル数: {len(report_df)}")
        print(f"高リスク: {(report_df['Risk_Level'] == 'High Risk').sum()}件")
        print(f"中リスク: {(report_df['Risk_Level'] == 'Medium Risk').sum()}件")
        print(f"低リスク: {(report_df['Risk_Level'] == 'Low Risk').sum()}件")
        
        print(f"\n予測性能:")
        print(f"RMSE: {self.cv_results['rmse']:.4f}")
        print(f"MAE: {self.cv_results['mae']:.4f}")
        print(f"R²: {self.cv_results['r2']:.4f}")
        print(f"平均不確実性: {self.cv_results['mean_uncertainty']:.4f}")
        
        # 高リスクサンプルの表示
        high_risk_samples = report_df[report_df['Risk_Level'] == 'High Risk'].head(5)
        if len(high_risk_samples) > 0:
            print(f"\n=== 高リスクサンプル（上位5件） ===")
            for _, row in high_risk_samples.iterrows():
                print(f"Sample {row['Sample_ID']:2d}: Score={row['Predicted_Risk_Score']:.3f} "
                      f"(±{row['Prediction_Uncertainty']:.3f})")
        
        if save_path:
            report_df.to_csv(save_path, index=False, encoding='utf-8')
            print(f"\nリスク評価レポートを保存: {save_path}")
        
        return report_df

def main():
    """
    メイン分析実行
    """
    print("=== GPR結果分析ツール実行 ===\n")
    
    # データとモデルの読み込み
    data_path = r"C:\Users\yasun\Gaussian-Surviv\preprocessed_pipe_data.csv"
    X, y, feature_names = load_preprocessed_data(data_path)
    
    # GPRモデルの学習
    model = PipeLeakageGPR(kernel_type='matern')
    model.fit(X, y, feature_names)
    cv_results = model.cross_validate(X, y)
    
    # 分析器の初期化
    analyzer = GPRResultsAnalyzer(model, cv_results, feature_names, X, y)
    
    # 1. 予測結果の可視化
    print("\n1. 予測結果の可視化...")
    analyzer.plot_prediction_results(save_path=r"C:\Users\yasun\Gaussian-Surviv\prediction_results.png")
    
    # 2. 特徴量重要度分析
    print("\n2. 特徴量重要度分析...")
    importance_df = analyzer.analyze_feature_importance(save_path=r"C:\Users\yasun\Gaussian-Surviv\feature_importance.png")
    
    # 3. リスク評価レポート生成
    print("\n3. リスク評価レポート生成...")
    report_df = analyzer.generate_risk_assessment_report(save_path=r"C:\Users\yasun\Gaussian-Surviv\risk_assessment_report.csv")
    
    print("\n=== 分析完了 ===")
    
    return {
        'model': model,
        'analyzer': analyzer,
        'importance': importance_df,
        'report': report_df
    }

if __name__ == "__main__":
    results = main()