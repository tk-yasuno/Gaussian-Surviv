# 水道管漏水リスク予測GPRモデル - MVP

## 🎯 プロジェクト概要

**目的**: 地下埋設水道管の漏水リスク分析のための孔食深さ予測モデルMVP  
**課題**: 限定データ環境（N=44）でのLimited Data Problem対応  
**手法**: ガウス過程回帰（GPR）による不確実性定量化とリスク評価

## 📊 実装成果

### ✅ 主要な成果
- **高精度予測**: R² = 0.9814（クロスバリデーション）
- **低誤差**: RMSE = 0.0181, MAE = 0.0148
- **不確実性定量化**: 平均不確実性 ± 0.0209
- **特徴量重要度**: 黒錆有無（0.695）、孔食深さ（0.559）が主要因子

### 📈 技術的特徴
1. **Maternカーネル**: 限定データに適した柔軟なカーネル設計
2. **Leave-One-Out CV**: N=44に最適化された汎化性能評価
3. **Permutation Importance**: 解釈可能な特徴量重要度分析
4. **リスク分類**: 高/中/低リスクの3段階評価

## 🛠️ ファイル構成

```
Gaussian-Surviv/
├── data_preprocessing.py          # データ前処理とリスクスコア計算
├── gpr_model.py                   # GPRモデル実装（PipeLeakageGPRクラス）
├── visualization_analysis.py      # 結果可視化と分析ツール
├── pipe_leakage_gpr_mvp.ipynb    # デモンストレーション用ノートブック
├── preprocessed_pipe_data.csv     # 前処理済みデータ
├── prediction_results.png         # 予測結果可視化
├── feature_importance.png         # 特徴量重要度可視化
├── risk_assessment_report.csv     # リスク評価レポート
└── README.md                      # このファイル
```

## 🚀 使用方法

### 1. 環境準備
```bash
# Python仮想環境の作成・有効化
python -m venv .venv
.venv\Scripts\activate

# 必要ライブラリのインストール
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
```

### 2. データ前処理
```python
python data_preprocessing.py
```

### 3. GPRモデル実行
```python
python gpr_model.py
```

### 4. 結果分析・可視化
```python
python visualization_analysis.py
```

### 5. Jupyterノートブック実行
```bash
jupyter notebook pipe_leakage_gpr_mvp.ipynb
```

## 📋 特徴量設計

### 管材・構造カテゴリ
| 特徴量 | 説明 | 重要度ランク |
|--------|------|-------------|
| 埋設年数 | 経年劣化指標 | 3位 |
| 管種 | DIP/CIP材質 | 7位 |
| 土被り | 地表からの深さ | 8位 |

### 腐食指標カテゴリ
| 特徴量 | 説明 | 重要度ランク |
|--------|------|-------------|
| 黒錆有無 | 腐食生成物の存在 | **1位** |
| 孔食深さ | 局所腐食進行度 | **2位** |

### 地中環境カテゴリ
| 特徴量 | 説明 | 重要度ランク |
|--------|------|-------------|
| 塩化物濃度 | 腐食促進因子 | 4位 |
| pH | 酸性度 | 5位 |
| 含水比 | 水分量 | 6位 |
| 比抵抗 | 電気伝導性 | 9位 |

## 🔍 技術詳細

### GPRカーネル設計
```python
# Maternカーネル（最適）
kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(0.1)

# 最適化後
# 4.82**2 * Matern(length_scale=28.2, nu=1.5) + WhiteKernel(noise_level=0.00285)
```

### 評価指標
- **RMSE**: 0.0181（リスクスコア範囲0-1に対して）
- **R²**: 0.9814（優秀な予測性能）
- **平均誤差率**: 4.4%（実用的な精度）

## 📊 リスク評価結果

### サンプル分布（N=44）
- **高リスク**: 5件（11.4%）
- **中リスク**: 22件（50.0%）
- **低リスク**: 17件（38.6%）

### 高リスクサンプル例
| サンプル | 予測スコア | 不確実性 |
|----------|-----------|----------|
| Sample 39 | 0.641 | ±0.010 |
| Sample 26 | 0.540 | ±0.009 |
| Sample 40 | 0.576 | ±0.010 |

## 🔧 実用化提案

### 1. 即時対応
- 高リスクサンプル（5件）の優先点検実施
- 黒錆・孔食深さの重点監視強化

### 2. 中期対応
- 不確実性の高い地点での追加データ収集
- 予測モデルの定期更新フレームワーク構築

### 3. 長期展開
- 他インフラ（ガス管、下水道）への適用
- リアルタイム監視システムとの統合

## 🔬 Limited Data Problem対応

### N=44の制約下での工夫
1. **Leave-One-Out CV**: 最大限のデータ活用
2. **Maternカーネル**: 滑らかさと柔軟性のバランス
3. **不確実性定量化**: 予測信頼度の明示
4. **特徴量選択**: 物理的意味のある9特徴量に絞り込み

## 👥 貢献者・参考文献

### 開発者
- プロジェクト実装: GitHub Copilot assisted
- データ提供: 水道管腐食データセット（N=44）

### 技術参考
- Gaussian Process Regression: scikit-learn
- Kernel Design: RBF, Matern, WhiteKernel
- Cross-Validation: Leave-One-Out for small datasets

---

## 📞 お問い合わせ

技術的な質問や実用化に関するご相談は、プロジェクト管理者までお願いいたします。

**🎉 水道管漏水リスク予測GPRモデルMVP - 完成**