# 🚀 水道管漏水リスク予測システム v0-3 - Quick Guide

## ⚡ 5分で始める

### 1. 環境セットアップ（1分）
```bash
# 仮想環境作成・有効化
python -m venv .venv
.venv\Scripts\activate

# 必要ライブラリインストール
pip install numpy pandas scikit-learn matplotlib seaborn jupyter openpyxl
```

### 2. システム実行（2分）
```bash
# 🎯 推奨: v0-3大規模実行
python n6000_analysis_v03.py

# 📊 包括的デモ
jupyter notebook pipe_leakage_gpr_mvp.ipynb
```

### 3. 結果確認（2分）
- `n6000_scaling_performance_v03.png` - 並列処理性能グラフ
- `n6000_scaling_report_v03.xlsx` - 詳細パフォーマンスレポート

---

## 🏆 システム性能（実証済み）

| 指標 | 値 | 説明 |
|------|----|----|
| **R²** | 0.9894 | 予測精度（優秀） |
| **RMSE** | 0.0127 | 予測誤差（実用的） |
| **処理時間** | 13.6秒 | N=6000処理（Light_4core） |
| **効率化** | 1,907倍 | 並列処理による改善 |

---

## 📋 利用シーン別ガイド

### 🔬 研究・学習用
```python
# MVP基本実行（N=44）
python data_preprocessing.py
python gpr_model.py
python visualization_analysis.py
```

### 🏭 産業実用
```python
# 大規模実行（N=6000）
python n6000_analysis_v03.py
```

### 📊 分析・レポート
```bash
# Jupyter統合実行
jupyter notebook pipe_leakage_gpr_mvp.ipynb
```

---

## ⚙️ 設定カスタマイズ

### システムスペック別推奨設定
```python
# 軽量環境（4コア以下）⭐ 推奨
config = "Light_4core"    # 効率: 110.4 samples/sec/core

# 標準環境（8コア）
config = "Medium_8core"   # 効率: 36.1 samples/sec/core

# 高性能環境（16コア以上）
config = "Heavy_16core"   # 効率: 20.5 samples/sec/core
```

---

## 🔍 重要ファイル一覧

| ファイル | 用途 | 重要度 |
|----------|------|--------|
| `n6000_analysis_v03.py` | 大規模分析 | ⭐⭐⭐ |
| `pipe_leakage_gpr_mvp.ipynb` | 統合デモ | ⭐⭐⭐ |
| `scalable_gpr_v02.py` | スケーラブルGPR | ⭐⭐ |
| `data_preprocessing.py` | データ前処理 | ⭐⭐ |
| `README.md` | 詳細ドキュメント | ⭐ |

---

## ⚡ トラブルシューティング

### 🚨 よくある問題

**Q: メモリ不足エラー**
```python
# 解決: Light設定を使用
config = "Light_4core"
```

**Q: 実行時間が長い**
```python
# 解決: データサイズを確認
print(f"データサイズ: {X.shape}")
# N=500以下なら n500_analysis_v02.py を使用
```

**Q: 日本語フォントエラー**
```python
# 解決: フォント設定を英語に変更
JAPANESE_FONT = 'Arial'  # または 'DejaVu Sans'
```

---

## 📈 期待される結果

### ✅ 成功時の出力例
```
=== N=6000並列処理結果 ===
Light_4core: 13.6秒 ✓
Medium_8core: 20.8秒 ✓
Heavy_16core: 18.3秒 ✓
Max_parallel: 29.0秒 ✓

並列効率: 1,907倍改善 🚀
```

### 🎯 重要指標の目安
- **R² > 0.98**: 優秀な予測性能
- **RMSE < 0.02**: 実用的な精度
- **処理時間 < 30秒**: 実用的な速度

---

## 🌟 次のステップ

### 1. 基本確認完了後
- [ ] `README.md`で詳細仕様確認
- [ ] 他のデータセットでの検証
- [ ] パラメータチューニング

### 2. 実用展開準備
- [ ] 本番データでの検証
- [ ] 定期実行スクリプト作成
- [ ] モニタリングダッシュボード構築

### 3. 応用展開
- [ ] 他インフラ（ガス管、下水道）への適用
- [ ] リアルタイム予測システム統合
- [ ] IoTセンサーデータ連携

---

## 🆘 サポート

### 技術サポート
- **エラー解決**: `get_errors` ツールで診断
- **性能改善**: 並列設定の調整
- **カスタマイズ**: 特徴量・カーネルの変更

### 拡張開発
- **新機能追加**: GPRモデルの改良
- **他分野適用**: 汎用予測システム化
- **統合システム**: エンタープライズ対応

---

**🎉 v0-3システム使用開始！**

5分で始められる産業レベル水道管漏水リスク予測システムをお楽しみください！

---
*Last Updated: 2025年9月21日 | Version: v0-3*