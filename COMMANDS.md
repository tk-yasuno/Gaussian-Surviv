# ⚡ 実行コマンド一覧 - v0-3システム

## 🚀 基本実行パターン

### 1️⃣ 完全デモ（推奨）
```bash
# Jupyter統合実行 - 全機能確認
jupyter notebook pipe_leakage_gpr_mvp.ipynb
# → 全セル実行で完全デモ
```

### 2️⃣ 高速実行（産業用）
```bash
# v0-3大規模分析 - 最高性能
python n6000_analysis_v03.py
# → 13.6秒でN=6000処理完了
```

### 3️⃣ 段階実行（学習用）
```bash
# Step1: データ前処理
python data_preprocessing.py

# Step2: 基本GPRモデル
python gpr_model.py

# Step3: 結果可視化
python visualization_analysis.py
```

---

## 🔧 環境セットアップ

### Windows環境
```powershell
# 仮想環境作成
python -m venv .venv

# 仮想環境有効化
.venv\Scripts\activate

# ライブラリインストール
pip install numpy pandas scikit-learn matplotlib seaborn jupyter openpyxl
```

### Linux/Mac環境
```bash
# 仮想環境作成
python -m venv .venv

# 仮想環境有効化
source .venv/bin/activate

# ライブラリインストール
pip install numpy pandas scikit-learn matplotlib seaborn jupyter openpyxl
```

---

## 📊 スケール別実行コマンド

### 小規模（N=44）- MVP確認
```bash
python gpr_model.py
# 実行時間: <1秒
# 用途: 概念実証・学習
```

### 中規模（N=500）- スケーリング確認
```bash
python n500_analysis_v02.py
# 実行時間: 13-15秒
# 用途: 並列処理検証
```

### 大規模（N=6000）- 産業実装
```bash
python n6000_analysis_v03.py
# 実行時間: 13.6秒（Light_4core）
# 用途: 本格運用
```

---

## ⚙️ 設定変更コマンド

### 並列処理設定変更
```python
# ファイル内で設定変更（n6000_analysis_v03.py）

# 軽量設定（推奨）
analyzer = N6000ScalingAnalyzer(n_jobs_config="Light_4core")

# 標準設定
analyzer = N6000ScalingAnalyzer(n_jobs_config="Medium_8core")

# 高性能設定
analyzer = N6000ScalingAnalyzer(n_jobs_config="Heavy_16core")

# 最大並列
analyzer = N6000ScalingAnalyzer(n_jobs_config="Max_parallel")
```

---

## 📈 結果確認コマンド

### 生成ファイル確認
```bash
# Windows
Get-ChildItem -Name "*v03*"

# Linux/Mac
ls *v03*
```

### 期待される出力ファイル
```
n6000_analysis_v03.py           # 実行スクリプト
n6000_scaling_performance_v03.png  # 性能グラフ
n6000_scaling_report_v03.xlsx   # 詳細レポート
```

---

## 🐛 デバッグコマンド

### エラー確認
```python
# Python内でエラーチェック
import traceback
try:
    # 実行コード
    pass
except Exception as e:
    print(f"エラー: {e}")
    traceback.print_exc()
```

### システム情報確認
```python
# システムリソース確認
import psutil
print(f"CPU数: {psutil.cpu_count()}")
print(f"メモリ: {psutil.virtual_memory().total / (1024**3):.1f}GB")
```

### ライブラリバージョン確認
```python
import numpy as np
import pandas as pd
import sklearn
print(f"NumPy: {np.__version__}")
print(f"Pandas: {pd.__version__}")
print(f"scikit-learn: {sklearn.__version__}")
```

---

## 📱 一行実行コマンド

### クイックテスト
```bash
# 環境確認からデモ実行まで一気に
python -c "import numpy, pandas, sklearn; print('環境OK')" && python n6000_analysis_v03.py
```

### バックグラウンド実行
```bash
# Windows PowerShell
Start-Process python -ArgumentList "n6000_analysis_v03.py" -WindowStyle Hidden

# Linux/Mac
nohup python n6000_analysis_v03.py > output.log 2>&1 &
```

---

## 🔄 定期実行設定

### Windows タスクスケジューラ
```powershell
# 毎日実行設定
schtasks /create /tn "WaterPipeGPR" /tr "C:\path\to\python.exe C:\path\to\n6000_analysis_v03.py" /sc daily /st 09:00
```

### Linux cron
```bash
# 毎日9時実行
echo "0 9 * * * cd /path/to/project && python n6000_analysis_v03.py" | crontab -
```

---

## 🚨 緊急時コマンド

### プロセス強制終了
```bash
# Windows
taskkill /f /im python.exe

# Linux/Mac
pkill -f python
```

### 環境リセット
```bash
# 仮想環境削除・再作成
rm -rf .venv  # Linux/Mac
Remove-Item -Recurse -Force .venv  # Windows
python -m venv .venv
```

---

## 💡 Tips & Tricks

### 高速化Tips
```bash
# NumPy並列設定
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

# scikit-learn並列設定
export SCIKIT_LEARN_MAX_THREADS=4
```

### メモリ最適化
```python
# ガベージコレクション強制実行
import gc
gc.collect()

# メモリ使用量確認
import psutil
process = psutil.Process()
print(f"メモリ使用量: {process.memory_info().rss / 1024 / 1024:.1f}MB")
```

### 日本語対応
```python
# 日本語文字化け対策
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Yu Gothic'
```

---

**⚡ コマンド実行で即座にv0-3システムを体験！**

*最終更新: 2025年9月21日*