"""
水道管腐食データの前処理とリスクスコア計算
N=44の限定データ環境に対応したデータクリーニング
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(csv_path):
    """
    水道管腐食データの読み込みと前処理
    """
    # CSVデータ読み込み（エンコーディング自動検出）
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(csv_path, encoding='shift_jis')
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding='latin-1')
    
    print(f"元データサンプル数: {len(df)}")
    print(f"列数: {len(df.columns)}")
    
    # 列名の整理（日本語列名の処理）
    column_mapping = {
        'sample_No.': 'sample_id',
        '埋設年数（年）': 'buried_years',
        '黒錆の有無\n(1,0)': 'rust_presence',
        '孔食の深さ\n(mm)': 'pitting_depth',
        '管種DIP(0),\n CIP(1)': 'pipe_type',
        '管の土\n被り\n(GL-ｍ)': 'soil_cover',
        '比抵抗\n(・cm)': 'resistivity',
        'ｐH': 'ph',
        'Cｌ\n(mg/L)': 'chloride',
        '酸化還\n元電位\n(ｍV)': 'redox_potential',
        '含水比\n(％)': 'water_content',
        '管対地電位\n(-ｍV)上部': 'pipe_potential_upper',
        '管対地電位\n(-ｍV)下部': 'pipe_potential_lower'
    }
    
    # 列名の変更
    for old_name, new_name in column_mapping.items():
        if old_name in df.columns:
            df = df.rename(columns={old_name: new_name})
    
    # 数値データのクリーニング
    numeric_columns = ['buried_years', 'rust_presence', 'pitting_depth', 
                      'pipe_type', 'soil_cover', 'resistivity', 'ph', 
                      'chloride', 'redox_potential', 'water_content',
                      'pipe_potential_upper', 'pipe_potential_lower']
    
    for col in numeric_columns:
        if col in df.columns:
            # カンマや空白を除去
            df[col] = df[col].astype(str).str.replace(',', '').str.replace(' ', '')
            # 無効な値を除去
            df[col] = df[col].replace(['＜5', '＜0.01', '9,999'], np.nan)
            # 数値に変換
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 欠損値の処理
    print(f"\n欠損値の割合:")
    for col in numeric_columns:
        if col in df.columns:
            missing_pct = df[col].isnull().sum() / len(df) * 100
            print(f"{col}: {missing_pct:.1f}%")
    
    # 主要な特徴量のみ抽出
    feature_columns = ['buried_years', 'rust_presence', 'pitting_depth', 
                      'pipe_type', 'soil_cover', 'resistivity', 'ph', 
                      'chloride', 'water_content']
    
    # 使用可能な列のみ選択
    available_features = [col for col in feature_columns if col in df.columns]
    df_features = df[['sample_id'] + available_features].copy()
    
    # 欠損値を中央値で補完
    for col in available_features:
        if df_features[col].isnull().sum() > 0:
            median_val = df_features[col].median()
            df_features[col] = df_features[col].fillna(median_val)
            print(f"{col}の欠損値を{median_val:.2f}で補完")
    
    return df_features, available_features

def calculate_leak_risk_score(df, features):
    """
    漏水リスクスコアの計算（0-1の連続値）
    複数要因による複合リスク評価
    """
    risk_score = np.zeros(len(df))
    
    # 1. 経年劣化リスク（埋設年数）
    if 'buried_years' in features:
        years_normalized = df['buried_years'] / df['buried_years'].max()
        risk_score += 0.3 * years_normalized
    
    # 2. 腐食進行リスク（孔食深さ + 黒錆有無）
    if 'pitting_depth' in features:
        pitting_normalized = df['pitting_depth'] / df['pitting_depth'].max()
        risk_score += 0.25 * pitting_normalized
    
    if 'rust_presence' in features:
        risk_score += 0.15 * df['rust_presence']
    
    # 3. 環境リスク（土壌条件）
    if 'ph' in features:
        # pH 6.5-7.5が中性で安全、それ以外はリスク増加
        ph_risk = np.abs(df['ph'] - 7.0) / 3.0  # 正規化
        ph_risk = np.clip(ph_risk, 0, 1)
        risk_score += 0.15 * ph_risk
    
    if 'chloride' in features:
        chloride_normalized = df['chloride'] / df['chloride'].max()
        risk_score += 0.1 * chloride_normalized
    
    if 'water_content' in features:
        # 含水比が高いほどリスク増加
        water_normalized = df['water_content'] / df['water_content'].max()
        risk_score += 0.05 * water_normalized
    
    # 0-1の範囲に正規化
    risk_score = np.clip(risk_score, 0, 1)
    
    return risk_score

def main():
    # データの読み込みと前処理
    csv_path = r"C:\Users\yasun\Gaussian-Surviv\1_BridgeDataExample\1_水道管路\kanro_damage_data.csv"
    
    df_processed, features = load_and_preprocess_data(csv_path)
    
    # リスクスコアの計算
    risk_scores = calculate_leak_risk_score(df_processed, features)
    df_processed['leak_risk_score'] = risk_scores
    
    print(f"\n前処理完了:")
    print(f"サンプル数: {len(df_processed)}")
    print(f"特徴量数: {len(features)}")
    print(f"特徴量: {features}")
    
    print(f"\nリスクスコア統計:")
    print(f"平均: {risk_scores.mean():.3f}")
    print(f"標準偏差: {risk_scores.std():.3f}")
    print(f"最小値: {risk_scores.min():.3f}")
    print(f"最大値: {risk_scores.max():.3f}")
    
    # 前処理済みデータの保存
    output_path = r"C:\Users\yasun\Gaussian-Surviv\preprocessed_pipe_data.csv"
    df_processed.to_csv(output_path, index=False, encoding='utf-8')
    print(f"\n前処理済みデータを保存: {output_path}")
    
    return df_processed, features

if __name__ == "__main__":
    df, features = main()