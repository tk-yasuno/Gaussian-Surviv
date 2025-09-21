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
    
    # 列名の整理（実際のCSV列名に正確に対応）
    column_mapping = {
        'sample_No.': 'sample_id',
        '埋設年数（年）': 'buried_years',
        '黒錆の有無\n(1,0)': 'rust_presence',
        '孔食の深さ\n(mm)': 'pitting_depth',
        '管種DIP(0),\n CIP(1)': 'pipe_type',
        '管の土\n被り\n(GL-ｍ)': 'soil_cover',  # CSVファイルでは全角m使用
        '比抵抗\n(Ω・cm)': 'resistivity',
        'ｐH': 'ph',  # CSVファイルでは全角p使用
        'Cｌ\n(mg/L)': 'chloride',  # CSVファイルでは全角C使用
        '酸化還\n元電位\n(ｍV)': 'redox_potential',  # CSVファイルでは全角m使用
        '含水比\n(％)': 'water_content',  # CSVファイルでは全角%使用
        '管対地電位\n(-ｍV)上部': 'pipe_potential_upper',  # CSVファイルでは全角m使用
        '管対地電位\n(-ｍV)下部': 'pipe_potential_lower'   # CSVファイルでは全角m使用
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

def calculate_hazard_based_risk_score(df, features):
    """
    ハザード分析に基づく科学的なリスクスコア計算
    腐食工学とインフラ劣化理論に基づく多要因リスク評価
    """
    print("=== ハザード分析ベースリスクスコア計算 ===")
    
    risk_components = {}
    total_risk_score = np.zeros(len(df))
    
    # 1. 経年劣化ハザード（Weibull分布ベース）
    if 'buried_years' in features:
        # Weibull劣化モデル: λ = (t/η)^β
        # η: 特性寿命（50年想定）, β: 形状パラメータ（2.0で初期故障少ない）
        eta = 50.0  # 特性寿命
        beta = 2.0  # 形状パラメータ
        
        age_hazard = (df['buried_years'] / eta) ** beta
        age_hazard = np.clip(age_hazard, 0, 1)
        risk_components['age_hazard'] = age_hazard
        total_risk_score += 0.25 * age_hazard
        print(f"経年劣化ハザード: 平均={age_hazard.mean():.3f}")
    
    # 2. 腐食進行ハザード（局所腐食・均一腐食）
    corrosion_hazard = np.zeros(len(df))
    
    if 'pitting_depth' in features:
        # 孔食深さによる貫通リスク（指数関数的増加）
        # 管厚を8mmと仮定、孔食深さ6mm以上で高リスク
        pipe_thickness = 8.0  # mm
        pitting_risk = 1 - np.exp(-3 * df['pitting_depth'] / pipe_thickness)
        corrosion_hazard += 0.6 * pitting_risk
        print(f"孔食深さハザード: 平均={pitting_risk.mean():.3f}")
    
    if 'rust_presence' in features:
        # 黒錆存在による腐食促進効果
        rust_acceleration = df['rust_presence'] * 0.4
        corrosion_hazard += rust_acceleration
        print(f"黒錆ハザード: 平均={rust_acceleration.mean():.3f}")
    
    risk_components['corrosion_hazard'] = np.clip(corrosion_hazard, 0, 1)
    total_risk_score += 0.35 * risk_components['corrosion_hazard']
    
    # 3. 電気化学的腐食ハザード
    electrochemical_hazard = np.zeros(len(df))
    
    if 'ph' in features:
        # pH 6.5-7.5が最適、酸性・アルカリ性で腐食促進
        ph_optimal = 7.0
        ph_deviation = np.abs(df['ph'] - ph_optimal)
        ph_risk = np.minimum(ph_deviation / 3.0, 1.0)  # pH 4.0 or 10.0で最大リスク
        electrochemical_hazard += 0.4 * ph_risk
        print(f"pHハザード: 平均={ph_risk.mean():.3f}")
    
    if 'resistivity' in features:
        # 低比抵抗（高導電性）で腐食促進
        # 1000 Ω·cm以下で高リスク
        resistivity_threshold = 1000
        resistivity_risk = np.maximum(0, (resistivity_threshold - df['resistivity']) / resistivity_threshold)
        resistivity_risk = np.clip(resistivity_risk, 0, 1)
        electrochemical_hazard += 0.3 * resistivity_risk
        print(f"比抵抗ハザード: 平均={resistivity_risk.mean():.3f}")
    
    if 'chloride' in features:
        # 塩化物濃度による孔食促進（閾値: 100 mg/L）
        chloride_threshold = 100
        chloride_risk = np.minimum(df['chloride'] / chloride_threshold, 1.0)
        electrochemical_hazard += 0.3 * chloride_risk
        print(f"塩化物ハザード: 平均={chloride_risk.mean():.3f}")
    
    risk_components['electrochemical_hazard'] = np.clip(electrochemical_hazard, 0, 1)
    total_risk_score += 0.25 * risk_components['electrochemical_hazard']
    
    # 4. 環境・運用ハザード
    environmental_hazard = np.zeros(len(df))
    
    if 'water_content' in features:
        # 高含水率で腐食促進（水分活量効果）
        water_risk = df['water_content'] / 50.0  # 50%を基準
        water_risk = np.clip(water_risk, 0, 1)
        environmental_hazard += 0.5 * water_risk
        print(f"含水率ハザード: 平均={water_risk.mean():.3f}")
    
    if 'soil_cover' in features:
        # 深い埋設での嫌気性腐食リスク
        depth_risk = np.minimum(df['soil_cover'] / 3.0, 1.0)  # 3m以上で最大リスク
        environmental_hazard += 0.3 * depth_risk
        print(f"埋設深度ハザード: 平均={depth_risk.mean():.3f}")
    
    if 'pipe_type' in features:
        # 管種による腐食耐性差（CIP=1がより耐性あり）
        material_risk = 1 - df['pipe_type'] * 0.2  # CIPで20%リスク減
        environmental_hazard += 0.2 * material_risk
        print(f"管材ハザード: 平均={material_risk.mean():.3f}")
    
    risk_components['environmental_hazard'] = np.clip(environmental_hazard, 0, 1)
    total_risk_score += 0.15 * risk_components['environmental_hazard']
    
    # 総合リスクスコア（0-1正規化）
    total_risk_score = np.clip(total_risk_score, 0, 1)
    
    # ハザード成分の統計表示
    print(f"\n=== ハザード成分分析 ===")
    for component, values in risk_components.items():
        print(f"{component}: 平均={values.mean():.3f}, 標準偏差={values.std():.3f}")
    
    print(f"\n総合リスクスコア: 平均={total_risk_score.mean():.3f}, 標準偏差={total_risk_score.std():.3f}")
    
    return total_risk_score, risk_components

def calculate_leak_risk_score(df, features):
    """
    旧バージョン互換性のための簡易リスクスコア計算
    """
    # 新バージョンのハザード分析を呼び出し
    risk_score, _ = calculate_hazard_based_risk_score(df, features)
    return risk_score

def main():
    # データの読み込みと前処理
    csv_path = r"C:\Users\yasun\Gaussian-Surviv\1_BridgeDataExample\1_水道管路\kanro_damage_data.csv"
    
    df_processed, features = load_and_preprocess_data(csv_path)
    
    # ハザード分析ベースのリスクスコア計算
    risk_scores, risk_components = calculate_hazard_based_risk_score(df_processed, features)
    df_processed['leak_risk_score'] = risk_scores
    
    # 各ハザード成分も保存
    for component, values in risk_components.items():
        df_processed[component] = values
    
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
    output_path = r"C:\Users\yasun\Gaussian-Surviv\preprocessed_pipe_data_v02.csv"
    df_processed.to_csv(output_path, index=False, encoding='utf-8')
    print(f"\n前処理済みデータを保存: {output_path}")
    
    return df_processed, features

if __name__ == "__main__":
    df, features = main()