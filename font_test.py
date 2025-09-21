"""
日本語フォント表示テスト用スクリプト
"""
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

# 日本語フォント設定
def setup_japanese_font():
    japanese_fonts = ['Yu Gothic', 'MS Gothic', 'Meiryo', 'BIZ UDGothic']
    
    for font_name in japanese_fonts:
        try:
            font_list = [f.name for f in fm.fontManager.ttflist]
            if font_name in font_list:
                plt.rcParams['font.family'] = font_name
                plt.rcParams['font.sans-serif'] = [font_name] + plt.rcParams['font.sans-serif']
                print(f"日本語フォント設定: {font_name}")
                return font_name
        except:
            continue
    
    print("日本語フォントが見つかりません")
    return 'DejaVu Sans'

JAPANESE_FONT = setup_japanese_font()
plt.rcParams['axes.unicode_minus'] = False

# テスト図表作成
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# テストデータ
x = np.linspace(0, 10, 100)
y1 = np.sin(x)
y2 = np.cos(x)

# 左の図
ax1.plot(x, y1, label='正弦波', color='blue')
ax1.plot(x, y2, label='余弦波', color='red')
ax1.set_title('三角関数の比較', fontsize=14, fontfamily=JAPANESE_FONT)
ax1.set_xlabel('時間（秒）', fontfamily=JAPANESE_FONT)
ax1.set_ylabel('振幅', fontfamily=JAPANESE_FONT)
legend1 = ax1.legend()
for text in legend1.get_texts():
    text.set_fontfamily(JAPANESE_FONT)
ax1.grid(True)

# 右の図（棒グラフ）
categories = ['埋設年数', '錆存在', '孔食深さ', 'pH値']
values = [25, 15, 30, 20]
bars = ax2.bar(categories, values, color=['skyblue', 'lightgreen', 'salmon', 'gold'])
ax2.set_title('特徴量重要度', fontsize=14, fontfamily=JAPANESE_FONT)
ax2.set_ylabel('重要度スコア', fontfamily=JAPANESE_FONT)

# 値をバーの上に表示
for i, v in enumerate(values):
    ax2.text(i, v + 0.5, f'{v}', ha='center', va='bottom', fontfamily=JAPANESE_FONT)

# 全体タイトル
fig.suptitle('日本語フォント表示テスト', fontsize=16, fontfamily=JAPANESE_FONT)

plt.tight_layout()
plt.savefig('font_test_v02.png', dpi=300, bbox_inches='tight')
plt.show()

print("フォントテスト完了: font_test_v02.png が生成されました")