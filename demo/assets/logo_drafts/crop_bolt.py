# 从 thunder_C.png 裁出闪电本体：利用 alpha 通道的行投影找闪电与文字之间的空隙
from PIL import Image
import numpy as np

SRC = r"D:\JAVA\MyFinancialAssistant\demo\assets\logo_drafts\thunder_C.png"
DST = r"D:\JAVA\MyFinancialAssistant\demo\assets\logo_drafts\bolt.png"

img = Image.open(SRC).convert("RGBA")
a = np.array(img)
alpha = a[:, :, 3]

# 行投影：每行非透明像素数
row_counts = (alpha > 16).sum(axis=1)
H = len(row_counts)

# 闪电在上方、文字在下方；辉光搭桥没有完全空的行带，
# 改成在 65%~82% 高度区间找投影最低点作为分割线
lo, hi = int(H * 0.65), int(H * 0.82)
gap_top = lo + int(np.argmin(row_counts[lo:hi]))
print(f"分割线投影值 {row_counts[gap_top]}（最大 {row_counts.max()}）")

bolt = a[:gap_top, :, :]
# 再按 alpha bbox 收紧四周
ba = bolt[:, :, 3]
ys = np.where((ba > 16).any(axis=1))[0]
xs = np.where((ba > 16).any(axis=0))[0]
bolt_tight = bolt[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1, :]

out = Image.fromarray(bolt_tight)
out.save(DST)
print(f"缝隙行 y={gap_top}/{H}，闪电裁出尺寸 {out.size}")
