# 1) text_raw.png 裁出文字主体（最大连通域，甩掉角落"AI生成"水印）
# 2) 拼装横向 logo：闪电在左 + Thunder 在右，透明底
# 3) 闪电压成方形 favicon
from PIL import Image
import numpy as np
from scipy import ndimage

BASE = r"D:\JAVA\MyFinancialAssistant\demo\assets\logo_drafts"
PUB = r"D:\JAVA\MyFinancialAssistant\demo\public"

# ── 1) 文字裁切（最大连通域） ──
t = np.array(Image.open(f"{BASE}/text_raw.png").convert("RGBA"))
mask = t[:, :, 3] > 16
lab, n = ndimage.label(mask)
sizes = ndimage.sum(mask, lab, range(1, n + 1))
big = (lab == (1 + int(np.argmax(sizes))))  # 最大连通域 = 文字
ys = np.where(big.any(axis=1))[0]
xs = np.where(big.any(axis=0))[0]
text = t[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1, :]
text_img = Image.fromarray(text)
text_img.save(f"{BASE}/text.png")
print(f"文字裁出 {text_img.size}，连通域总数 {n}（水印已排除）")

# ── 2) 横向 logo：bolt + Thunder ──
bolt = Image.open(f"{BASE}/bolt.png").convert("RGBA")
bh = 560                                  # logo 里闪电高度
bw = int(bolt.width * bh / bolt.height)
bolt_r = bolt.resize((bw, bh), Image.LANCZOS)

th = int(bh * 0.46)                       # 文字高度约为闪电的 46%
tw = int(text_img.width * th / text_img.height)
text_r = text_img.resize((tw, th), Image.LANCZOS)

gap = 36
W = bw + gap + tw
H = bh
canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
canvas.paste(bolt_r, (0, 0), bolt_r)
canvas.paste(text_r, (bw + gap, (H - th) // 2 + int(bh * 0.04)), text_r)  # 微下沉对齐视觉重心
canvas.save(f"{PUB}/logo_dark.png")
canvas.save(f"{PUB}/logo_light.png")      # 深底浅底都适用（金黄自带亮度）
print(f"logo 拼好 {canvas.size} -> public/logo_dark.png + logo_light.png")

# ── 3) favicon：闪电放方形画布 ──
S = 256
sq = Image.new("RGBA", (S, S), (0, 0, 0, 0))
scale = (S * 0.86) / bolt.height
bs = bolt.resize((int(bolt.width * scale), int(S * 0.86)), Image.LANCZOS)
sq.paste(bs, ((S - bs.width) // 2, (S - bs.height) // 2), bs)
sq.save(f"{PUB}/favicon.png")
sq.save(f"{PUB}/favicon.ico", sizes=[(64, 64), (32, 32), (16, 16)])
print(f"favicon -> public/favicon.png + favicon.ico")
