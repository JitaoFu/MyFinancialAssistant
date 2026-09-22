# 规矩版 logo：PIL 渲染金色渐变 Thunder（Segoe UI Bold）+ 缩小闪电占比
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

BASE = r"D:\JAVA\MyFinancialAssistant\demo\assets\logo_drafts"
PUB = r"D:\JAVA\MyFinancialAssistant\demo\public"
FONT = r"C:\Windows\Fonts\segoeuib.ttf"
WORD = "Thunder"

# ── 1) 渲染文字：金色竖向渐变 + 柔和外发光 ──
PX = 220  # 字号（大画布渲染再缩，保边缘质量）
font = ImageFont.Font(FONT, PX) if hasattr(ImageFont, "Font") else ImageFont.truetype(FONT, PX)
try:
    font = ImageFont.truetype(FONT, PX)
except Exception:
    font = ImageFont.load_default()

tmp = Image.new("RGBA", (10, 10))
d = ImageDraw.Draw(tmp)
bbox = d.textbbox((0, 0), WORD, font=font)
tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
pad = 60
W, H = tw + pad * 2, th + pad * 2

mask = Image.new("L", (W, H), 0)
md = ImageDraw.Draw(mask)
md.text((pad - bbox[0], pad - bbox[1]), WORD, font=font, fill=255)

# 金色渐变填充（上 #FFE082 亮金 → 下 #F59E0B 橙金，贴合闪电配色）
grad = np.zeros((H, W, 4), dtype=np.uint8)
top = np.array([255, 224, 130], dtype=float)
bot = np.array([245, 158, 11], dtype=float)
for y in range(H):
    c = top + (bot - top) * (y / H)
    grad[y, :, :3] = c.astype(np.uint8)
grad[:, :, 3] = np.array(mask)
text_img = Image.fromarray(grad)

# 外发光：mask 模糊一层暖黄光垫在底下
glow = mask.filter(ImageFilter.GaussianBlur(14))
glow_img = Image.new("RGBA", (W, H), (255, 200, 60, 0))
glow_img.putalpha(glow.point(lambda v: int(v * 0.55)))

layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
layer.alpha_composite(glow_img)
layer.alpha_composite(text_img)

# 收紧 bbox
a = np.array(layer)[:, :, 3]
ys = np.where((a > 16).any(axis=1))[0]
xs = np.where((a > 16).any(axis=0))[0]
text_tight = layer.crop((xs[0], ys[0], xs[-1] + 1, ys[-1] + 1))
text_tight.save(f"{BASE}/text_clean.png")
print(f"规矩版文字 {text_tight.size}")

# ── 2) 拼装：闪电缩小到文字高度的 1.25 倍 ──
bolt = Image.open(f"{BASE}/bolt.png").convert("RGBA")
th2 = text_tight.height
bh = int(th2 * 1.25)
bw = int(bolt.width * bh / bolt.height)
bolt_r = bolt.resize((bw, bh), Image.LANCZOS)

gap = 34
W2 = bw + gap + text_tight.width
H2 = bh
canvas = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
canvas.paste(bolt_r, (0, 0), bolt_r)
# 文字垂直居中，略下沉对齐闪电视觉重心
canvas.paste(text_tight, (bw + gap, (H2 - th2) // 2 + int(H2 * 0.03)), text_tight)
canvas.save(f"{PUB}/logo_dark.png")
canvas.save(f"{PUB}/logo_light.png")
print(f"logo 拼好 {canvas.size}（闪电占比缩小，文字规矩版）")
