# MyFinancialAssistant 应用镜像
# 模型不进镜像：HF 缓存和 docling 模型在 compose 里挂卷（本机已有，离线可用）
FROM python:3.12-slim

WORKDIR /app

# requirements.txt 为 UTF-8 标准编码。构建时剔除：
# Windows 专属包（pywin32）、torch/torchvision（改装 CPU 版，镜像小 2GB+）、
# 项目自身（lock 里是 git 链接安装，slim 镜像没 git；源码已 COPY，chainlit_app.py 自带 sys.path）
COPY requirements.txt /tmp/requirements.txt
RUN python -c "text=open('/tmp/requirements.txt',encoding='utf-8').read(); \
skip=('pywin32','torch==','torchvision=='); \
lines=[l.strip() for l in text.splitlines() if l.strip() and not l.strip().lower().startswith(skip) and 'git+' not in l]; \
open('/tmp/req.txt','w').write('\n'.join(lines)+'\n')"
RUN pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 \
      --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r /tmp/req.txt

COPY . /app

# Chainlit 需要在自己的目录下启动（.chainlit/config.toml 和 public/ 才生效）
WORKDIR /app/demo
EXPOSE 8000

# 必须 --host 0.0.0.0，否则容器外访问不到
CMD ["python", "-m", "chainlit", "run", "chainlit_app.py", "--headless", "--host", "0.0.0.0", "--port", "8000"]
