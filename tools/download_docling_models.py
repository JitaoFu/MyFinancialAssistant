from pathlib import Path
artifacts_path = "D:\\llm\\docling\\models"  # 模型存储路径
from docling.utils.model_downloader import download_models  # 导入模型下载工具
download_models(output_dir=Path(artifacts_path), progress=True)  # 下载模型