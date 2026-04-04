import os
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ===================== 通义千问配置 =====================
    DASHSCOPE_API_KEY: str = "API-KEY"  # 请填入
    LLM_MODEL_NAME: str = "qwen3.5-plus"  # 用max做决策，更稳定

    # ===================== 模式开关 =====================
    USE_MOCK: bool = False  # 生产环境设为False

    # ===================== 路径配置 =====================
    BASE_DIR: Path = Path(r"D:\bysj")
    MODELS_DIR: Path = BASE_DIR / "models"
    DATA_DIR: Path = BASE_DIR / "data"
    FEATURES_DIR: Path = DATA_DIR / "features"

    # 模型权重路径
    BERT_MODEL_PATH: str = str(MODELS_DIR / "finetuned_bert_transformer")
    CNN_MODEL_PATH: str = str(MODELS_DIR / "cnn" / "oil_chromatogram_cnn.pth")
    YOLO_MODEL_PATH: str = str(MODELS_DIR / "train_9cls_8G" / "weights" / "best.pt")

    # 临时文件存储 (供D-S融合读取)
    TEMP_BERT_JSON: str = str(FEATURES_DIR / "_temp_bert.json")
    TEMP_CNN_JSON: str = str(FEATURES_DIR / "_temp_cnn.json")
    TEMP_YOLO_JSON: str = str(FEATURES_DIR / "_temp_yolo.json")
    TEMP_DS_JSON: str = str(FEATURES_DIR / "_temp_ds_result.json")

    # ===================== 推理阈值 =====================
    BERT_NORMAL_THRESH: float = 0.7
    BERT_FAULT_THRESH: float = 0.58
    CNN_CONF_THRESH: float = 0.58
    YOLO_CONF_THRESH: float = 0.10
    YOLO_IOU_THRESH: float = 0.45
    YOLO_IMGSZ: int = 800
    YOLO_USE_TTA: bool = True
    DS_CONF_THRESH: float = 0.5
    DS_UNKNOWN_THRESH: float = 0.3

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()

# 确保临时目录存在
os.makedirs(settings.FEATURES_DIR, exist_ok=True)
