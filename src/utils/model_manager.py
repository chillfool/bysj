import sys
from pathlib import Path
import threading

sys.path.append(str(Path(__file__).parent.parent.parent))

from config.settings import settings
import torch


class ModelManager:
    """
    统一模型管理器，单例模式，避免重复加载
    """
    _instance = None
    _models = {}
    _lock = threading.RLock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # ==========================================
    # 1. BERT 模型管理
    # ==========================================
    def get_bert(self):
        """获取 BERT 模型实例"""
        with self._lock:
            if "bert" not in self._models:
                print("[ModelManager] 正在加载 BERT 模型...")
                from src.tools.bert_analyzer import TransformerLogBERT

                # 直接初始化，让它内部自己处理加载
                model = TransformerLogBERT(model_path=settings.BERT_MODEL_PATH)

                # 强制设为评估模式
                if hasattr(model, 'classifier'): model.classifier.eval()
                if hasattr(model, 'base_model'): model.base_model.eval()

                self._models["bert"] = model
                print("[ModelManager] BERT 加载成功！")
        return self._models["bert"]

    # ==========================================
    # 2. CNN 模型管理
    # ==========================================
    def get_cnn(self):
        """获取 CNN 模型实例 (返回 model 和 scaler)"""
        with self._lock:
            if "cnn" not in self._models:
                print("[ModelManager] 正在加载 CNN 模型...")
                from src.tools.cnn_diagnoser import MultiScaleOilChromatogramCNN

                # 自动选择设备
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

                # torch.load 流程
                checkpoint = torch.load(settings.CNN_MODEL_PATH, map_location="cpu", weights_only=False)
                scaler = checkpoint["scaler"]
                num_classes = checkpoint["num_classes"]
                input_dim = checkpoint["input_dim"]

                # 初始化模型
                model = MultiScaleOilChromatogramCNN(input_dim=input_dim, num_classes=num_classes)
                model.load_state_dict(checkpoint["model_state_dict"])
                model = model.to(device)
                model.eval()

                # 打包
                self._models["cnn"] = {
                    "model": model,
                    "scaler": scaler,
                    "device": device,
                    "num_classes": num_classes,
                    "input_dim": input_dim
                }
                print("[ModelManager] ✅ CNN 加载成功！")
        return self._models["cnn"]

    # ==========================================
    # 3. YOLO 模型管理
    # ==========================================
    def get_yolo(self):
        """获取 YOLO 模型实例"""
        with self._lock:
            if "yolo" not in self._models:
                print("[ModelManager] 正在加载 YOLO 模型...")
                from ultralytics import YOLO

                # Ultralytics 原生加载方式
                model = YOLO(settings.YOLO_MODEL_PATH)

                # 尝试移到 GPU (如果有)，YOLO 内部会处理好
                if torch.cuda.is_available():
                    model.to('cuda')

                self._models["yolo"] = model
                print("[ModelManager] YOLO 加载成功！")
        return self._models["yolo"]

    def clear_all(self):
        """清空所有模型，释放显存"""
        self._models = {}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[ModelManager] 已释放所有模型资源")


model_manager = ModelManager()
