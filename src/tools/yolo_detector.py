import cv2
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO


# ===================== Core Utils =====================
def save_image_features(features_json: str, save_path: str) -> bool:
    """Save extracted image features JSON to disk."""
    if not features_json:
        print("特征数据为空，保存失败")
        return False

    save_dir = os.path.dirname(save_path)
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
        print(f"已创建保存目录：{save_dir}")

    try:
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(features_json)
        print(f"图片特征已保存至：{save_path}")
        return True
    except Exception as e:
        print(f"保存特征文件失败：{e}")
        return False


# ===================== Dataset + Train =====================
def create_dataset_yaml(dataset_root, output_yaml_path="transformer_defect_9cls.yaml"):
    """Create YOLO dataset yaml for 9-class defect training layout."""
    defect_classes = {
        0: "fire_hazard",
        1: "potential_overheat",
        2: "rust_corrosion",
        3: "cabinet_damage",
        4: "oil_leak",
        5: "structural_instability",
        6: "wire_overload",
        7: "potential_fault",
        8: "loose_joint",
    }

    dataset_root = str(Path(dataset_root).resolve())
    yaml_content = f"""# Transformer defect dataset config (9 classes)
path: {dataset_root}
train: train/images
val: val/images
test:

names:
"""
    for cls_id, cls_name in defect_classes.items():
        yaml_content += f"  {cls_id}: {cls_name}\n"

    with open(output_yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"9类缺陷数据集配置文件已生成：{output_yaml_path}")
    return output_yaml_path


def train_transformer_defect_model(dataset_root, epochs=100, batch_size=16, imgsz=640):
    """Train YOLO model with 8G-friendly defaults."""
    yaml_path = create_dataset_yaml(dataset_root)

    try:
        model = YOLO("yolo11n.pt")
        print("成功加载YOLOv11n预训练模型")
    except Exception as e:
        print(f"加载预训练模型失败：{e}")
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        if gpu_mem < 6:
            batch_size = 4
            print(f"检测到GPU显存{gpu_mem:.1f}GB < 6GB，自动调整batch_size={batch_size}")

    print(f"开始训练模型，设备：{device} | 批次：{batch_size} | 尺寸：{imgsz}")
    try:
        results = model.train(
            data=yaml_path,
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            device=device,
            pretrained=True,
            lr0=0.01,
            lrf=0.01,
            optimizer="AdamW",
            cos_lr=True,
            patience=20,
            save=True,
            save_period=10,
            val=True,
            verbose=True,
            conf=0.25,
            iou=0.45,
            cache=True,
            plots=True,
            augment=True,
            mixup=0.1,
            copy_paste=0.1,
            project="runs/detect",
            name="train",
            exist_ok=True,
        )
    except Exception as e:
        print(f"模型训练失败：{e}")
        return None

    best_model_path = Path(results.save_dir) / "weights" / "best.pt"
    if best_model_path.exists():
        print(f"模型训练完成，最佳模型保存路径：{best_model_path}")
        return str(best_model_path)

    print("未找到最佳模型文件")
    return None


# ===================== Serialization + Preprocess =====================
def clean_for_json(obj):
    """Recursively convert NumPy/Tensor values to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(elem) for elem in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if hasattr(obj, "cpu") and hasattr(obj, "numpy"):
        return clean_for_json(obj.cpu().numpy())
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    return str(obj)


def preprocess_image(image_path: str):
    """Validate and load image, auto-convert grayscale images to RGB."""
    img_path = Path(image_path).resolve()
    if not img_path.exists():
        raise FileNotFoundError(f"图片不存在: {img_path}")
    if not img_path.is_file():
        raise IsADirectoryError(f"输入是目录，非图片: {img_path}")

    valid_formats = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".pgm", ".ppm"}
    if img_path.suffix.lower() not in valid_formats:
        raise ValueError(f"不支持格式{img_path.suffix.lower()}，仅支持: {valid_formats}")

    return Image.open(img_path).convert("RGB")


# ===================== Inference =====================
def extract_transformer_defect_features(
    image_path,
    model_path="yolo11n.pt",
    cached_model: Optional[YOLO] = None,
    save_plot_dir: str = "./detect_plots_9cls_8G",
    infer_conf: float = 0.1,
    infer_iou: float = 0.45,
    infer_imgsz: int = 640,
    use_tta: bool = False,
) -> Optional[str]:
    """
    Extract transformer defect features from image.

    Agent compatibility:
    - Keeps `cached_model` parameter so `src/tools/__init__.py` can reuse preloaded YOLO.
    - Keeps key output fields used by D-S: `image_status`, `defect_count`, `defects[].class_name`.
    """
    try:
        if cached_model is not None:
            model = cached_model
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print("[YOLO] 复用缓存模型，无重复加载")
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = YOLO(model_path)
            model.to(device)
    except Exception as e:
        print(f"加载模型失败：{e}")
        return None

    try:
        img = preprocess_image(str(image_path))
        img_name = Path(image_path).name
    except Exception as e:
        print(f"图片预处理失败: {e}")
        return None

    try:
        results = model(
            img,
            device=device,
            verbose=False,
            conf=infer_conf,
            iou=infer_iou,
            imgsz=infer_imgsz,
            augment=use_tta,
        )
    except Exception as e:
        print(f"模型推理失败：{e}")
        return None

    if not results or len(results) == 0:
        return None

    result0 = results[0]
    detections = result0.boxes

    model_names = result0.names if hasattr(result0, "names") else {}
    defect_classes = model_names if isinstance(model_names, dict) else {i: n for i, n in enumerate(model_names)}

    defect_features = {
        "image_path": str(Path(image_path).resolve()),
        "image_name": img_name,
        "defect_count": 0,
        "defects": [],
        "model_info": "YOLO transformer defect detector",
        "feature_version": "v4_agent_compatible",
        "defect_classes": defect_classes,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
    }

    if detections is not None and len(detections) > 0:
        defect_features["defect_count"] = int(len(detections))
        img_h, img_w = result0.orig_shape

        for i, box in enumerate(detections):
            class_id = int(box.cls.cpu().numpy()[0])
            confidence = float(box.conf.cpu().numpy()[0])
            x1, y1, x2, y2 = box.xyxy.cpu().numpy()[0]

            raw_name = defect_classes.get(class_id, f"unknown_defect_{class_id}")
            class_name = raw_name

            defect_info = {
                "defect_id": i + 1,
                "class_id": class_id,
                "class_name": class_name,
                "raw_class_name": raw_name,
                "confidence": confidence,
                "bbox": {
                    "xmin": float(x1),
                    "ymin": float(y1),
                    "xmax": float(x2),
                    "ymax": float(y2),
                    "width": float(x2 - x1),
                    "height": float(y2 - y1),
                },
                "relative_bbox": {
                    "x_center": float(((x1 + x2) / 2) / img_w),
                    "y_center": float(((y1 + y2) / 2) / img_h),
                    "width": float((x2 - x1) / img_w),
                    "height": float((y2 - y1) / img_h),
                },
                "image_size": {"width": int(img_w), "height": int(img_h)},
            }
            defect_features["defects"].append(defect_info)

    if defect_features["defect_count"] == 0:
        defect_features["image_status"] = "normal"
        defect_features["detection_conclusion"] = "图片正常，未检测到缺陷"
    else:
        defect_features["image_status"] = "defective"
        detected_types = sorted({d["class_name"] for d in defect_features["defects"]})
        defect_features["detection_conclusion"] = (
            f"图片存在{defect_features['defect_count']}处缺陷，涉及类型：{', '.join(detected_types)}"
        )

    try:
        plot_dir = Path(save_plot_dir).resolve()
        plot_dir.mkdir(exist_ok=True, parents=True)
        plot_save_path = plot_dir / "detectresult.jpg"

        plot_img = result0.plot(conf=0.1)
        cv2.imwrite(str(plot_save_path), plot_img)
        cv2.imwrite("./detect_result.jpg", plot_img)  # Keep historical output path used by project

        defect_features["detection_plot_path"] = str(plot_save_path)
    except Exception as e:
        print(f"保存检测框图片失败：{e}")
        defect_features["detection_plot_path"] = None

    try:
        return json.dumps(clean_for_json(defect_features), ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"JSON序列化失败：{e}")
        return None


def extract_test_set_features(
    test_images_dir,
    model_path,
    output_json_path="test_set_features_9cls_8G.json",
    save_plot_dir: str = "./detect_plots_9cls_8G/batch",
):
    """Batch extract image features for a test folder."""
    test_images_dir = Path(test_images_dir).resolve()
    if not test_images_dir.exists():
        raise FileNotFoundError(f"测试集目录不存在：{test_images_dir}")
    if not test_images_dir.is_dir():
        raise NotADirectoryError(f"输入非目录：{test_images_dir}")

    valid_formats = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".pgm", ".ppm"}
    test_images: List[Path] = []
    for ext in valid_formats:
        test_images.extend(test_images_dir.glob(f"*{ext}"))
        test_images.extend(test_images_dir.glob(f"*{ext.upper()}"))
    test_images = sorted(test_images)

    if not test_images:
        print("测试集无有效图片")
        return None

    all_features = []
    print(f"开始批量处理 {len(test_images)} 张图片...")
    for img_path in test_images:
        try:
            features_json = extract_transformer_defect_features(
                str(img_path),
                model_path,
                save_plot_dir=save_plot_dir,
            )
            if features_json:
                all_features.append(json.loads(features_json))
                print(f"处理完成：{img_path.name}")
            else:
                print(f"处理失败：{img_path.name}")
        except Exception as e:
            print(f"处理 {img_path.name} 出错：{e}")

    if not all_features:
        print("无有效特征，保存失败")
        return None

    try:
        output_path = Path(output_json_path).resolve()
        output_path.parent.mkdir(exist_ok=True, parents=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_features, f, ensure_ascii=False, indent=2)
        print(f"批量处理完成，结果保存至：{output_path}")
        return str(output_path)
    except Exception as e:
        print(f"保存批量特征失败：{e}")
        return None


if __name__ == "__main__":
    # -------------------------- 全局配置（8G显存最优参数，仅需核对【测试图路径】） --------------------------
    CONFIG = {
        "dataset_root": r"D:\bysj\data\imagetest\yolo_rgb_dataset\root\autodl-tmp\yolo_rgb_dataset",
        "test_image_path": r"D:\bysj\webwxgetmsgimg-4-_jpg.rf.5bd54bb340919af83a1fbed11bba2413.jpg",
        "epochs": 100,
        "batch_size": 16,
        "imgsz": 800,
        "single_feature_save_path": r"D:\bysj\data\features\transformer_9cls_8G_single.json",
        "batch_feature_save_path": r"D:\bysj\data\features\transformer_9cls_8G_batch.json",
        # 单独运行时，带框图直接保存到 D:\bysj 下
        "detect_plot_dir": r"D:\bysj",
        "train_model": False,
        "trained_model_path": r"D:\bysj\models\train_9cls_8G\weights\best.pt",
    }

    # -------------------------- 步骤1：模型训练/加载 --------------------------
    best_model_path = None
    if CONFIG["train_model"]:
        print("===== 开始训练9类变压器缺陷检测模型（8G显存最优配置） =====")
        best_model_path = train_transformer_defect_model(
            dataset_root=CONFIG["dataset_root"],
            epochs=CONFIG["epochs"],
            batch_size=CONFIG["batch_size"],
            imgsz=CONFIG["imgsz"],
        )
        if not best_model_path:
            print("模型训练失败，退出")
            raise SystemExit(1)
    else:
        trained_model = Path(CONFIG["trained_model_path"]).resolve()
        if trained_model.exists():
            best_model_path = str(trained_model)
            print(f"加载已训练9类缺陷模型：{best_model_path}")
        else:
            print(f"已训练模型不存在：{trained_model}")
            raise SystemExit(1)

    # -------------------------- 步骤2：单张图片特征提取 --------------------------
    print("\n===== 单张图片9类缺陷特征提取 =====")
    if CONFIG["test_image_path"] and Path(CONFIG["test_image_path"]).exists():
        test_img = Path(CONFIG["test_image_path"]).resolve()
        features_json = extract_transformer_defect_features(
            image_path=str(test_img),
            model_path=best_model_path,
            save_plot_dir=CONFIG["detect_plot_dir"],
        )
        if features_json:
            print("\n提取的9类缺陷特征（JSON格式）：")
            print(features_json)
            save_image_features(features_json, CONFIG["single_feature_save_path"])

            parsed_features = json.loads(features_json)
            print(f"\n最终检测结论：{parsed_features['detection_conclusion']}")
            if parsed_features["image_status"] == "defective":
                print("\n缺陷详情：")
                for defect in parsed_features["defects"]:
                    print(
                        f"缺陷{defect['defect_id']} | 类型：{defect['class_name']} | "
                        f"置信度：{defect['confidence']:.4f}"
                    )
        else:
            print("单张特征提取失败")
    else:
        print("单张测试图路径无效，跳过单张提取")

    # -------------------------- 步骤3：批量提取测试集特征（按需打开） --------------------------
    # print("\n===== 批量提取9类缺陷特征 =====")
    # test_images_dir = Path(CONFIG["dataset_root"]) / "test" / "images"
    # extract_test_set_features(
    #     test_images_dir=str(test_images_dir),
    #     model_path=best_model_path,
    #     output_json_path=CONFIG["batch_feature_save_path"],
    #     save_plot_dir=Path(CONFIG["detect_plot_dir"]) / "batch",
    # )
