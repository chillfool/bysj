import json
import os
import threading
import numpy as np
from datetime import datetime
from pathlib import Path
from langchain_core.tools import tool
from config.settings import settings
from src.utils.model_manager import model_manager

# ========== 原有模型导入 ==========
try:
    from .bert_analyzer import TransformerLogBERT
    from .cnn_diagnoser import extract_oil_chromatogram_features
    from .yolo_detector import extract_transformer_defect_features
    from .ds_fusion import transformer_three_source_fusion
except ImportError as e:
    print(f"⚠️ 警告：模型文件导入失败，请检查文件是否存在: {e}")

# ========== 全局状态管理 ==========
_AGENT_CONTEXT = {
    "bert_result": None, "cnn_result": None, "yolo_result": None,
    "bert_called": False, "cnn_called": False, "yolo_called": False
}
_INFER_LOCK = threading.RLock()


def reset_context():
    global _AGENT_CONTEXT
    _AGENT_CONTEXT = {k: None for k in _AGENT_CONTEXT}
    _AGENT_CONTEXT.update({"bert_called": False, "cnn_called": False, "yolo_called": False})
    # 清理临时文件
    for f in [settings.TEMP_BERT_JSON, settings.TEMP_CNN_JSON, settings.TEMP_YOLO_JSON]:
        if os.path.exists(f): os.remove(f)


# ========== 辅助函数：本地数据扫描 ==========
def _find_latest_file(directory: Path, extensions: list):
    if not directory.exists(): return None
    files = []
    for ext in extensions:
        files.extend(directory.glob(f"*{ext}"))
        files.extend(directory.glob(f"*{ext.upper()}"))
    return max(files, key=lambda x: x.stat().st_mtime) if files else None


def _read_latest_log():
    latest_txt = _find_latest_file(settings.DATA_DIR / "test" / "log", [".txt"])
    if latest_txt:
        try:
            with open(latest_txt, "r", encoding="utf-8") as f:
                content = "".join([l.strip() for l in f.readlines() if l.strip()])
            return content[:500]
        except:
            pass
    return None


def _read_latest_oil():
    latest_csv = _find_latest_file(settings.DATA_DIR / "test" / "oil", [".csv", ".txt"])
    if latest_csv:
        try:
            data = np.loadtxt(latest_csv, delimiter=",", skiprows=1, max_rows=1)
            return data[:7].tolist() if len(data) >= 7 else None
        except:
            pass
    return None


def _read_latest_image():
    img_dirs = [settings.DATA_DIR / "test" / "image"]
    for d in img_dirs:
        f = _find_latest_file(d, [".jpg", ".png", ".jpeg", ".bmp"])
        if f: return str(f.absolute())
    return None


# ==========================================
# 工具 0/5: 本地数据感知
# ==========================================
@tool
def fetch_latest_local_data(dummy_param: str = "scan") -> str:
    """
    【数据感知】当用户没有提供具体数据时，必须首先调用此工具。
    输入: "scan"
    输出: 本地最新数据的结构化信息
    """
    print("\n" + "=" * 40)
    print("[Tool 0/5] 正在扫描本地数据...")

    data = {
        "log_text": _read_latest_log(),
        "gas_data_list": _read_latest_oil(),
        "image_path": _read_latest_image(),
        "scan_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    summary = []
    if data["log_text"]: summary.append("✅ 日志")
    if data["gas_data_list"]: summary.append("✅ 油色谱")
    if data["image_path"]: summary.append(f"✅ 图片: {Path(data['image_path']).name}")
    data["summary"] = "已获取: " + "; ".join(summary) if summary else "❌ 未找到数据"

    print(f"[Tool 0/5] {data['summary']}")
    return json.dumps(data, ensure_ascii=False)


# ==========================================
# 工具 1/5: BERT 日志分析
# ==========================================
@tool
def analyze_inspection_log(log_text: str) -> str:
    """
    【日志分析】分析巡检日志文本。
    输入: log_text (字符串)
    输出: BERT模型返回的原生JSON结果
    """
    print("\n" + "=" * 40)
    print("[Tool 1/5] 正在执行 BERT...")
    try:
        with _INFER_LOCK:
            bert_model = model_manager.get_bert()
            bert_original_json = bert_model.extract_structured_features(
                log_text,
                normal_thresh=settings.BERT_NORMAL_THRESH,
                fault_thresh=settings.BERT_FAULT_THRESH
            )

        # 直接保存原生JSON字符串
        with open(settings.TEMP_BERT_JSON, "w", encoding="utf-8") as f:
            f.write(bert_original_json)

        # 更新上下文与状态
        _AGENT_CONTEXT["bert_result"] = bert_original_json
        _AGENT_CONTEXT["bert_called"] = True

        print("[Tool 1/5] 完成：BERT原生JSON已保存")
        return bert_original_json

    except Exception as e:
        error_json = json.dumps({"status": "error", "message": str(e)}, ensure_ascii=False)
        print(f"[Tool 1/5] 执行失败: {str(e)}")
        return error_json


# ==========================================
# 工具 2/5: CNN 油色谱诊断
# ==========================================
@tool
def analyze_oil_chromatography(gas_data_str: str) -> str:
    """
       【油色谱诊断】分析油色谱数据。
       输入: gas_data_str (JSON数组字符串，如 '[95,50,28,85,1.5,110,1200]')
       输出: CNN模型返回的原生JSON结果
    """
    print("\n" + "=" * 40)
    print("[Tool 2/5] 正在执行 CNN...")
    try:
        with _INFER_LOCK:
            gas_data = json.loads(gas_data_str)
            # 从ModelManager获取缓存模型
            cnn_package = model_manager.get_cnn()

            #传入 cached_model=cnn_package，跳过内部加载
            cnn_original_json = extract_oil_chromatogram_features(
                gas_data,
                settings.CNN_MODEL_PATH,
                conf_thresh=settings.CNN_CONF_THRESH,
                cached_model=cnn_package
            )

        with open(settings.TEMP_CNN_JSON, "w", encoding="utf-8") as f:
            f.write(cnn_original_json)

        _AGENT_CONTEXT["cnn_result"] = cnn_original_json
        _AGENT_CONTEXT["cnn_called"] = True
        print("[Tool 2/5] 完成：CNN推理完成（复用缓存模型）")
        return cnn_original_json

    except Exception as e:
        error_json = json.dumps({"status": "error", "message": str(e)}, ensure_ascii=False)
        print(f"[Tool 2/5] 执行失败: {str(e)}")
        return error_json


# ==========================================
# 工具 3/5: YOLO 图像检测
# ==========================================
@tool
def detect_image_defects(image_path: str) -> str:
    """
    【图像检测】检测图片缺陷。
    输入: image_path (图片本地绝对路径)
    输出: YOLO模型返回的原生JSON结果
    """
    print("\n" + "=" * 40)
    print("[Tool 3/5] 正在执行 YOLO...")
    try:
        with _INFER_LOCK:
            # 从ModelManager获取缓存的YOLO模型
            yolo_model = model_manager.get_yolo()

            #传入 cached_model=yolo_model，跳过内部加载
            yolo_original_json = extract_transformer_defect_features(
                image_path,
                settings.YOLO_MODEL_PATH,
                cached_model=yolo_model,
                infer_conf=settings.YOLO_CONF_THRESH,
                infer_iou=settings.YOLO_IOU_THRESH,
                infer_imgsz=settings.YOLO_IMGSZ,
                use_tta=settings.YOLO_USE_TTA
            )

        with open(settings.TEMP_YOLO_JSON, "w", encoding="utf-8") as f:
            f.write(yolo_original_json)

        _AGENT_CONTEXT["yolo_result"] = yolo_original_json
        _AGENT_CONTEXT["yolo_called"] = True

        print("[Tool 3/5] 完成：YOLO原生JSON已保存")
        return yolo_original_json

    except Exception as e:
        error_json = json.dumps({"status": "error", "message": str(e)}, ensure_ascii=False)
        print(f"[Tool 3/5] 执行失败: {str(e)}")
        return error_json


# ==========================================
# 工具 4/5: D-S 证据融合
# ==========================================
@tool
def run_ds_evidence_fusion(dummy_param: str = "execute") -> str:
    """
    【证据融合】必须在调用完检测工具后调用。
    输入: "execute"
    输出: 最终融合结果
    """
    print("\n" + "=" * 40)
    print("[Tool 4/5] 正在执行 D-S 融合...")

    # 调用状态标记保留
    b_path = settings.TEMP_BERT_JSON if _AGENT_CONTEXT["bert_called"] else None
    c_path = settings.TEMP_CNN_JSON if _AGENT_CONTEXT["cnn_called"] else None
    y_path = settings.TEMP_YOLO_JSON if _AGENT_CONTEXT["yolo_called"] else None

    # 占位符创建逻辑保留
    for p, flag in [(settings.TEMP_BERT_JSON, b_path),
                    (settings.TEMP_CNN_JSON, c_path),
                    (settings.TEMP_YOLO_JSON, y_path)]:
        if not os.path.exists(p):
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"placeholder": True}, f)

    try:
        final_path = transformer_three_source_fusion(
            bert_json_path=settings.TEMP_BERT_JSON,
            cnn_json_path=settings.TEMP_CNN_JSON,
            yolo_json_path=settings.TEMP_YOLO_JSON,
            save_path=settings.TEMP_DS_JSON,
            conf_thresh=settings.DS_CONF_THRESH,
            unknown_thresh=settings.DS_UNKNOWN_THRESH
        )

        with open(final_path, "r", encoding="utf-8") as f:
            ds_res = json.load(f)

        final = ds_res["final_fusion_result"]
        res = {
            "status": "success", "tool": "D-S",
            "final_result": final["final_result_cn"],
            "confidence": final["final_confidence"],
            "is_fault": final["is_fault"],
            "note": final["decision_note"]
        }
        print(f"[Tool 4/5] 完成: {res['final_result']}")
        print("=" * 40)
        return json.dumps(res, ensure_ascii=False)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return json.dumps({"status": "error", "message": str(e)}, ensure_ascii=False)


# ==========================================
# 工具列表
# ==========================================
TOOLS = [
    fetch_latest_local_data,
    analyze_inspection_log,
    analyze_oil_chromatography,
    detect_image_defects,
    run_ds_evidence_fusion
]
