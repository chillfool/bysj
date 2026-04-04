import json
import numpy as np
import os
from pathlib import Path
from typing import Dict, List, Optional, Union
from datetime import datetime


# ===================== 改良D-S证据理论核心配置 =====================
# 统一识别框架Θ（整合所有模型的缺陷+正常，唯一判别维度）
# 框架说明：包含日志/油色谱/图片的所有独缺陷类型 + 正常，共9类
UNIFIED_FRAME = [
    "overheating",  # 过热（BERT/CNN）
    "discharge",  # 放电（BERT/CNN）
    "moisture",  # 受潮（BERT/CNN）
    "solid_insulation_aging",  # 固体绝缘老化（BERT/CNN）
    "fire",  # 起火（BERT/YOLO）
    "oil_leakage",  # 漏油（BERT/YOLO）
    "foreign_body",  # 异物（YOLO独有）
    "damage",  # 破损（YOLO独有）
    "normal"  # 设备正常（所有模型）
]
# 类别中文映射
CN_MAPPING = {
    "overheating": "过热",
    "discharge": "放电",
    "moisture": "受潮",
    "solid_insulation_aging": "固体绝缘老化",
    "fire": "起火",
    "oil_leakage": "漏油",
    "foreign_body": "异物",
    "damage": "破损",
    "normal": "设备正常"
}
# 三个模型 → 统一框架的映射表
MODEL_TO_UNIFIED = {
    # BERT（日志）：原7类索引→统一框架名称（对应fault_mapping）
    "bert": {
        0: "overheating", 1: "discharge", 2: "moisture",
        3: "solid_insulation_aging", 4: "fire", 5: "oil_leakage", 6: "normal"
    },
    # CNN（油色谱）：原5类索引→统一框架名称（对应defect_mapping）
    "cnn": {
        0: "overheating", 1: "discharge", 2: "moisture",
        3: "solid_insulation_aging", 4: "normal"
    },
    # YOLO（图片）：原4类索引→统一框架名称（无检测则为normal）
    "yolo": {
        0: "fire", 1: "oil_leakage", 2: "foreign_body", 3: "damage"
    }
}
# YOLO 9类标签到融合类别映射（来源：models/test.py）
YOLO9_TO_UNIFIED = {
    "fire_hazard": "fire",
    "potential_overheat": "overheating",
    "rust_corrosion": "damage",
    "cabinet_damage": "damage",
    "oil_leak": "oil_leakage",
    "structural_instability": "damage",
    "wire_overload": "overheating",
    "potential_fault": "discharge",
    "loose_joint": "damage"
}
# 模型权重（可根据业务调整，比如认为图片YOLO更可靠则权重高，默认等权）
MODEL_WEIGHTS = {"bert": 1.0, "cnn": 1.0, "yolo": 1.0}


# ===================== 改良D-S证据理论核心实现（Murphy平均法，解决冲突问题） =====================
class DSEvidenceFusion:
    def __init__(
            self,
            unified_frame: List[str] = UNIFIED_FRAME,
            model_weights: Dict[str, float] = MODEL_WEIGHTS,
            conf_thresh: float = 0.5,  # 融合后置信度阈值，低于则模糊
            unknown_thresh: float = 0.3  # 不确定度阈值，高于则模糊
    ):
        """
        改良D-S证据理论融合器（Murphy平均法），适配变压器三源数据融合
        :param unified_frame: 统一识别框架Θ
        :param model_weights: 各模型权重（等权/加权）
        :param conf_thresh: 融合后最终结果置信度阈值
        :param unknown_thresh: 不确定度mass(Θ)阈值
        """
        self.frame = unified_frame
        self.frame_idx = {cls: i for i, cls in enumerate(self.frame)}  # 框架→索引
        self.n = len(self.frame)
        self.model_weights = model_weights
        self.conf_thresh = conf_thresh
        self.unknown_thresh = unknown_thresh
        self.total_weight = sum(model_weights.values())  # 权重和，用于归一化

    def _normalize_bpa(self, bpa: np.ndarray) -> np.ndarray:
        """归一化BPA，保证所有焦元mass和为1"""
        bpa_sum = np.sum(bpa)
        if bpa_sum == 0:
            return np.zeros_like(bpa)
        return bpa / bpa_sum

    def _dempster_combination(self, bpa1: np.ndarray, bpa2: np.ndarray) -> np.ndarray:
        """
        原始D-S合成规则（两两融合）
        :param bpa1: 证据1的BPA（含普通焦元+不确定焦元，最后一位为mass(Θ)）
        :param bpa2: 证据2的BPA
        :return: 融合后的BPA
        """
        # 初始化融合结果（n个普通焦元 + 1个不确定焦元Θ）
        fused_bpa = np.zeros(self.n + 1)
        # 计算冲突系数K
        K = 0.0
        for i in range(self.n):
            for j in range(self.n):
                if i != j:  # 互斥焦元，冲突
                    K += bpa1[i] * bpa2[j]
        if K == 1:  # 完全冲突，无法融合，返回等概率
            return np.ones(self.n + 1) / (self.n + 1)

        # 合成普通焦元
        for i in range(self.n):
            # 情况1：a∩b=a（b包含a）
            same_cls = bpa1[i] * bpa2[i]
            # 情况2：a∩Θ=a
            with_unknown = bpa1[i] * bpa2[-1] + bpa1[-1] * bpa2[i]
            fused_bpa[i] = (same_cls + with_unknown) / (1 - K)

        # 合成不确定焦元Θ：Θ∩Θ=Θ
        fused_bpa[-1] = (bpa1[-1] * bpa2[-1]) / (1 - K)
        return self._normalize_bpa(fused_bpa)

    def murphy_fusion(self, bpa_list: List[np.ndarray], model_names: List[str]) -> np.ndarray:
        """
        Murphy改良融合法（核心：解决原始D-S冲突问题）
        步骤：1. 对所有BPA按模型权重加权平均 2. 用原始D-S规则融合n-1次
        :param bpa_list: 各模型的BPA列表（每个BPA：[mass(c1), mass(c2), ..., mass(cn), mass(Θ)]）
        :param model_names: 对应模型名称（用于取权重）
        :return: 最终融合后的BPA
        """
        if len(bpa_list) == 0:
            raise ValueError("无有效BPA证据，无法融合")
        if len(bpa_list) == 1:
            return bpa_list[0]

        # 1. 按模型权重加权平均所有BPA
        avg_bpa = np.zeros_like(bpa_list[0])
        for bpa, model in zip(bpa_list, model_names):
            weight = self.model_weights.get(model, 1.0) / self.total_weight
            avg_bpa += bpa * weight
        avg_bpa = self._normalize_bpa(avg_bpa)

        # 2. 用原始D-S规则融合n-1次（Murphy法核心）
        fused_bpa = avg_bpa
        for _ in range(len(bpa_list) - 1):
            fused_bpa = self._dempster_combination(fused_bpa, avg_bpa)

        return self._normalize_bpa(fused_bpa)

    def generate_bpa(self, model_type: str, model_conf: Dict[str, float], is_fuzzy: bool = False) -> np.ndarray:
        """
        将单个模型的置信度转换为BPA（基本概率赋值）
        :param model_type: 模型类型（bert/cnn/yolo）
        :param model_conf: 模型对统一框架的置信度字典 {cls: conf}
        :param is_fuzzy: 模型是否为模糊/疑似样本（是则增加不确定度）
        :return: BPA数组 [mass(c1), mass(c2), ..., mass(cn), mass(Θ)]
        """
        bpa = np.zeros(self.n + 1)  # 前n位：各缺陷/正常，最后1位：不确定度mass(Θ)
        # 分配模型置信度到对应框架
        for cls, conf in model_conf.items():
            if cls in self.frame_idx:
                bpa[self.frame_idx[cls]] = conf * self.model_weights.get(model_type, 1.0)

        # 处理模糊样本：增加不确定度，降低原置信度
        if is_fuzzy:
            fuzzy_reduce = 0.5  # 模糊样本置信度衰减系数
            bpa[:-1] *= fuzzy_reduce
            bpa[-1] = np.sum(bpa[:-1]) * 0.5  # 不确定度分配原置信度的50%

        # 归一化BPA，保证和为1
        bpa = self._normalize_bpa(bpa)
        # 若所有置信度为0，分配等概率到所有焦元
        if np.sum(bpa) == 0:
            bpa[:] = 1.0 / (self.n + 1)
        return bpa

    def fusion_decision(self, fused_bpa: np.ndarray) -> Dict:
        """
        融合后决策：根据BPA和阈值判定最终结果，包含模糊/无法判定逻辑
        :param fused_bpa: 融合后的BPA数组
        :return: 结构化决策结果
        """
        # 提取各焦元的mass值
        cls_mass = fused_bpa[:-1]
        unknown_mass = fused_bpa[-1]  # mass(Θ) 不确定度
        # 找到最大mass的类别索引和值
        max_mass_idx = np.argmax(cls_mass)
        max_mass_cls = self.frame[max_mass_idx]
        max_mass_val = cls_mass[max_mass_idx]

        # 决策逻辑
        is_definite = True
        final_cls = max_mass_cls
        final_conf = round(max_mass_val, 4)
        decision_note = "判别结果明确"
        # 条件1：融合后置信度低于阈值 → 模糊
        if max_mass_val < self.conf_thresh:
            is_definite = False
            final_cls = "fuzzy"
            final_conf = 0.0
            decision_note = f"融合后置信度{max_mass_val:.4f}低于阈值{self.conf_thresh}，无法明确判定"
        # 条件2：不确定度高于阈值 → 模糊
        elif unknown_mass > self.unknown_thresh:
            is_definite = False
            final_cls = "fuzzy"
            final_conf = 0.0
            decision_note = f"证据不确定度{unknown_mass:.4f}高于阈值{self.unknown_thresh}，证据冲突/信息不足"

        # 修复：遍历类别+索引，匹配cls_mass中的值
        all_mass_en = {cls: round(float(cls_mass[i]), 4) for i, cls in enumerate(self.frame)}
        all_mass_cn = {CN_MAPPING[cls]: round(float(cls_mass[i]), 4) for i, cls in enumerate(self.frame)}
        # 按mass值降序排序
        sorted_mass_en = dict(sorted(all_mass_en.items(), key=lambda x: x[1], reverse=True))
        sorted_mass_cn = dict(sorted(all_mass_cn.items(), key=lambda x: x[1], reverse=True))

        return {
            "final_result_en": final_cls,
            "final_result_cn": CN_MAPPING.get(final_cls, "日志特征模糊，无法明确判定"),
            "final_confidence": final_conf,
            "is_definite": is_definite,  # 是否明确判定
            "is_normal": (final_cls == "normal") and is_definite,
            "is_fault": (final_cls in self.frame and final_cls != "normal") and is_definite,
            "is_fuzzy": not is_definite,
            "unknown_mass": round(float(unknown_mass), 4),  # 证据不确定度mass(Θ)
            "decision_note": decision_note,
            "all_mass_en": all_mass_en,  # 所有类别mass值（英文）
            "all_mass_cn": all_mass_cn,  # 所有类别mass值（中文）
            "sorted_mass_en": sorted_mass_en,  # 降序排列（英文）
            "sorted_mass_cn": sorted_mass_cn,  # 降序排列（中文）
            "fusion_config": {
                "confidence_threshold": self.conf_thresh,
                "unknown_threshold": self.unknown_thresh,
                "model_weights": self.model_weights,
                "unified_frame": self.frame
            }
        }


# ===================== 三源JSON文件解析与置信度映射 =====================
class TransformerDataParser:
    def __init__(self, bert_json: str, cnn_json: str, yolo_json: str):
        """
        变压器三源JSON解析器，解析各模型置信度并映射到统一框架
        :param bert_json: BERT日志JSON文件路径
        :param cnn_json: CNN油色谱JSON文件路径
        :param yolo_json: YOLO图片JSON文件路径
        """
        self.bert_path = Path(bert_json)
        self.cnn_path = Path(cnn_json)
        self.yolo_path = Path(yolo_json)
        # 解析后的各模型数据
        self.bert_data = self._load_json(self.bert_path, "bert")
        self.cnn_data = self._load_json(self.cnn_path, "cnn")
        self.yolo_data = self._load_json(self.yolo_path, "yolo")

    def _load_json(self, json_path: Path, model_type: str) -> Optional[Dict]:
        """加载并校验JSON文件，容错处理"""
        if not json_path.exists():
            print(f"【{model_type}】JSON文件不存在：{json_path.absolute()}")
            return None
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            print(f"【{model_type}】JSON文件解析成功：{json_path.absolute()}")
            return data
        except Exception as e:
            print(f"【{model_type}】JSON解析失败：{str(e)}")
            return None

    def _parse_bert_conf(self) -> (Dict[str, float], bool):
        """解析BERT日志JSON的置信度，映射到统一框架，返回{cls: conf} + 是否模糊"""
        if not self.bert_data:
            return {cls: 0.0 for cls in UNIFIED_FRAME}, True
        fault_result = self.bert_data.get("fault_prediction_result", {})
        bert_conf = fault_result.get("all_probs_en", {})
        is_fuzzy = bool(fault_result.get("is_fuzzy", True))
        if not bert_conf:
            return {cls: 0.0 for cls in UNIFIED_FRAME}, True
        # 映射到统一框架
        unified_conf = {cls: 0.0 for cls in UNIFIED_FRAME}
        for en_cls, conf in bert_conf.items():
            if en_cls in unified_conf:
                unified_conf[en_cls] = conf
        return unified_conf, is_fuzzy

    def _parse_cnn_conf(self) -> (Dict[str, float], bool):
        """解析CNN油色谱JSON的置信度，映射到统一框架，返回{cls: conf} + 是否模糊"""
        if not self.cnn_data:
            return {cls: 0.0 for cls in UNIFIED_FRAME}, True
        fault_result = self.cnn_data.get("fault_prediction", {})
        cnn_conf = fault_result.get("all_class_probabilities", {})
        is_fuzzy = bool(fault_result.get("is_suspected", True))
        if not cnn_conf:
            return {cls: 0.0 for cls in UNIFIED_FRAME}, True
        # 映射到统一框架
        unified_conf = {cls: 0.0 for cls in UNIFIED_FRAME}
        for en_cls, conf in cnn_conf.items():
            if en_cls in unified_conf:
                unified_conf[en_cls] = conf
        return unified_conf, is_fuzzy

    def _parse_yolo_conf(self) -> (Dict[str, float], bool):
        """解析YOLO图片JSON的置信度，映射到统一框架，返回{cls: conf} + 是否模糊"""
        if not self.yolo_data:
            return {cls: 0.0 for cls in UNIFIED_FRAME}, True
        # YOLO逻辑：有缺陷取最高置信度，无缺陷则normal=1.0
        is_fuzzy = False
        unified_conf = {cls: 0.0 for cls in UNIFIED_FRAME}
        if self.yolo_data.get("image_status") == "normal":
            unified_conf["normal"] = 1.0
        else:
            # 提取所有缺陷的置信度，取最高的作为该类置信度
            defect_confs = {}
            for defect in self.yolo_data.get("defects", []):
                raw_cls_name = defect["class_name"]
                cls_name = YOLO9_TO_UNIFIED.get(raw_cls_name, raw_cls_name)
                conf = defect["confidence"]
                if cls_name not in defect_confs or conf > defect_confs[cls_name]:
                    defect_confs[cls_name] = conf
            # 映射到统一框架并归一化
            conf_sum = sum(defect_confs.values())
            for cls_name, conf in defect_confs.items():
                unified_conf[cls_name] = conf / conf_sum if conf_sum > 0 else 0.0
        # YOLO无模糊逻辑，若无检测结果则为模糊
        if self.yolo_data.get("defect_count", 0) == 0 and self.yolo_data.get("image_status") != "normal":
            is_fuzzy = True
        return unified_conf, is_fuzzy

    def parse_all(self) -> Dict[str, Dict]:
        """解析所有模型的置信度，返回结构化结果"""
        bert_conf, bert_fuzzy = self._parse_bert_conf()
        cnn_conf, cnn_fuzzy = self._parse_cnn_conf()
        yolo_conf, yolo_fuzzy = self._parse_yolo_conf()
        return {
            "bert": {"conf": bert_conf, "is_fuzzy": bert_fuzzy, "valid": self.bert_data is not None},
            "cnn": {"conf": cnn_conf, "is_fuzzy": cnn_fuzzy, "valid": self.cnn_data is not None},
            "yolo": {"conf": yolo_conf, "is_fuzzy": yolo_fuzzy, "valid": self.yolo_data is not None}
        }


def _normalized_entropy(prob_list: List[float]) -> float:
    """返回归一化熵 H in [0,1]，越小表示分布越集中。"""
    arr = np.array(prob_list, dtype=np.float64)
    arr = arr[arr > 0]
    if arr.size <= 1:
        return 0.0
    p = arr / np.sum(arr)
    h = -np.sum(p * np.log(p + 1e-12))
    return float(h / np.log(len(p)))


def _calc_source_reliability(conf_dict: Dict[str, float], is_fuzzy: bool) -> float:
    """
    基于初检概率分布计算证据可靠度：
    - max_prob：主类别置信度
    - margin：top1-top2 间隔
    - certainty：1-归一化熵
    """
    vals = [float(v) for v in conf_dict.values() if v is not None]
    if not vals:
        return 0.15

    vals_sorted = sorted(vals, reverse=True)
    top1 = vals_sorted[0]
    top2 = vals_sorted[1] if len(vals_sorted) > 1 else 0.0
    margin = max(0.0, top1 - top2)
    certainty = 1.0 - _normalized_entropy(vals)

    reliability = 0.50 * top1 + 0.30 * margin + 0.20 * certainty
    if is_fuzzy:
        reliability *= 0.60

    # 防止某一源被完全抹除，也避免过度放大
    reliability = float(np.clip(reliability, 0.15, 1.20))
    return reliability


def _build_dynamic_weights(model_data: Dict[str, Dict], valid_models: List[str]) -> Dict[str, float]:
    """由初检结果生成动态权重，并归一化到“均值约为1”的尺度。"""
    raw_weights = {
        m: _calc_source_reliability(model_data[m]["conf"], bool(model_data[m]["is_fuzzy"]))
        for m in valid_models
    }
    if not raw_weights:
        return {}

    total = sum(raw_weights.values())
    if total <= 0:
        return {m: 1.0 for m in valid_models}

    scale = len(valid_models)
    return {m: round((w / total) * scale, 4) for m, w in raw_weights.items()}


# ===================== 主融合流程：解析JSON → 生成BPA → D-S融合 → 决策 → 保存结果 =====================
def transformer_three_source_fusion(
        bert_json_path: str,
        cnn_json_path: str,
        yolo_json_path: str,
        save_path: str,
        conf_thresh: float = 0.5,
        unknown_thresh: float = 0.3
) -> Optional[str]:
    """
    变压器三源数据（日志/油色谱/图片）D-S证据理论联合判别主函数
    :param bert_json_path: BERT生成的JSON文件路径
    :param cnn_json_path: CNN生成的JSON文件路径
    :param yolo_json_path: YOLO生成的JSON文件路径
    :param save_path: 融合结果保存路径
    :param conf_thresh: 融合置信度阈值
    :param unknown_thresh: 不确定度阈值
    :return: 保存路径（失败返回None）
    """
    print("===== 开始变压器三源数据D-S证据理论联合判别 =====")
    # 1. 解析三源JSON文件
    parser = TransformerDataParser(bert_json_path, cnn_json_path, yolo_json_path)
    model_data = parser.parse_all()
    # 过滤无效模型（JSON解析失败的模型）
    valid_models = [m for m in model_data if model_data[m]["valid"]]
    if not valid_models:
        print("所有模型JSON文件均无效，无法融合")
        return None
    print(f"有效证据源：{valid_models}（共{len(valid_models)}个）")

    # 2.1 动态证据权重：由初检概率分布质量自动估计
    dynamic_weights = _build_dynamic_weights(model_data, valid_models)

    # 2. 初始化D-S融合器
    dse = DSEvidenceFusion(
        unified_frame=UNIFIED_FRAME,
        model_weights=dynamic_weights,
        conf_thresh=conf_thresh,
        unknown_thresh=unknown_thresh
    )

    # 3. 为每个有效模型生成BPA
    bpa_list = []
    model_names = []
    for model in valid_models:
        conf = model_data[model]["conf"]
        is_fuzzy = model_data[model]["is_fuzzy"]
        bpa = dse.generate_bpa(model, conf, is_fuzzy)
        bpa_list.append(bpa)
        model_names.append(model)
        print(f"【{model}】BPA生成完成：{dict(zip(UNIFIED_FRAME + ['未知(Θ)'], [round(x, 4) for x in bpa]))}")

    # 4. 改良D-S融合（Murphy法）
    fused_bpa = dse.murphy_fusion(bpa_list, model_names)
    print(f"融合后总BPA：{dict(zip(UNIFIED_FRAME + ['未知(Θ)'], [round(x, 4) for x in fused_bpa]))}")

    # 5. 融合后决策
    fusion_result = dse.fusion_decision(fused_bpa)

    # 6. 构造结构化融合结果（和原JSON格式统一）
    structured_result = {
        "fusion_basic_info": {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "evidence_sources": valid_models,
            "model_weights": dynamic_weights,
            "unified_frame": UNIFIED_FRAME,
            "file_paths": {
                "bert_json": bert_json_path,
                "cnn_json": cnn_json_path,
                "yolo_json": yolo_json_path
            }
        },
        "original_model_data": {  # 保留各模型原始结果，便于溯源
            model: {
                "confidence_unified": model_data[model]["conf"],
                "is_fuzzy": model_data[model]["is_fuzzy"],
                "valid": model_data[model]["valid"]
            } for model in model_data
        },
        "bpa_info": {  # BPA信息，便于分析证据质量
            "each_model_bpa": {
                model: dict(zip(UNIFIED_FRAME + ['未知(Θ)'], [round(x, 4) for x in bpa]))
                for model, bpa in zip(model_names, bpa_list)
            },
            "fused_bpa": dict(zip(UNIFIED_FRAME + ['未知(Θ)'], [round(x, 4) for x in fused_bpa])),
            "unknown_mass": fusion_result["unknown_mass"]
        },
        "final_fusion_result": fusion_result,  # 最终融合决策结果
        "cn_mapping": CN_MAPPING,  # 中文映射
        "version": "v1.0_DS_Murphy_Transformer"
    }

    # 7. 保存融合结果到JSON文件
    try:
        # 创建保存目录
        save_dir = Path(os.path.dirname(save_path))
        if save_dir and not save_dir.exists():
            save_dir.mkdir(parents=True, exist_ok=True)
        # 保存JSON（中文正常显示）
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(structured_result, f, ensure_ascii=False, indent=2)
        print(f"三源数据融合完成，结果保存至：{save_path}")
        # 打印核心融合结果（友好展示）
        print("\n" + "=" * 60)
        print("===== 变压器三源数据联合判别核心结果 =====")
        print("=" * 60)
        print(f"最终判定结果：{structured_result['final_fusion_result']['final_result_cn']}")
        print(f"最终置信度：{structured_result['final_fusion_result']['final_confidence']:.4f}")
        print(f"是否明确判定：{structured_result['final_fusion_result']['is_definite']}")
        print(f"是否设备正常：{structured_result['final_fusion_result']['is_normal']}")
        print(f"是否存在缺陷：{structured_result['final_fusion_result']['is_fault']}")
        print(f"证据不确定度：{structured_result['final_fusion_result']['unknown_mass']:.4f}")
        print(f"判定说明：{structured_result['final_fusion_result']['decision_note']}")
        print("=" * 60)
        return save_path
    except Exception as e:
        print(f"保存融合结果失败：{str(e)}")
        return None


# ===================== 主函数（直接运行，修改路径即可） =====================
if __name__ == "__main__":
    # -------------------------- 配置你的三个JSON文件路径和保存路径 --------------------------
    BERT_JSON = r"D:\bysj\data\features\transformer_log_features.json"  # BERT日志JSON
    CNN_JSON = r"D:\bysj\data\features\transformer_oil_features.json"  # CNN油色谱JSON
    YOLO_JSON = r"D:\bysj\data\features\transformer_image_features.json"  # YOLO图片JSON
    FUSION_SAVE_PATH = r"D:\bysj\data\features\transformer_three_source_fusion.json"  # 融合结果保存路径
    # ------------------------------------------------------------------------------------------

    # 执行三源数据融合
    transformer_three_source_fusion(
        bert_json_path=BERT_JSON,
        cnn_json_path=CNN_JSON,
        yolo_json_path=YOLO_JSON,
        save_path=FUSION_SAVE_PATH,
        conf_thresh=0.5,  # 可根据业务调整
        unknown_thresh=0.3
    )
