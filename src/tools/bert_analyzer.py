import torch
import json
import numpy as np
import os
import shutil
from pathlib import Path
from typing import Dict, List, Union, Tuple
from transformers import (
    BertTokenizer, BertModel, BertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from transformers import logging
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn.functional as F
from tqdm import tqdm
from collections import Counter

# 关闭冗余日志，只显示错误
logging.set_verbosity_error()
# 设置随机种子，保证可复现
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
torch.backends.cudnn.deterministic = True


class TransformerLogBERT:
    def __init__(self,
                 model_path: str = r"D:\bert",
                 num_classes: int = 7,
                 device: str = None,
                 auto_load: bool = True):  # 【新增】auto_load 参数
        """
        :param auto_load: 是否在初始化时自动加载模型。如果只是为了后续加载微调模型，可设为 False。
        """
        self.device = self._auto_select_device(device)
        self.model_path = Path(model_path)
        self.num_classes = num_classes

        self.fault_mapping = {
            0: {"en": "overheating", "cn": "过热"},
            1: {"en": "discharge", "cn": "放电"},
            2: {"en": "moisture", "cn": "受潮"},
            3: {"en": "solid_insulation_aging", "cn": "固体绝缘老化"},
            4: {"en": "fire", "cn": "起火"},
            5: {"en": "oil_leakage", "cn": "漏油"},
            6: {"en": "normal", "cn": "设备正常"}
        }
        self.fault_en2id = {v["en"]: k for k, v in self.fault_mapping.items()}

        # 只有 auto_load 为 True 时才执行初始加载
        if auto_load:
            self._check_local_model()
            self._load_model()

        self.finetuned_model_path = None

    def _load_finetuned_model(self, finetuned_path: str):
        """加载微调后的最优模型权重，避免重复检查路径"""
        print(f"[BERT] 正在加载微调模型：{finetuned_path}")
        self.model_path = Path(finetuned_path)

        # 只有当初始化没加载过，或者路径变了，才检查文件
        if not hasattr(self, 'tokenizer') or self.finetuned_model_path != finetuned_path:
            self._check_local_model()
            self._load_model()

        self.finetuned_model_path = finetuned_path
        print(f"✅ 成功加载微调后模型")

    def _auto_select_device(self, device: str = None) -> str:
        """自动选择运行设备，优先GPU，显存不足/无GPU则切CPU"""
        if device is not None:
            return device
        if torch.cuda.is_available():
            # 检查GPU显存，低于4G强制用CPU
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            if gpu_mem < 4:
                print(f"GPU显存{gpu_mem:.1f}G不足4G，自动切换为CPU")
                return "cpu"
            print(f"使用GPU设备：{torch.cuda.get_device_name(0)}")
            return "cuda"
        else:
            print("无GPU可用，使用CPU设备")
            return "cpu"

    def _check_local_model(self):
        """校验本地BERT模型是否包含核心文件：config.json、pytorch_model.bin、vocab.txt"""
        required_files = ["config.json", "pytorch_model.bin", "vocab.txt"]
        missing_files = [f for f in required_files if not (self.model_path / f).exists()]
        if not self.model_path.exists():
            raise FileNotFoundError(f"本地BERT模型路径不存在：{self.model_path.absolute()}")
        if missing_files:
            raise FileNotFoundError(
                f"本地BERT模型缺失核心文件：{missing_files}\n"
                f"模型路径：{self.model_path.absolute()}\n"
                f"必须包含：{required_files}"
            )

    def _load_model(self):
        """加载BERT分词器、基础特征模型、分类模型（带分类头）"""
        # 加载分词器
        self.tokenizer = BertTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,
            do_lower_case=True  # 中文分词关闭大小写转换
        )

        # 使用标准加载链路，避免 assign=True 导致参数回落到CPU
        self.base_model = BertModel.from_pretrained(
            self.model_path,
            local_files_only=True
        ).to(self.device)

        self.classifier = BertForSequenceClassification.from_pretrained(
            self.model_path,
            num_labels=self.num_classes,
            local_files_only=True
        ).to(self.device)

        # 与模型参数设备保持一致，避免输入/权重跨设备
        self.device = str(next(self.classifier.parameters()).device)

        # 默认设为评估模式，避免推理时触发训练层（Dropout/BatchNorm）
        self.base_model.eval()
        self.classifier.eval()
        print(f"BERT模型加载完成（{self.num_classes}类分类），运行设备：{self.device}")

    def load_logs_from_dir(self, log_root_dir: str = r"D:\bysj\data\logs") -> Tuple[List[str], List[int]]:
        r"""
        从指定目录自动加载日志数据，按文件夹名标注标签（适配6_normal命名规范）
        :param log_root_dir: 日志根目录，默认r"D:\bysj\data\logs"
        :return: 日志文本列表、对应标签索引列表
        """
        log_root = Path(log_root_dir)
        if not log_root.exists():
            raise FileNotFoundError(f"日志根目录不存在：{log_root.absolute()}")

        logs = []
        labels = []
        # 遍历根目录下所有子文件夹
        for fault_dir in log_root.iterdir():
            if not fault_dir.is_dir():
                continue
            # 从文件夹名提取标签（如6_normal → 6）
            try:
                label = int(fault_dir.name.split("_")[0])
                # 过滤无效标签（非0-6）
                if label not in self.fault_mapping:
                    print(f"无效标签文件夹，跳过：{fault_dir.name}")
                    continue
            except Exception as e:
                print(f"文件夹命名不规范，跳过：{fault_dir.name} | 错误：{str(e)}")
                continue

            # 遍历文件夹内所有txt日志文件
            for log_file in fault_dir.glob("*.txt"):
                try:
                    # 读取日志文件（utf-8编码，兼容中文）
                    with open(log_file, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                    # 处理每行日志，过滤空行和过短行（长度≤5）
                    for line in lines:
                        line = line.strip()
                        if line and len(line) > 5:
                            logs.append(line)
                            labels.append(label)
                except Exception as e:
                    print(f"读取日志失败，跳过：{log_file.name} | 错误：{str(e)}")

        # 校验数据集是否为空
        if len(logs) == 0:
            raise ValueError(f"日志根目录{log_root_dir}下未找到有效txt日志文件")
        # 统计各类别样本数
        label_count = Counter(labels)
        print(f"\n日志数据集加载完成，总样本数：{len(logs)}")
        for l in sorted(label_count):
            print(f"  {self.fault_mapping[l]['cn']}（标签{l}）：{label_count[l]}条")

        return logs, labels

    class FaultLogDataset(Dataset):
        """PyTorch自定义数据集类，适配变压器日志，生成BERT输入张量"""
        def __init__(self, logs: List[str], labels: List[int], tokenizer, max_length: int = 512):
            self.logs = logs
            self.labels = labels
            self.tokenizer = tokenizer
            self.max_length = max_length  # BERT最大输入长度

        def __len__(self) -> int:
            return len(self.logs)

        def __getitem__(self, idx: int) -> Dict:
            """生成单条样本的BERT输入：input_ids、attention_mask、token_type_ids、label"""
            log = str(self.logs[idx])
            label = self.labels[idx]
            # BERT分词编码，生成模型输入张量
            inputs = self.tokenizer(
                log,
                padding="max_length",  # 补零至max_length
                truncation=True,       # 超长截断
                max_length=self.max_length,
                return_tensors="pt"    # 返回PyTorch张量
            )
            # 去除批次维度（DataLoader会自动加批次）
            return {
                "input_ids": inputs["input_ids"].squeeze(0),
                "attention_mask": inputs["attention_mask"].squeeze(0),
                "token_type_ids": inputs.get("token_type_ids", torch.zeros_like(inputs["input_ids"])).squeeze(0),
                "label": torch.tensor(label, dtype=torch.long)
            }

    def fine_tune(self,
                  log_root_dir: str = r"D:\bysj\data\logs",
                  epochs: int = 15,
                  lr: float = 1e-5,
                  batch_size: int = 2,
                  val_split: float = 0.25,
                  save_path: str = r".\finetuned_bert",
                  warmup_ratio: float = 0.1,
                  weight_decay: float = 2e-4,
                  use_amp: bool = True):
        """
        BERT微调逻辑
        含：类别权重均衡、学习率预热+线性衰减、梯度裁剪、早停机制、最优模型保存
        :param log_root_dir: 日志根目录
        :param epochs: 训练轮数
        :param lr: 学习率（小学习率避免过拟合）
        :param batch_size: 批次大小（显存不足设为1/2）
        :param val_split: 验证集比例
        :param save_path: 最优模型保存路径
        :param warmup_ratio: 学习率预热比例（前10%轮数预热）
        :param weight_decay: 权重衰减（防过拟合）
        :return: 最优模型保存路径
        """
        # 1. 加载日志数据集并划分训练/验证集
        logs, labels = self.load_logs_from_dir(log_root_dir)
        dataset = self.FaultLogDataset(logs, labels, self.tokenizer)
        val_size = int(len(dataset) * val_split)
        train_size = len(dataset) - val_size
        # 固定随机种子，保证划分结果可复现
        train_dataset, val_dataset = random_split(
            dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(SEED)
        )
        # 创建DataLoader（训练集打乱，验证集不打乱）
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        print(f"\n数据集划分完成：训练集{train_size}条，验证集{val_size}条")

        # 2. 计算类别权重，解决样本不均衡（权重=总样本数/(类别数*该类样本数)）
        label_count = Counter(labels)
        class_weights = [len(labels) / (self.num_classes * label_count[i]) for i in range(self.num_classes)]
        class_weights = torch.tensor(class_weights, dtype=torch.float).to(self.device)
        print(f"\n类别权重计算完成（解决样本不均衡）：")
        for i, w in enumerate(class_weights):
            print(f"  {self.fault_mapping[i]['cn']}：{w.item():.2f}")

        # 3. 配置优化器和学习率调度器（AdamW+权重衰减+预热+线性衰减）
        optimizer = optim.AdamW(
            self.classifier.parameters(),
            lr=lr,
            weight_decay=weight_decay  # 权重衰减，防过拟合
        )
        total_steps = len(train_dataloader) * epochs
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,  # 预热步数
            num_training_steps=total_steps  # 总步数
        )

        # 4. 早停机制配置（验证损失连续不下降则停止，避免过拟合）
        early_stop_patience = 4  # 耐心值，给模型足够学习时间
        early_stop_count = 0
        best_val_loss = float('inf')  # 最优验证损失
        best_val_acc = 0.0           # 最优验证准确率

        # 5. 开始模型微调
        amp_enabled = bool(use_amp and str(self.device).startswith("cuda"))
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        self.classifier.train()  # 切换为训练模式
        print(f"\n===== 开始BERT模型微调（共{epochs}轮，含早停机制） =====")
        for epoch in range(epochs):
            train_loss = 0.0
            # 训练进度条
            train_bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{epochs} [Train]")
            for batch in train_bar:
                # 批次数据移至指定设备
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                token_type_ids = batch["token_type_ids"].to(self.device)
                labels = batch["label"].to(self.device)

                # 梯度清零
                optimizer.zero_grad()
                # 前向传播
                with torch.autocast(device_type="cuda", enabled=amp_enabled):
                    outputs = self.classifier(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids
                    )
                    # 计算带类别权重的交叉熵损失（核心：解决样本不均衡）
                    logits = outputs.logits
                    loss = F.cross_entropy(logits, labels, weight=class_weights)
                train_loss += loss.item()

                # 反向传播+梯度裁剪（防止梯度爆炸）
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.classifier.parameters(), 1.0)
                # 更新参数
                scaler.step(optimizer)
                scaler.update()
                # 更新学习率
                scheduler.step()

                # 更新进度条
                train_bar.set_postfix({"train_loss": f"{loss.item():.4f}"})

            # 计算训练集平均损失
            avg_train_loss = train_loss / len(train_dataloader)

            # 6. 验证集评估（关闭梯度计算，节省显存）
            self.classifier.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            val_bar = tqdm(val_dataloader, desc=f"Epoch {epoch + 1}/{epochs} [Val]")
            with torch.no_grad():
                for batch in val_bar:
                    input_ids = batch["input_ids"].to(self.device)
                    attention_mask = batch["attention_mask"].to(self.device)
                    token_type_ids = batch["token_type_ids"].to(self.device)
                    labels = batch["label"].to(self.device)

                    # 前向传播
                    outputs = self.classifier(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids
                    )
                    # 计算验证集损失（带类别权重）
                    logits = outputs.logits
                    loss = F.cross_entropy(logits, labels, weight=class_weights)
                    val_loss += loss.item()

                    # 计算预测准确率
                    preds = torch.argmax(logits, dim=1)
                    val_total += labels.size(0)
                    val_correct += (preds == labels).sum().item()
                    val_acc = val_correct / val_total

                    # 更新验证进度条
                    val_bar.set_postfix({"val_loss": f"{loss.item():.4f}", "val_acc": f"{val_acc:.4f}"})

            # 计算验证集平均损失和准确率
            avg_val_loss = val_loss / len(val_dataloader)
            avg_val_acc = val_correct / val_total

            # 打印本轮训练/验证结果
            print(f"\nEpoch [{epoch + 1}/{epochs}] Summary:")
            print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {avg_val_acc:.4f}")

            # 7. 早停判断+保存最优模型（仅保存验证损失最低的模型）
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_val_acc = avg_val_acc
                early_stop_count = 0
                # 删除原有模型，保存新最优模型
                if os.path.exists(save_path):
                    shutil.rmtree(save_path)
                os.makedirs(save_path, exist_ok=True)
                self.classifier.save_pretrained(save_path)
                self.tokenizer.save_pretrained(save_path)
                print(f"保存最优模型至：{save_path}（当前最佳验证准确率：{best_val_acc:.4f}）")
            else:
                early_stop_count += 1
                print(f"验证损失未下降，早停计数：{early_stop_count}/{early_stop_patience}")
                # 早停触发，停止训练
                if early_stop_count >= early_stop_patience:
                    print(f"\n===== 早停机制触发，训练提前结束 =====")
                    break

            # 切回训练模式
            self.classifier.train()

        # 8. 微调完成，加载最优模型并切换为评估模式
        self._load_finetuned_model(save_path)
        self.classifier.eval()
        print(f"\n===== BERT模型微调完成 ======")
        print(f"最佳验证准确率：{best_val_acc:.4f} | 最优模型保存路径：{save_path}")
        return save_path

    def preprocess_logs(self, logs: Union[str, List[str]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        日志预处理，生成BERT模型标准输入张量
        支持单条日志字符串、多条日志列表、日志文件路径
        :param logs: 输入日志
        :return: input_ids, attention_mask, token_type_ids
        """
        # 处理文件路径
        if isinstance(logs, str):
            log_path = Path(logs)
            if log_path.exists() and log_path.suffix == ".txt":
                with open(log_path, "r", encoding="utf-8") as f:
                    logs = f.read().strip()
        # 处理列表为字符串
        if isinstance(logs, list):
            logs = " ".join([str(l).strip() for l in logs if l and len(str(l).strip()) > 0])

        # BERT分词编码
        inputs = self.tokenizer(
            logs,
            padding="max_length",
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        runtime_device = next(self.classifier.parameters()).device
        # 移至指定设备并返回
        input_ids = inputs["input_ids"].to(runtime_device)
        attention_mask = inputs["attention_mask"].to(runtime_device)
        token_type_ids = inputs.get("token_type_ids", torch.zeros_like(inputs["input_ids"])).to(runtime_device)

        return input_ids, attention_mask, token_type_ids

    def extract_features(self, logs: Union[str, List[str]]) -> Dict[str, np.ndarray]:
        """
        提取BERT多维度语义特征
        :param logs: 输入日志
        :return: 特征字典（cls_feature/avg_pool_feature/max_pool_feature）
        """
        input_ids, attention_mask, token_type_ids = self.preprocess_logs(logs)

        with torch.no_grad():
            # BERT前向传播提取特征
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            last_hidden_state = outputs.last_hidden_state  # [1, 512, 768]
            pooler_output = outputs.pooler_output          # [1, 768]（CLS特征）

        # 1. CLS核心特征（整段日志的语义浓缩）
        cls_feature = pooler_output.cpu().numpy()
        # 2. 平均池化特征（全局语义，弱化噪声）
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        avg_pool_feature = (sum_embeddings / sum_mask).cpu().numpy()
        # 3. 最大池化特征（突出关键信息/关键词）
        max_pool_feature = torch.max(last_hidden_state * mask_expanded, dim=1)[0].cpu().numpy()

        return {
            "cls_feature": cls_feature,          # [1, 768]
            "avg_pool_feature": avg_pool_feature,  # [1, 768]
            "max_pool_feature": max_pool_feature,  # [1, 768]
            "feature_dimension": 768             # BERT-base特征维度
        }

    def predict_fault(self, logs: Union[str, List[str]], normal_thresh: float = 0.7, fault_thresh: float = 0.6) -> Dict:
        """
        变压器缺陷高精度预测（7类分类+双重阈值模糊判定）
        :param logs: 输入日志（字符串/列表/文件路径）
        :param normal_thresh: 设备正常置信度阈值（≥0.7为明确正常）
        :param fault_thresh: 缺陷置信度阈值（≥0.6为明确缺陷）
        :return: 结构化预测结果（含中文/英文、置信度、模糊判定）
        """
        # 预处理日志，生成模型输入
        input_ids, attention_mask, token_type_ids = self.preprocess_logs(logs)

        with torch.no_grad():
            # 模型前向传播获取预测值
            outputs = self.classifier(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            logits = outputs.logits
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]  # 7类概率分布（和为1）
            pred_idx = np.argmax(probs)  # 最大概率标签索引
            pred_conf = float(probs[pred_idx])  # 最大概率值

        # 初始预测结果
        pred_en = self.fault_mapping[pred_idx]["en"]
        pred_cn = self.fault_mapping[pred_idx]["cn"]
        is_normal = (pred_en == "normal")
        is_fault = not is_normal
        is_fuzzy = False  # 是否为模糊日志（特征不明显）
        fuzzy_note = "无，判定结果明确"

        # 计算所有类别概率（中文+英文，保留4位小数）
        all_probs_cn = {self.fault_mapping[i]["cn"]: round(float(probs[i]), 4) for i in range(self.num_classes)}
        all_probs_en = {self.fault_mapping[i]["en"]: round(float(probs[i]), 4) for i in range(self.num_classes)}
        # 概率从高到低排序
        sorted_probs_cn = dict(sorted(all_probs_cn.items(), key=lambda x: x[1], reverse=True))
        sorted_probs_en = dict(sorted(all_probs_en.items(), key=lambda x: x[1], reverse=True))

        # 双重阈值判断，区分模糊日志
        if is_normal:
            # 情况1：预测为正常，但置信度低于正常阈值 → 模糊日志
            if pred_conf < normal_thresh:
                is_normal = False
                is_fault = False
                is_fuzzy = True
                pred_en = "fuzzy"
                pred_cn = "日志特征模糊，无法明确判定"
                pred_conf = 0.0
                fuzzy_note = "正常特征不明显，建议人工复核日志/设备"
        else:
            # 情况2：预测为缺陷，但置信度低于缺陷阈值 → 模糊日志
            if pred_conf < fault_thresh:
                is_normal = False
                is_fault = False
                is_fuzzy = True
                pred_en = "fuzzy"
                pred_cn = "日志特征模糊，无法明确判定"
                pred_conf = 0.0
                fuzzy_note = "缺陷特征不明显，建议人工检查设备运行状态"

        # 结构化返回结果
        return {
            "predicted_cn": pred_cn,          # 中文预测结果
            "predicted_en": pred_en,          # 英文预测结果
            "confidence": round(pred_conf, 4),# 预测置信度
            "is_normal": is_normal,           # 是否明确正常
            "is_fault": is_fault,             # 是否明确缺陷
            "is_fuzzy": is_fuzzy,             # 是否模糊日志
            "fuzzy_note": fuzzy_note,         # 模糊日志说明
            "threshold_config": {             # 阈值配置
                "normal_threshold": normal_thresh,
                "fault_threshold": fault_thresh
            },
            "all_probs_cn": all_probs_cn,     # 所有类别概率（中文键）
            "all_probs_en": all_probs_en,     # 所有类别概率（英文键）
            "sorted_probs_cn": sorted_probs_cn,  # 概率排序（中文）
            "sorted_probs_en": sorted_probs_en   # 概率排序（英文）
        }

    def extract_structured_features(
            self,
            logs: Union[str, List[str]],
            normal_thresh: float = 0.7,
            fault_thresh: float = 0.6
    ) -> str:
        """
        提取日志的结构化特征+预测结果，返回格式化JSON字符串（中文正常显示）
        :param logs: 输入日志
        :return: 结构化JSON字符串
        """
        # 判断日志源类型
        if isinstance(logs, str):
            log_path = Path(logs)
            log_source = "file" if log_path.exists() else "raw_text"
        elif isinstance(logs, list):
            log_source = "list"
        else:
            log_source = "unknown"

        # 提取BERT特征和缺陷预测结果
        bert_feats = self.extract_features(logs)
        fault_pred = self.predict_fault(logs, normal_thresh=normal_thresh, fault_thresh=fault_thresh)

        # 构造结构化特征
        structured_feats = {
            "log_info": {
                "source_type": log_source,
                "raw_log": str(logs)[:500] + "..." if len(str(logs)) > 500 else str(logs),
                "processing_device": self.device
            },
            "bert_semantic_features": {
                "cls_feature": bert_feats["cls_feature"].tolist(),
                "avg_pool_feature": bert_feats["avg_pool_feature"].tolist(),
                "max_pool_feature": bert_feats["max_pool_feature"].tolist(),
                "feature_dimension": bert_feats["feature_dimension"],
                "feature_explanation": {
                    "cls_feature": "BERT的[CLS] token特征，浓缩整段日志的核心语义",
                    "avg_pool_feature": "所有有效Token特征平均池化，反映日志全局语义",
                    "max_pool_feature": "所有有效Token特征最大池化，突出日志关键信息/关键词"
                }
            },
            "fault_prediction_result": fault_pred,
            "model_info": {
                "model_type": "BERT-base-chinese",
                "num_classes": self.num_classes,
                "class_list_cn": [self.fault_mapping[i]["cn"] for i in range(self.num_classes)],
                "is_finetuned": (self.finetuned_model_path is not None),
                "finetuned_model_path": str(self.finetuned_model_path) if self.finetuned_model_path else "None",
                "version": "v4.0_industrial_7class",
                "process_time": str(np.datetime64('now'))
            }
        }

        # 返回格式化JSON（中文正常显示，缩进2）
        return json.dumps(structured_feats, ensure_ascii=False, indent=2)

    def save_structured_features(self, logs: Union[str, List[str]], save_path: str) -> str:
        """
        保存结构化特征+预测结果到JSON文件
        :param logs: 输入日志
        :param save_path: 保存路径
        :return: 实际保存路径
        """
        # 创建保存目录
        save_dir = Path(os.path.dirname(save_path))
        if save_dir and not save_dir.exists():
            os.makedirs(save_dir, exist_ok=True)
        # 提取结构化特征
        structured_feats = self.extract_structured_features(logs)
        # 保存到文件
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(structured_feats)
        print(f"✅ 结构化特征+预测结果已保存至：{save_path}")
        return save_path


# ===================== 主函数 =====================
if __name__ == "__main__":
    # ************************ 核心配置（根据你的实际路径修改） ************************
    LOCAL_BERT_PATH = r"D:\bert"               # 本地原生BERT模型路径
    LOG_ROOT_DIR = r"D:\bysj\data\logs"        # 日志根目录（含6_normal文件夹）
    FINETUNED_MODEL_PATH = r".\finetuned_bert_transformer" # 微调模型保存/加载路径
    PREDICT_SAVE_PATH = r"D:\bysj\data\features\transformer_log_features.json"# 预测结果保存路径
    # 测试日志（可切换正常/缺陷/模糊日志测试）
    TEST_LOG = "今天工作正常完成巡检任务，发现油位明显下降"  # 正常日志
    # TEST_LOG = "变压器底部法兰处发现明显油迹，地面有大量油渍，油位计显示快速下降"  # 缺陷日志
    # TEST_LOG = "变压器绕组温度略有上升，未超过额定阈值，暂无明显故障报警"  # 模糊日志
    # ************************************************************************************

    # 1. 初始化BERT模型（7类分类）
    print("===== 初始化变压器缺陷检测BERT模型（7类：6缺陷+1正常） =====")
    model = TransformerLogBERT(model_path=LOCAL_BERT_PATH)

    # -------------------------- 训练代码：仅首次运行取消注释，后续保持注释 --------------------------
    #print("\n===== 开始模型微调（仅首次运行，训练完成后重新注释） =====")
    #model.fine_tune(
    #    log_root_dir=LOG_ROOT_DIR,
    #    epochs=15,
    #    lr=1e-5,
    #    batch_size=2,
    #    val_split=0.25,
    #    save_path=FINETUNED_MODEL_PATH
    #    )
    # ----------------------------------------------------------------------------------------------

    # 2. 加载微调后的最优模型
    print("\n===== 加载微调后BERT模型，准备缺陷预测 =====")
    model._load_finetuned_model(finetuned_path=FINETUNED_MODEL_PATH)
    # 强制设为评估模式（关键，避免推理时触发训练层）
    model.classifier.eval()
    model.base_model.eval()

    # 3. 执行缺陷预测并提取结构化特征
    print("\n===== 执行变压器缺陷智能预测 =====")
    result_json = model.extract_structured_features(TEST_LOG)
    result_dict = json.loads(result_json)

    # 4. 打印核心预测结果
    print("\n" + "="*50)
    print("===== 核心预测结果 =====")
    print("="*50)
    print(f"原始日志：{TEST_LOG}")
    print(f"预测结果：{result_dict['fault_prediction_result']['predicted_cn']}")
    print(f"预测置信度：{result_dict['fault_prediction_result']['confidence']:.4f}（{result_dict['fault_prediction_result']['confidence']*100:.2f}%）")
    print(f"是否设备正常：{result_dict['fault_prediction_result']['is_normal']}")
    print(f"是否存在缺陷：{result_dict['fault_prediction_result']['is_fault']}")
    print(f"是否模糊日志：{result_dict['fault_prediction_result']['is_fuzzy']}")
    if result_dict['fault_prediction_result']['is_fuzzy']:
        print(f"模糊说明：{result_dict['fault_prediction_result']['fuzzy_note']}")
    print(f"中文概率排序：{[(k, v) for k, v in result_dict['fault_prediction_result']['sorted_probs_cn'].items()]}")
    print("="*50)

    # 5. 保存预测结果到JSON文件
    model.save_structured_features(TEST_LOG, PREDICT_SAVE_PATH)

    print("\n===== 推理流程全部完成 =====")
