import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import os
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Union, Optional
from torch.serialization import add_safe_globals
add_safe_globals([StandardScaler])  # 将StandardScaler加入安全白名单，全局生效


# ===================== 数据预处理模块（兼容7维特征，适配5类分类） =====================
def preprocess_oil_chromatogram(raw_data: Union[List[float], np.ndarray, str],
                                feature_cols: List[str] = None,
                                scaler: StandardScaler = None,
                                is_train: bool = False) -> np.ndarray:
    """
    变压器油色谱数据预处理（7维特征：H2、CH4、C2H6、C2H4、C2H2、CO、CO2）
    param raw_data: 原始数据（列表/数组/CSV文件路径）
    param feature_cols: 特征列名（默认7维）
    param scaler: 标准化器（训练拟合，测试复用）
    param is_train: 是否为训练模式
    return: 预处理后的标准化特征数组 + scaler
    """
    # 1. 加载数据（支持文件/列表/数组）
    if isinstance(raw_data, str):
        data_path = Path(raw_data)
        if not data_path.exists():
            raise FileNotFoundError(f"油色谱数据文件不存在: {raw_data}")
        data = np.loadtxt(raw_data, delimiter=",", skiprows=1)  # 跳过表头
    elif isinstance(raw_data, list):
        data = np.array(raw_data).reshape(1, -1)  # 单样本reshape为(1,7)
    else:
        data = np.array(raw_data)

    # 校验7维特征（H2、CH4、C2H6、C2H4、C2H2、CO、CO2）
    if data.shape[-1] != 7:
        raise ValueError(f"油色谱数据维度错误！需7维特征，当前维度：{data.shape[-1]}")

    # 2. 缺失值/异常值处理（限制最大值为行业常见阈值）
    data = np.nan_to_num(data, nan=0.0, posinf=10000.0, neginf=0.0)
    data = np.clip(data, 0.0, 10000.0)  # 油色谱浓度一般不超过10000μL/L，裁剪异常值

    # 3. 标准化（消除量纲，训练拟合/测试复用）
    if scaler is None:
        scaler = StandardScaler()
    processed_data = scaler.fit_transform(data) if is_train else scaler.transform(data)

    return processed_data, scaler


# ===================== 多尺度CNN模型（适配5类分类，7维特征） =====================
class MultiScaleOilChromatogramCNN(nn.Module):
    def __init__(self, input_dim: int = 7, num_classes: int = 5):
        """
        多尺度卷积神经网络（5类分类=4故障+1正常，7维特征）
        param input_dim: 输入特征维度（固定7：H2、CH4、C2H6、C2H4、C2H2、CO、CO2）
        param num_classes: 分类数（5，0-3=故障，4=正常）
        """
        super(MultiScaleOilChromatogramCNN, self).__init__()

        # 多尺度卷积层（捕捉不同尺度气体特征关联）
        self.conv1_3 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.conv1_5 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5, stride=1, padding=2)
        self.conv1_7 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=7, stride=1, padding=3)

        # 融合后卷积层
        self.conv2 = nn.Conv1d(in_channels=96, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)

        # 池化层
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

        # 全连接层（适配7维输入，5类输出，核心修改：fc3输出5维）
        self.fc1 = nn.Linear(128 * (input_dim // 4), 256)  # 7//4=1 → 128*1=128
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)  # 输出5类概率

        # 激活函数与正则化（防过拟合）
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向传播（返回中间特征+5类概率）"""
        # 多尺度特征提取
        x3 = self.relu(self.conv1_3(x))
        x5 = self.relu(self.conv1_5(x))
        x7 = self.relu(self.conv1_7(x))

        # 融合多尺度特征
        x_fused = torch.cat([x3, x5, x7], dim=1)  # (batch, 96, 7)

        # 进一步特征提取
        x = self.pool(self.relu(self.conv2(x_fused)))  # (batch, 64, 3)
        x = self.pool(self.relu(self.conv3(x)))        # (batch, 128, 1)

        # 扁平化特征
        features = x.view(x.size(0), -1)  # (batch, 128)

        # 分类头（5类输出）
        x = self.dropout(self.relu(self.fc1(features)))
        x = self.dropout(self.relu(self.fc2(x)))
        logits = self.fc3(x)
        probs = self.softmax(logits)  # 5类概率分布（和为1）

        return {
            "middle_features": features,
            "logits": logits,
            "probabilities": probs  # 核心变化：概率维度从4→5
        }


# ===================== 模型训练函数（适配5类分类） =====================
def train_oil_cnn_model(train_data_path: str,
                        train_labels_path: str,
                        val_data_path: str = None,
                        val_labels_path: str = None,
                        input_dim: int = 7,
                        num_classes: int = 5,  # 核心修改：4→5
                        num_epochs: int = 100,
                        batch_size: int = 32,
                        lr: float = 0.001,
                        model_save_path: str = "oil_chromatogram_cnn.pth",
                        use_amp: bool = True,
                        early_stop_patience: int = 20) -> str:
    """
    训练油色谱CNN模型（最优版：5类分类，4故障+1正常）
    标签说明：0=过热,1=放电,2=受潮,3=固体绝缘老化,4=正常
    """
    # 1. 加载并预处理训练数据（标准化，训练模式）
    train_data, scaler = preprocess_oil_chromatogram(train_data_path, is_train=True)
    train_labels = np.loadtxt(train_labels_path, dtype=int)

    # 核心：校验标签范围（0-4，包含正常标签4）
    if not np.all((train_labels >= 0) & (train_labels < num_classes)):
        raise ValueError(f"训练标签必须是0-{num_classes-1}（0-3=故障，4=正常）")

    # 转换为Tensor数据集（适配CNN输入格式：(n,1,7)）
    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(train_data).unsqueeze(1).float(),
        torch.tensor(train_labels).long()
    )
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 2. 加载验证集（可选，标签校验0-4）
    val_loader = None
    if val_data_path and val_labels_path:
        val_data, _ = preprocess_oil_chromatogram(val_data_path, scaler=scaler, is_train=False)
        val_labels = np.loadtxt(val_labels_path, dtype=int)
        if not np.all((val_labels >= 0) & (val_labels < num_classes)):
            raise ValueError(f"验证标签必须是0-{num_classes-1}（0-3=故障，4=正常）")
        val_dataset = torch.utils.data.TensorDataset(
            torch.tensor(val_data).unsqueeze(1).float(),
            torch.tensor(val_labels).long()
        )
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 3. 初始化模型/损失/优化器（适配5类，学习率调度）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiScaleOilChromatogramCNN(input_dim=input_dim, num_classes=num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)  # 学习率衰减
    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    class_counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    class_weights = class_counts.sum() / (np.maximum(class_counts, 1.0) * num_classes)
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # 4. 训练循环（保留早停，保存最佳模型）
    best_val_acc = 0.0
    no_improve_epochs = 0
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_data, batch_labels in train_loader:
            batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", enabled=amp_enabled):
                outputs = model(batch_data)
                loss = criterion(outputs["logits"], batch_labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * batch_data.size(0)
            _, predicted = torch.max(outputs["logits"], 1)
            train_total += batch_labels.size(0)
            train_correct += (predicted == batch_labels).sum().item()

        train_loss /= len(train_loader.dataset)
        train_acc = train_correct / train_total

        # 验证阶段
        val_loss, val_acc = 0.0, 0.0
        if val_loader:
            model.eval()
            val_correct, val_total = 0, 0
            with torch.no_grad():
                for batch_data, batch_labels in val_loader:
                    batch_data, batch_labels = batch_data.to(device), batch_labels.to(device)
                    outputs = model(batch_data)
                    loss = criterion(outputs["logits"], batch_labels)
                    val_loss += loss.item() * batch_data.size(0)
                    _, predicted = torch.max(outputs["logits"], 1)
                    val_total += batch_labels.size(0)
                    val_correct += (predicted == batch_labels).sum().item()
            val_loss /= len(val_loader.dataset)
            val_acc = val_correct / val_total
            scheduler.step(val_loss)

            # 保存最佳模型（验证集准确率最高，.cpu()实现设备无关）
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                no_improve_epochs = 0
                torch.save({
                    "model_state_dict": model.cpu().state_dict(),  # 转到CPU，避免GPU模型CPU加载报错
                    "scaler": scaler,
                    "input_dim": input_dim,
                    "num_classes": num_classes,  # 保存分类数，便于推理加载
                    "epoch": epoch,
                    "best_val_acc": best_val_acc
                }, model_save_path)
                model = model.to(device)  # 转回训练设备
            else:
                no_improve_epochs += 1
                if no_improve_epochs >= early_stop_patience:
                    print(f"Early stopping triggered at epoch {epoch + 1}")
                    break
        else:
            # 无验证集时每轮保存（.cpu()实现设备无关）
            torch.save({
                "model_state_dict": model.cpu().state_dict(),  # 转到CPU，避免GPU模型CPU加载报错
                "scaler": scaler,
                "input_dim": input_dim,
                "num_classes": num_classes,
                "epoch": epoch
            }, model_save_path)
            model = model.to(device)  # 转回训练设备

        # 打印训练日志（区分有无验证集）
        log_str = f"Epoch [{epoch + 1}/{num_epochs}] | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}"
        if val_loader:
            log_str += f" | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        print(log_str)

    # 保存标准化器（含均值/方差，测试复用）
    np.save(".//cnn//oil_chromatogram_scaler_7d_5cls.npy", {"mean": scaler.mean_, "scale": scaler.scale_})
    print(f"训练完成！最佳验证准确率: {best_val_acc:.4f}，模型保存至：{model_save_path}")
    return model_save_path


# ===================== 特征提取与故障预测（GPU兼容版 + 缓存兼容，原生功能100%保留） =====================
#  核心修改：新增可选参数 cached_model=None，双兼容模式
def extract_oil_chromatogram_features(raw_data: Union[List[float], np.ndarray, str],
                                      model_path: str = "oil_chromatogram_cnn.pth",
                                      defect_mapping: Dict[int, str] = None,
                                      conf_thresh: float = 0.6,
                                      cached_model: Optional[Dict] = None) -> str:  # 新增缓存参数
    """
    提取油色谱特征+高精度故障预测（支持GPU加速，双兼容：原生加载/缓存复用）
    双模式：
    1. 单独运行：cached_model=None → 原生加载模型（完全不变）
    2. Agent调用：传入cached_model → 复用缓存，不重复加载
    """
    # 5类分类映射（0-3=故障，4=正常，中英文适配）
    if defect_mapping is None:
        defect_mapping = {
            0: "overheating",        # 过热
            1: "discharge",          # 放电
            2: "moisture",           # 受潮
            3: "solid_insulation_aging",  # 固体绝缘老化
            4: "normal"              # 正常
        }
    # 中文映射
    cn_mapping = {
        0: "过热", 1: "放电", 2: "受潮", 3: "固体绝缘老化", 4: "设备正常"
    }

    # 自动检测设备（GPU优先）
    runtime_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 有缓存模型→直接用，无缓存→原生加载
    try:
        if cached_model is not None:
            # Agent调用：复用缓存模型，跳过加载
            model = cached_model["model"]
            scaler = cached_model["scaler"]
            num_classes = cached_model["num_classes"]
            input_dim = cached_model["input_dim"]
            runtime_device = cached_model.get("device", next(model.parameters()).device)
            print("[CNN] 复用缓存模型，无重复加载")
        else:
            # 原生模式：单独运行文件，正常加载
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
            scaler = checkpoint["scaler"]
            num_classes = checkpoint["num_classes"]
            input_dim = checkpoint["input_dim"]

            model = MultiScaleOilChromatogramCNN(input_dim=input_dim, num_classes=num_classes)
            model.load_state_dict(checkpoint["model_state_dict"])
            model = model.to(runtime_device)
            model.eval()

    except Exception as e:
        error_result = {"error": f"模型加载失败: {str(e)}", "code": 500}
        return json.dumps(error_result, ensure_ascii=False, indent=2)

    # 2. 数据预处理
    try:
        processed_data, _ = preprocess_oil_chromatogram(raw_data, scaler=scaler, is_train=False)
    except Exception as e:
        error_result = {"error": f"数据预处理失败: {str(e)}", "code": 400}
        return json.dumps(error_result, ensure_ascii=False, indent=2)

    # 3. GPU推理
    try:
        with torch.no_grad():
            data_tensor = torch.tensor(processed_data).unsqueeze(1).float().to(runtime_device)
            outputs = model(data_tensor)
            probs = outputs["probabilities"].cpu().numpy()[0]
            max_prob_idx = np.argmax(probs)
            max_prob = probs[max_prob_idx]
    except Exception as e:
        error_result = {"error": f"模型推理失败: {str(e)}", "code": 500}
        return json.dumps(error_result, ensure_ascii=False, indent=2)

    # 4. 故障判定逻辑
    is_normal = False
    is_fault = False
    is_suspected = False
    fault_name = defect_mapping.get(max_prob_idx, "unknown")
    fault_cn = cn_mapping.get(max_prob_idx, "未知")

    if max_prob >= conf_thresh:
        if max_prob_idx == 4:
            is_normal = True
        else:
            is_fault = True
    else:
        is_suspected = True
        fault_name = "suspected_normal"
        fault_cn = "疑似正常（特征不明确）"
        max_prob = 0.0

    # 5. 构造结果
    features_dict = {
        "data_info": {
            "source": "file" if isinstance(raw_data, str) else "raw_array",
            "raw_data": raw_data if isinstance(raw_data, list) else processed_data.tolist(),
            "feature_names": ["H2", "CH4", "C2H6", "C2H4", "C2H2", "CO", "CO2"],
            "feature_dim": 7,
            "confidence_threshold": conf_thresh
        },
        "model_features": {
            "middle_features": outputs["middle_features"].cpu().numpy().tolist(),
            "feature_dim": outputs["middle_features"].shape[1]
        },
        "fault_prediction": {
            "is_normal": is_normal,
            "is_fault": is_fault,
            "is_suspected": is_suspected,
            "predicted_fault": fault_name,
            "predicted_fault_cn": fault_cn,
            "confidence": round(float(max_prob), 4),
            "all_class_probabilities": {defect_mapping[i]: round(float(probs[i]), 4) for i in range(num_classes)},
            "all_class_probabilities_cn": {cn_mapping[i]: round(float(probs[i]), 4) for i in range(num_classes)},
            "gas_correlation": {
                "overheating": "CH4、C2H4（高温）/H2、CH4（低温）",
                "discharge": "H2、C2H2（特征气体）",
                "moisture": "H2浓度异常升高",
                "solid_insulation_aging": "CO、CO2显著升高（核心指标）",
                "normal": "所有气体浓度均在行业正常阈值范围内，无异常"
            }
        },
        "model_info": {
            "model_type": "MultiScale CNN",
            "num_classes": 5,
            "model_path": model_path,
            "version": "v3_gpu_fixed",
            "device": str(runtime_device)
        },
        "timestamp": str(np.datetime64('now'))
    }

    # 6. 返回JSON字符串
    return json.dumps(features_dict, ensure_ascii=False, indent=2)


def save_oil_features(features_json: str, save_path: str) -> bool:
    """保存油色谱特征JSON到文件"""
    if not features_json:
        print("特征数据为空，保存失败")
        return False
    # 自动创建保存目录
    save_dir = Path(os.path.dirname(save_path))
    if save_dir and not save_dir.exists():
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"已创建目录：{save_dir}")
    # 保存文件
    try:
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(features_json)
        print(f"特征已保存至：{save_path}")
        return True
    except Exception as e:
        print(f"保存失败：{str(e)}")
        return False


# ===================== 批量提取测试集特征（适配5类分类） =====================
def batch_extract_test_features(test_data_path: str,
                                model_path: str,
                                conf_thresh: float = 0.6,
                                output_json_path: str = "oil_test_set_features_7d_5cls.json") -> Optional[str]:
    """批量提取测试集油色谱特征（5类分类，含正常/故障/疑似判定，scaler容错加载）"""
    # 加载标准化器（5类版，容错：从模型checkpoint加载，避免文件丢失）
    try:
        scaler_data = np.load(".//cnn//oil_chromatogram_scaler_7d_5cls.npy", allow_pickle=True).item()
        scaler = StandardScaler()
        scaler.mean_ = scaler_data["mean"]
        scaler.scale_ = scaler_data["scale"]
    except FileNotFoundError:
        print(f"标准化器文件不存在，从模型checkpoint加载scaler")
        # 从模型checkpoint加载scaler，兼容PyTorch2.6+
        try:
            checkpoint = torch.load(model_path, map_location=torch.device("cpu"), weights_only=False)
            scaler = checkpoint["scaler"]
        except Exception as e:
            print(f"从checkpoint加载scaler失败：{str(e)}")
            return None
    except Exception as e:
        print(f"加载标准化器失败：{str(e)}")
        return None

    # 加载并预处理测试数据
    try:
        test_data, _ = preprocess_oil_chromatogram(test_data_path, scaler=scaler, is_train=False)
    except Exception as e:
        print(f"加载测试数据失败：{str(e)}")
        return None

    # 批量提取特征
    all_features = []
    total_samples = test_data.shape[0]
    for i in range(total_samples):
        single_data = test_data[i].tolist()
        feat_json = extract_oil_chromatogram_features(single_data, model_path, conf_thresh=conf_thresh)
        if feat_json:
            all_features.append(json.loads(feat_json))
            print(f"处理完成：{i+1}/{total_samples}")
        else:
            print(f"处理失败，跳过：{i+1}/{total_samples}")

    if not all_features:
        print("无有效特征，保存失败")
        return None

    # 保存批量结果
    try:
        save_dir = Path(os.path.dirname(output_json_path))
        if save_dir:
            save_dir.mkdir(parents=True, exist_ok=True)
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(all_features, f, ensure_ascii=False, indent=2)
        print(f"\n批量特征保存完成：{output_json_path}，共{len(all_features)}个有效样本")
        return output_json_path
    except Exception as e:
        print(f"批量保存失败：{str(e)}")
        return None


# ===================== 主执行流程 =====================
if __name__ == "__main__":
    # -------------------------- 核心配置（根据实际路径修改） --------------------------
    TRAIN_DATA_PATH = "D:/bysj/data/oil_chromatogram/train_data_7d.csv"  # 7维训练数据（含正常样本）
    TRAIN_LABELS_PATH = "D:/bysj/data/oil_chromatogram/train_labels_5cls.txt"  # 标签0-4（4=正常）
    TEST_DATA_PATH = "D:/bysj/data/oil_chromatogram/test_data_7d.csv"    # 7维测试数据
    MODEL_SAVE_PATH = "D:\\bysj\\models\\cnn\\oil_chromatogram_cnn.pth"                 # 5类模型保存路径
    INPUT_DIM = 7                                                        # 固定7维特征
    NUM_EPOCHS = 200                                                     # 训练轮数
    BATCH_SIZE = 32                                                      # 批次大小（显存不足改8/16）
    LR = 0.001                                                           # 学习率
    CONF_THRESH = 0.6                                                    # 置信度阈值

    # -------------------------- 第一步：训练模型 --------------------------
    #print("===== 开始训练油色谱5类分类CNN模型（4故障+1正常） =====")
    #trained_model = train_oil_cnn_model(
    #    train_data_path=TRAIN_DATA_PATH,
    #    train_labels_path=TRAIN_LABELS_PATH,
    #    val_data_path=TEST_DATA_PATH.replace("test", "val"),  # 验证集路径
    #    val_labels_path=TRAIN_LABELS_PATH.replace("train", "val"),
    #    input_dim=INPUT_DIM,
    #    num_epochs=NUM_EPOCHS,
    #    batch_size=BATCH_SIZE,
    #    lr=LR,
    #    model_save_path=MODEL_SAVE_PATH
    #    )

    # -------------------------- 第二步：单样本推理（正常/故障/疑似，直接运行） --------------------------
    print("\n===== 单样本油色谱特征提取与故障预测 =====")
    NORMAL_DATA = [356.8,45.2,18.6,32.7,89.5,251.3,756.9]
    # 测试2：固体绝缘老化（CO、CO2显著升高）
    # FAULT_DATA = [45.8, 29.6, 18.3, 9.7, 4.2, 489.5, 1980.3]
    # 测试3：疑似正常（特征不明确，置信度不足）
    # SUSPECT_DATA = [25.3, 15.2, 5.8, 4.5, 1.2, 150.7, 600.2]

    # 提取特征
    feat_json = extract_oil_chromatogram_features(NORMAL_DATA, MODEL_SAVE_PATH, conf_thresh=CONF_THRESH)
    if feat_json:
        print("📄 结构化特征结果：")
        print(feat_json)
        # 保存单样本特征
        save_oil_features(feat_json, "D:/bysj/data/features/transformer_oil_features.json")
        # 解析核心结果
        feat_dict = json.loads(feat_json)
        print(f"\n核心判定结果：")
        print(f"  是否正常：{feat_dict['fault_prediction']['is_normal']}")
        print(f"  是否故障：{feat_dict['fault_prediction']['is_fault']}")
        print(f"  是否疑似：{feat_dict['fault_prediction']['is_suspected']}")
        print(f"  预测结果：{feat_dict['fault_prediction']['predicted_fault_cn']}")
        print(f"  置信度：{feat_dict['fault_prediction']['confidence']:.4f}")

    # -------------------------- 第三步：批量提取测试集特征（按需取消注释） --------------------------
    # print("\n===== 批量提取测试集特征 =====")
    # batch_extract_test_features(
    #     test_data_path=TEST_DATA_PATH,
    #     model_path=MODEL_SAVE_PATH,
    #     conf_thresh=CONF_THRESH,
    #     output_json_path="D:/bysj/data/features/oil_test_batch_5cls_fixed.json"
    # )
