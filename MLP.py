"改为读取4列二阶降雨特征"
# -*- coding = utf-8 -*-
# @Time: 2025/7/26
# @Author: Qinghao Liu
# @File: DeepMLP.py
# @Software: PyCharm
# @Email: 1580748414@qq.com

import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch
import time
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import OneCycleLR
from sklearn.metrics import classification_report, roc_auc_score, f1_score

# 检查GPU可用性
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# 加载数据
def load_data(file_path):
    data = pd.read_csv(file_path, encoding='gbk')
    return data


# 数据预处理
def preprocess_data(data, scaler=None):
    y = data.iloc[:, 0].values  # 确保y是一维数组
    X = data.iloc[:, 4:27].values
    if scaler is None:
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    X_scaled = np.nan_to_num(X_scaled)  # 处理NaN值
    return X_scaled, y, scaler  # 返回X_scaled, y, 和scaler


# 辅助函数：生成性能报告
def _generate_pi_mlp_report(y_true, y_pred, y_prob):
    test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
    TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
    FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
    TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
    FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (TP + TN) / len(test_data)
    miss_rate = FN / (TP + FN) if (TP + FN) > 0 else 0
    false_alarm = FP / (FP + TN) if (FP + TN) > 0 else 0
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5

    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'miss_rate': miss_rate,
        'false_alarm': false_alarm,
        'auc': auc
    }

    return metrics


# 深层多层感知机(Deep MLP)模型
class DeepMLPModel(nn.Module):
    def __init__(self, input_dim, output_dim, d_model=128, dropout=0.5):
        super(DeepMLPModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.fc3 = nn.Linear(d_model, d_model)
        self.fc4 = nn.Linear(d_model, d_model // 2)
        self.fc5 = nn.Linear(d_model // 2, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

        # 初始化模型参数
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src):
        src = src.squeeze(1)
        src = self.fc1(src)
        src = self.relu(src)
        src = self.dropout(src)
        src = self.fc2(src)
        src = self.relu(src)
        src = self.dropout(src)
        src = self.fc3(src)
        src = self.relu(src)
        src = self.dropout(src)
        src = self.fc4(src)
        src = self.relu(src)
        src = self.dropout(src)
        output = self.fc5(src)
        return output


# 主函数
if __name__ == "__main__":
    # 设置随机种子以确保可重复性
    random_seed = 42
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)

    # 加载正负样本数据
    pos_data = load_data("危险性样本集正new降雨纠正.csv")
    # neg_data = load_data("危险性样本集负new降雨纠正1.csv")
    neg_data = load_data("危险性样本集_时空随机_负降雨纠正1.csv")

    # 数据预处理
    X_pos_scaled, y_pos, pos_scaler = preprocess_data(pos_data)
    X_neg_scaled, y_neg, neg_scaler = preprocess_data(neg_data, pos_scaler)

    # 划分训练集和测试集
    pos_split = int(0.8 * len(pos_data))
    neg_split = int(0.8 * len(neg_data))

    X_train_pos, X_test_pos = X_pos_scaled[:pos_split], X_pos_scaled[pos_split:]
    y_train_pos, y_test_pos = y_pos[:pos_split], y_pos[pos_split:]

    X_train_neg, X_test_neg = X_neg_scaled[:neg_split], X_neg_scaled[neg_split:]
    y_train_neg, y_test_neg = y_neg[:neg_split], y_neg[neg_split:]

    # 合并正负样本
    X_train = np.vstack([X_train_pos, X_train_neg])
    X_test = np.vstack([X_test_pos, X_test_neg])
    y_train = np.concatenate([y_train_pos, y_train_neg])
    y_test = np.concatenate([y_test_pos, y_test_neg])

    # 转换为Tensor
    train_data = TensorDataset(torch.tensor(X_train, dtype=torch.float32).unsqueeze(1),
                               torch.tensor(y_train, dtype=torch.long))
    test_data = TensorDataset(torch.tensor(X_test, dtype=torch.float32).unsqueeze(1),
                              torch.tensor(y_test, dtype=torch.long))

    # 创建DataLoader
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

    # 模型参数
    input_dim = X_train.shape[1]
    output_dim = 2
    d_model = 128
    dropout = 0.5

    # 初始化模型
    model = DeepMLPModel(input_dim, output_dim, d_model, dropout).to(device)

    # 训练参数
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    criterion = nn.CrossEntropyLoss()
    scheduler = OneCycleLR(
        optimizer, max_lr=0.005, epochs=150,
        steps_per_epoch=len(train_loader),
        pct_start=0.2
    )

    # 早停和最佳模型保存
    best_f1 = 0
    best_metrics = {}
    patience = 30
    patience_counter = 0
    best_model_path = "best_deep_mlp.pth"

    # 训练循环
    for epoch in range(150):
        # 训练阶段
        model.train()
        total_loss = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        # 测试阶段
        model.eval()
        y_true = []
        y_pred = []
        y_prob = []
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                probabilities = F.softmax(outputs, dim=1).cpu().numpy()
                predicted = (probabilities[:, 1] >= 0.6).astype(int)  # 动态调整阈值
                y_true.extend(targets.cpu().numpy())
                y_pred.extend(predicted)
                y_prob.extend(probabilities[:, 1])

        # 计算性能指标
        metrics = _generate_pi_mlp_report(y_true, y_pred, y_prob)
        print(f"\n===== Epoch {epoch} 当前指标水平 =====")
        print(f"F1 Score: {metrics['f1']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"漏报率 (Miss Rate): {metrics['miss_rate']:.4f}")
        print(f"误报率 (False Alarm): {metrics['false_alarm']:.4f}")
        print(f"AUC: {metrics['auc']:.4f}")

        # 更新最佳模型
        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            best_metrics = metrics.copy()
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"New best model (Epoch {epoch}): F1={best_f1:.4f}")
        else:
            patience_counter += 1

        # 早停检查
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
            break

        scheduler.step()

    # 输出最佳模型的性能指标
    print("\n===== 最佳模型评估指标 =====")
    print(f"F1 Score: {best_metrics['f1']:.4f}")
    print(f"Precision: {best_metrics['precision']:.4f}")
    print(f"Recall: {best_metrics['recall']:.4f}")
    print(f"Accuracy: {best_metrics['accuracy']:.4f}")
    print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
    print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
    print(f"AUC: {best_metrics['auc']:.4f}")

    # 加载最佳模型并进行预测
    model.load_state_dict(torch.load(best_model_path))
    print("\n加载最佳模型完成")

    # 重新评估最佳模型并打印6个指标值
    model.eval()
    y_true = []
    y_pred = []
    y_prob = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            probabilities = F.softmax(outputs, dim=1).cpu().numpy()
            predicted = (probabilities[:, 1] >= 0.6).astype(int)  # 动态调整阈值
            y_true.extend(targets.cpu().numpy())
            y_pred.extend(predicted)
            y_prob.extend(probabilities[:, 1])

        # 计算最佳模型的性能指标
        best_metrics = _generate_pi_mlp_report(y_true, y_pred, y_prob)
        print("\n===== 最佳模型的6个指标值 =====")
        print(f"准确率 (Accuracy): {best_metrics['accuracy']:.2%}")
        print(f"精确率 (Precision): {best_metrics['precision']:.2%}")
        print(f"召回率 (Recall): {best_metrics['recall']:.2%}")
        print(f"F1 Score: {best_metrics['f1']:.2%}")
        print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.2%}")
        print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.2%}")


        # 预测功能
        def predict_on_file(model, file_path, output_path, scaler, pos_data):
            df = pd.read_csv(file_path, encoding='gbk')
            if not all(df.columns[4:27] == pos_data.columns[4:27]):
                if set(df.columns[4:27]) == set(pos_data.columns[4:27]):
                    df = df[pos_data.columns[4:27]]
                else:
                    raise ValueError("预测数据的特征列与训练数据不一致")

            # 预处理：数值转换 + 填充NaN
            df[pos_data.columns[4:27]] = df[pos_data.columns[4:27]].apply(pd.to_numeric, errors='coerce').fillna(0.0)
            df[pos_data.columns[4:27]] = scaler.transform(df[pos_data.columns[4:27]])

            # 创建TensorDataset和DataLoader以批处理方式预测
            tensor_features = torch.tensor(df[pos_data.columns[4:27]].values.astype(np.float32))
            tensor_dataset = TensorDataset(tensor_features)
            data_loader = DataLoader(tensor_dataset, batch_size=64, shuffle=False)  # 根据实际内存调整batch_size

            model.eval()
            similarities = []
            with torch.no_grad():
                for batch in data_loader:
                    inputs = batch[0].unsqueeze(1).to(device)
                    preds = model(inputs)
                    probabilities = F.softmax(preds, dim=1)
                    similarities.extend(probabilities[:, 1].cpu().numpy().tolist())

            # 保存预测结果
            pd.DataFrame(similarities, columns=['similarity']).to_csv(output_path, index=False)
            print(f'预测结果已保存至{output_path}')


        # 使用预测函数
        t1 = time.time()
        predict_on_file(model, 'E:\\GAT实验\\GAT危险性评价\\20250930_prediction_samples.csv', 'DeepMLP_hazard_endnew.csv',
                        pos_scaler, pos_data)
        t2 = time.time()
        print(f'预测过程耗时: {t2 - t1:.2f}秒')