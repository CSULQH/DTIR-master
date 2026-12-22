# # -*- coding = utf-8 -*-
# # @Time: 2025/6/28
# # @Author: Qinghao Liu
# # @File: Transformer.py
# # @Software: PyCharm
# # @Email: 1580748414@qq.com
#
#
# import pandas as pd
# from sklearn.preprocessing import MinMaxScaler
# import torch
# import time
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np
# from torch.utils.data import TensorDataset, DataLoader
# from torch.optim.lr_scheduler import StepLR
# import matplotlib.pyplot as plt
# from sklearn.metrics import classification_report, roc_auc_score, f1_score
#
# # 检查GPU可用性
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
# # 加载数据
# def load_data(file_path):
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
# # 数据预处理
# def preprocess_data(data, scaler=None):
#     y = data.iloc[:, 0].values  # 确保y是一维数组
#     X = data.iloc[:, 4:].values
#     if scaler is None:
#         scaler = MinMaxScaler()
#         X_scaled = scaler.fit_transform(X)
#     else:
#         X_scaled = scaler.transform(X)
#     X_scaled = np.nan_to_num(X_scaled)  # 处理NaN值
#     return X_scaled, y, scaler  # 返回X_scaled, y, 和scaler
#
# # 位置编码模块
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=5000):
#         super(PositionalEncoding, self).__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0).transpose(0, 1)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         return x + self.pe[:x.size(0), :]
#
# # Transformer模型
# class TransformerModel(nn.Module):
#     def __init__(self, input_dim, output_dim, d_model=128, nhead=4, num_layers=2, dropout=0.1):
#         super(TransformerModel, self).__init__()
#         self.embedding = nn.Linear(input_dim, d_model)
#         self.pos_encoder = PositionalEncoding(d_model)
#         encoder_layers = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout)
#         self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
#         self.fc = nn.Linear(d_model, output_dim)
#         self.dropout = nn.Dropout(dropout)
#
#         # 初始化模型参数
#         for p in self.parameters():
#             if p.dim() > 1:
#                 nn.init.xavier_uniform_(p)
#
#     def forward(self, src):
#         # src: (batch_size, sequence_length, input_dim)
#         src = src.permute(1, 0, 2)  # (sequence_length, batch_size, input_dim)
#         src = self.embedding(src)
#         src = self.pos_encoder(src)  # 应用位置编码
#         src = self.dropout(src)
#         output = self.transformer_encoder(src)
#         output = output.permute(1, 0, 2)  # (batch_size, sequence_length, d_model)
#         output = output.mean(dim=1)  # (batch_size, d_model)
#         output = self.fc(output)
#         return output
#
# # 训练模型
# class Trainer:
#     def __init__(self, model, train_loader, test_loader):
#         self.model = model
#         self.train_loader = train_loader
#         self.test_loader = test_loader
#         self.optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.01)
#         self.scheduler = StepLR(self.optimizer, step_size=20, gamma=0.1)
#         self.criterion = nn.CrossEntropyLoss()
#
#     def train_epoch(self):
#         self.model.train()
#         total_loss = 0
#         for inputs, targets in self.train_loader:
#             inputs, targets = inputs.to(device), targets.to(device)
#             self.optimizer.zero_grad()
#             outputs = self.model(inputs)
#             loss = self.criterion(outputs, targets)
#             loss.backward()
#             self.optimizer.step()
#             total_loss += loss.item()
#         return total_loss / len(self.train_loader)
#
#     @torch.no_grad()
#     def evaluate(self):
#         self.model.eval()
#         y_true = []
#         y_pred = []
#         y_prob = []
#         total_loss = 0
#         for inputs, targets in self.test_loader:
#             inputs, targets = inputs.to(device), targets.to(device)
#             outputs = self.model(inputs)
#             loss = self.criterion(outputs, targets)
#             total_loss += loss.item()
#             probabilities = F.softmax(outputs, dim=1).cpu().numpy()
#             # 根据0.6的阈值划分类别
#             predicted = (probabilities[:, 1] >= 0.6).astype(int)  # 这里修改了阈值
#             y_true.extend(targets.cpu().numpy())
#             y_pred.extend(predicted)
#             y_prob.extend(probabilities[:, 1])
#         test_loss = total_loss / len(self.test_loader)
#         self._generate_diagnostic_report(y_true, y_pred, y_prob)
#         return {
#             'auc': roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5,
#             'f1': f1_score(y_true, y_pred),
#             'val_loss': test_loss
#         }
#
#     def _generate_diagnostic_report(self, y_true, y_pred, y_prob):
#         test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#         TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#         FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#         TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#         FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#         precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#         recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#         f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#         accuracy = (TP + TN) / len(test_data)
#         print(
#             f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#         print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#         print("----- 性能指标 -----")
#         print(f"准确率 (Accuracy): {accuracy:.2%}")
#         print(f"精确率 (Precision): {precision:.2%}")
#         print(f"召回率 (Recall): {recall:.2%}")
#         print(f"F1 Score: {f1:.2%}")
#         print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#         print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
# # 主函数
# if __name__ == "__main__":
#     # 初始化数据集
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#
#     # 数据预处理
#     X_pos_scaled, y_pos, pos_scaler = preprocess_data(pos_data)
#     X_neg_scaled, y_neg, neg_scaler = preprocess_data(neg_data, pos_scaler)
#
#     # 计算划分索引
#     pos_split = int(0.7 * len(pos_data))
#     neg_split = int(0.7 * len(neg_data))
#
#     # 划分训练集和测试集
#     X_train_pos, X_test_pos = X_pos_scaled[:pos_split], X_pos_scaled[pos_split:]
#     y_train_pos, y_test_pos = y_pos[:pos_split], y_pos[pos_split:]
#
#     X_train_neg, X_test_neg = X_neg_scaled[:neg_split], X_neg_scaled[neg_split:]
#     y_train_neg, y_test_neg = y_neg[:neg_split], y_neg[neg_split:]
#
#     # 合并正负样本
#     X_train = np.vstack([X_train_pos, X_train_neg])
#     X_test = np.vstack([X_test_pos, X_test_neg])
#     y_train = np.concatenate([y_train_pos, y_train_neg])
#     y_test = np.concatenate([y_test_pos, y_test_neg])
#
#     # 转换为Tensor
#     train_data = TensorDataset(torch.tensor(X_train, dtype=torch.float32).unsqueeze(1), torch.tensor(y_train, dtype=torch.long))
#     test_data = TensorDataset(torch.tensor(X_test, dtype=torch.float32).unsqueeze(1), torch.tensor(y_test, dtype=torch.long))
#
#     # 创建DataLoader
#     train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
#     test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
#
#     # 定义要搜索的参数网格
#     param_grid = {
#         'd_model': [64],
#         'nhead': [2],
#         'lr': [5e-5]
#     }
#
#     # 保存最佳模型参数和性能
#     best_auc = 0.0
#     best_params = {}
#     best_model_path = "best_transformer_pth"
#
#     # 网格搜索
#     for d_model in param_grid['d_model']:
#         for nhead in param_grid['nhead']:
#             if d_model % nhead != 0:
#                 continue  # 跳过d_model不能被nhead整除的情况
#             for lr in param_grid['lr']:
#                 # 初始化模型
#                 input_dim = X_train.shape[1]
#                 output_dim = 2
#                 num_layers = 3
#                 dropout = 0.4
#
#                 model = TransformerModel(input_dim, output_dim, d_model, nhead, num_layers, dropout).to(device)
#
#                 # 打印当前参数组合
#                 print("\n当前参数组合:")
#                 print(f"d_model: {d_model}, nhead: {nhead}, lr: {lr}")
#
#                 # 初始化训练器
#                 optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
#                 trainer = Trainer(model, train_loader, test_loader)
#                 trainer.optimizer = optimizer
#
#                 # 训练和评估
#                 train_losses = []
#                 val_losses = []
#                 best_val_loss = float('inf')
#                 patience = 20
#                 trigger_times = 0
#
#                 for epoch in range(300):
#                     loss = trainer.train_epoch()
#                     metrics = trainer.evaluate()
#                     train_losses.append(loss)
#                     val_losses.append(metrics['val_loss'])
#                     print(f"Epoch {epoch:02d} | "
#                           f"Loss: {loss:.4f} | "
#                           f"Val Loss: {metrics['val_loss']:.4f} | "
#                           f"AUC: {metrics['auc']:.4f} | "
#                           f"F1: {metrics['f1']:.4f}")
#
#                     # 早停机制和保存最佳模型
#                     if metrics['val_loss'] < best_val_loss:
#                         best_val_loss = metrics['val_loss']
#                         trigger_times = 0
#                         torch.save(model.state_dict(), best_model_path)
#                         print("保存当前参数组合下的最佳模型")
#                     else:
#                         trigger_times += 1
#                         if trigger_times >= patience:
#                             print("Early stopping!")
#                             break
#
#                 # 使用当前参数组合下的最佳模型进行评估
#                 model.load_state_dict(torch.load(best_model_path))
#                 metrics = trainer.evaluate()
#                 print(f"\n当前参数组合下的最佳模型性能:")
#                 print(f"AUC: {metrics['auc']:.4f}, F1: {metrics['f1']:.4f}")
#
#                 # 更新全局最佳模型
#                 if metrics['auc'] > best_auc:
#                     best_auc = metrics['auc']
#                     best_params = {
#                         'd_model': d_model,
#                         'nhead': nhead,
#                         'lr': lr
#                     }
#                     # 可以选择在这里保存全局最佳模型
#                     print("更新全局最佳模型!")
#
#     # 输出最佳参数组合
#     print("\n最佳参数组合:")
#     print(f"d_model: {best_params['d_model']}, nhead: {best_params['nhead']}, lr: {best_params['lr']}")
#     print(f"对应的AUC: {best_auc:.4f}")
#
#     # 绘制损失曲线（这里仅绘制最后一个参数组合的损失曲线）
#     plt.figure(figsize=(10, 5))
#     plt.plot(train_losses, label='Training Loss')
#     plt.plot(val_losses, label='Validation Loss')
#     plt.title('Training and Validation Loss Curves')
#     plt.xlabel('Epoch')
#     plt.ylabel('Loss')
#     plt.legend()
#     plt.grid(True)
#     plt.savefig('training_validation_loss.png')
#     plt.close()
#
#     # 加载最佳模型进行预测
#     # 这里可以根据best_params重新初始化模型并加载对应的权重
#     d_model = best_params['d_model']
#     nhead = best_params['nhead']
#     lr = best_params['lr']
#     input_dim = X_train.shape[1]
#     output_dim = 2
#     num_layers = 3
#     dropout = 0.4
#     model = TransformerModel(input_dim, output_dim, d_model, nhead, num_layers, dropout).to(device)
#     model.load_state_dict(torch.load(best_model_path))
#     print("加载最佳模型完成")
#
#     def predict_on_file(model, file_path, output_path, scaler, pos_data):
#         df = pd.read_csv(file_path, encoding='gbk')
#         if not all(df.columns[4:] == pos_data.columns[4:]):
#             if set(df.columns[4:]) == set(pos_data.columns[4:]):
#                 df = df[pos_data.columns]
#             else:
#                 raise ValueError("预测数据的特征列与训练数据不一致")
#
#         # 预处理：数值转换 + 填充NaN
#         df[pos_data.columns[4:]] = df[pos_data.columns[4:]].apply(pd.to_numeric, errors='coerce').fillna(0.0)
#         df[pos_data.columns[4:]] = scaler.transform(df[pos_data.columns[4:]])
#
#         # 创建TensorDataset和DataLoader以批处理方式预测
#         tensor_features = torch.tensor(df[pos_data.columns[4:]].values.astype(np.float32))
#         tensor_dataset = TensorDataset(tensor_features)
#         data_loader = DataLoader(tensor_dataset, batch_size=64, shuffle=False)  # 根据实际内存调整batch_size
#
#         model.eval()
#         similarities = []
#         with torch.no_grad():
#             for batch in data_loader:
#                 inputs = batch[0].unsqueeze(1).to(device)
#                 preds = model(inputs)
#                 probabilities = F.softmax(preds, dim=1)
#                 similarities.extend(probabilities[:, 1].cpu().numpy().tolist())
#
#         # 保存预测结果
#         pd.DataFrame(similarities, columns=['similarity']).to_csv(output_path, index=False)
#         print(f'预测结果已保存至{output_path}')
#
#     # 使用预测函数
#     t1 = time.time()
#     predict_on_file(model, 'E:\GAT实验\GAT危险性评价\\20240526_prediction_samples.csv', 'Transformer_hazard_end.csv', pos_scaler, pos_data)
#     t2 = time.time()
#     print(f'预测过程耗时: {t2 - t1:.2f}秒')

"改为读取4列二阶降雨特征"
# -*- coding = utf-8 -*-
# @Time: 2025/6/28
# @Author: Qinghao Liu
# @File: Transformer.py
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
from torch.optim.lr_scheduler import StepLR
import matplotlib.pyplot as plt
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
    # 修改为只使用第4到第27列
    X = data.iloc[:, 4:27].values
    if scaler is None:
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    X_scaled = np.nan_to_num(X_scaled)  # 处理NaN值
    return X_scaled, y, scaler  # 返回X_scaled, y, 和scaler


# 辅助函数：生成性能报告
def _generate_pi_transformer_report(y_true, y_pred, y_prob):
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


# 位置编码模块
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]


# Transformer模型
class TransformerModel(nn.Module):
    def __init__(self, input_dim, output_dim, d_model=128, nhead=4, num_layers=2, dropout=0.1):
        super(TransformerModel, self).__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layers = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        self.fc = nn.Linear(d_model, output_dim)
        self.dropout = nn.Dropout(dropout)

        # 初始化模型参数
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src):
        # src: (batch_size, sequence_length, input_dim)
        src = src.permute(1, 0, 2)  # (sequence_length, batch_size, input_dim)
        src = self.embedding(src)
        src = self.pos_encoder(src)  # 应用位置编码
        src = self.dropout(src)
        output = self.transformer_encoder(src)
        output = output.permute(1, 0, 2)  # (batch_size, sequence_length, d_model)
        output = output.mean(dim=1)  # (batch_size, d_model)
        output = self.fc(output)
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
    train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=16, shuffle=False)

    # 模型参数
    input_dim = X_train.shape[1]
    output_dim = 2
    d_model = 64
    nhead = 4
    num_layers = 2
    dropout = 0.1

    # 初始化模型
    model = TransformerModel(input_dim, output_dim, d_model, nhead, num_layers, dropout).to(device)

    # 训练参数
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.002, epochs=150,
        steps_per_epoch=len(train_loader),
        pct_start=0.3
    )

    # 早停和最佳模型保存
    best_f1 = 0
    best_metrics = {}
    patience = 10
    patience_counter = 0
    best_model_path = "best_transformer.pth"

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
                predicted = (probabilities[:, 1] >= 0.6).astype(int)
                y_true.extend(targets.cpu().numpy())
                y_pred.extend(predicted)
                y_prob.extend(probabilities[:, 1])

        # 计算性能指标
        metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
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
    predict_on_file(model, 'E:\GAT实验\GAT危险性评价\\20250930_prediction_samples.csv', 'Transformer_hazard_endnew.csv',
                    pos_scaler, pos_data)
    t2 = time.time()
    print(f'预测过程耗时: {t2 - t1:.2f}秒')