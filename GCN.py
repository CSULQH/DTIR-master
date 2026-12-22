# import torch
# import pandas as pd
# import numpy as np
# import time
# import matplotlib.pyplot as plt
# from torch_geometric.data import Data, DataLoader
# from torch_geometric.nn import GCNConv, global_mean_pool
# from torch.optim.lr_scheduler import CosineAnnealingLR
# from sklearn.metrics import roc_auc_score, f1_score
# from sklearn.preprocessing import MinMaxScaler
#
# # 数据预处理模块
# class LandslideDataset:
#     def __init__(self, pos_file, neg_file):
#         # 分别读取正负样本文件
#         self.pos_df = pd.read_csv(pos_file, encoding='gbk')
#         self.neg_df = pd.read_csv(neg_file, encoding='gbk')
#         # 特征列和标签列（确保特征列从第5列开始，共33个特征）
#         self.feature_columns = self.pos_df.columns[4:]  # 假设特征从第5列开始
#         if len(self.feature_columns) != 33:
#             raise ValueError(f"特征列数量不正确，应为33个，实际为{len(self.feature_columns)}个")
#         self.label_column = 'label'
#         # 添加标签列
#         self.pos_df[self.label_column] = 1  # 正样本标签为1
#         self.neg_df[self.label_column] = 0  # 负样本标签为0
#         # 特征标准化
#         self.scaler = MinMaxScaler()
#         # 转换为数值类型，确保没有非数值列
#         self.pos_df[self.feature_columns] = self.pos_df[self.feature_columns].apply(pd.to_numeric, errors='coerce')
#         self.neg_df[self.feature_columns] = self.neg_df[self.feature_columns].apply(pd.to_numeric, errors='coerce')
#         # 处理缺失值
#         self.pos_df[self.feature_columns] = self.pos_df[self.feature_columns].fillna(0)
#         self.neg_df[self.feature_columns] = self.neg_df[self.feature_columns].fillna(0)
#         # 标准化
#         self.pos_df[self.feature_columns] = self.scaler.fit_transform(self.pos_df[self.feature_columns])
#         self.neg_df[self.feature_columns] = self.scaler.transform(self.neg_df[self.feature_columns])
#         # 计算特征相关性矩阵
#         combined_df = pd.concat([self.pos_df, self.neg_df])
#         correlation_matrix = combined_df[self.feature_columns].corr().abs()
#         # 将 pandas DataFrame 转换为 PyTorch 张量
#         self.correlation_matrix = torch.tensor(correlation_matrix.values, dtype=torch.float)
#
#     def _create_graph(self, row):
#         # 确保特征列的数据类型为数值类型
#         features = row[self.feature_columns].values.astype(np.float32)
#         features = torch.tensor(features, dtype=torch.float32)
#         features = torch.nan_to_num(features, nan=0.0, posinf=1e9, neginf=-1e9)
#         features = torch.clamp(features, min=-1e9, max=1e9)
#         node_features = features.view(-1, 1)
#         num_nodes = node_features.size(0)
#         # 根据相关性矩阵构建边
#         edge_indices = torch.where(self.correlation_matrix > 0.3)
#         edge_index = torch.stack(edge_indices)
#         mask = edge_index[0] != edge_index[1]
#         edge_index = edge_index[:, mask]
#         return Data(x=node_features, edge_index=edge_index, y=torch.tensor([row[self.label_column]], dtype=torch.float32))
#
#     def get_datasets(self):
#         """生成训练集和测试集"""
#         # 分割正样本
#         pos_split = int(0.7 * len(self.pos_df))
#         train_pos = [self._create_graph(row) for _, row in self.pos_df.iloc[:pos_split].iterrows()]
#         test_pos = [self._create_graph(row) for _, row in self.pos_df.iloc[pos_split:].iterrows()]
#         # 分割负样本
#         neg_split = int(0.7 * len(self.neg_df))
#         train_neg = [self._create_graph(row) for _, row in self.neg_df.iloc[:neg_split].iterrows()]
#         test_neg = [self._create_graph(row) for _, row in self.neg_df.iloc[neg_split:].iterrows()]
#         return train_pos + train_neg, test_pos + test_neg
#
#
# # GCN模型架构
# class GCNLandslide(torch.nn.Module):
#     def __init__(self, in_channels=1, hidden_dim=64):
#         super().__init__()
#         self.conv1 = GCNConv(in_channels, hidden_dim)
#         self.conv2 = GCNConv(hidden_dim, hidden_dim)
#         self.classifier = torch.nn.Sequential(
#             torch.nn.Linear(hidden_dim, 32),
#             torch.nn.ReLU(),
#             torch.nn.Dropout(0.5),
#             torch.nn.Linear(32, 1),
#             torch.nn.Sigmoid()
#         )
#
#     def forward(self, data):
#         x, edge_index, batch = data.x, data.edge_index, data.batch
#         x = self.conv1(x, edge_index)
#         x = torch.relu(x)
#         x = self.conv2(x, edge_index)
#         x = global_mean_pool(x, batch)
#         return self.classifier(x)
#
#
# # 训练与评估模块
# class Trainer:
#     def __init__(self, model, train_loader, test_loader):
#         self.model = model
#         self.train_loader = train_loader
#         self.test_loader = test_loader
#         self.optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4)
#         self.scheduler = CosineAnnealingLR(self.optimizer, T_max=50, eta_min=1e-5)
#         self.criterion = torch.nn.BCELoss()
#
#     def train_epoch(self):
#         self.model.train()
#         total_loss = 0
#         for batch in self.train_loader:
#             self.optimizer.zero_grad()
#             out = self.model(batch)
#             loss = self.criterion(out, batch.y.float().unsqueeze(1))
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
#             self.optimizer.step()
#             total_loss += loss.item()
#         return total_loss / len(self.train_loader)
#
#     @torch.no_grad()
#     def evaluate(self):
#         self.model.eval()
#         y_true, y_pred = [], []
#         for batch in self.test_loader:
#             preds = self.model(batch)
#             y_true.extend(batch.y.tolist())
#             y_pred.extend(preds.squeeze().tolist())
#         y_pred = np.nan_to_num(y_pred, nan=0).clip(0, 1)
#         y_pred_binary = (np.array(y_pred) > 0.6).astype(int)
#         self._generate_diagnostic_report(y_true, y_pred_binary, y_pred)
#         return {
#             'auc': roc_auc_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.5,
#             'f1': f1_score(y_true, y_pred_binary),
#             'val_loss': self.criterion(torch.tensor(y_pred, dtype=torch.float32).unsqueeze(1),
#                                        torch.tensor(y_true, dtype=torch.float32).unsqueeze(1)).item()
#         }
#
#     def _generate_diagnostic_report(self, y_true, y_pred_binary, y_pred):
#         test_data = pd.DataFrame({'label': y_true, 'pred': y_pred_binary, 'prob': y_pred})
#         TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#         FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#         TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#         FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#         precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#         recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#         f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#         accuracy = (TP + TN) / len(test_data)
#         print(f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#         print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#         print("----- 性能指标 -----")
#         print(f"准确率 (Accuracy): {accuracy:.2%}")
#         print(f"精确率 (Precision): {precision:.2%}")
#         print(f"召回率 (Recall): {recall:.2%}")
#         print(f"F1 Score: {f1:.2%}")
#         print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#         print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
#
# # 主程序
# if __name__ == "__main__":
#     # 初始化数据集
#     dataset = LandslideDataset(
#         pos_file="危险性样本集正.csv",
#         neg_file="危险性样本集负1.csv"
#     )
#     train_data, test_data = dataset.get_datasets()
#     # 数据加载器
#     train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
#     test_loader = DataLoader(test_data, batch_size=32)
#     # 模型训练
#     model = GCNLandslide()
#     trainer = Trainer(model, train_loader, test_loader)
#     # 记录训练损失和验证损失
#     train_losses = []
#     val_losses = []
#     best_val_loss = float('inf')
#     patience = 10
#     trigger_times = 0
#     best_model_path = "best_gcn_landslide.pth"
#     for epoch in range(200):
#         loss = trainer.train_epoch()
#         metrics = trainer.evaluate()
#         train_losses.append(loss)
#         val_losses.append(metrics['val_loss'])
#         trainer.scheduler.step(metrics['val_loss'])
#         print(f"Epoch {epoch:02d} | "
#               f"Loss: {loss:.4f} | "
#               f"Val Loss: {metrics['val_loss']:.4f} | "
#               f"AUC: {metrics['auc']:.4f} | "
#               f"F1: {metrics['f1']:.4f}")
#         # 早停机制和保存最佳模型
#         if metrics['val_loss'] < best_val_loss:
#             best_val_loss = metrics['val_loss']
#             trigger_times = 0
#             torch.save(model.state_dict(), best_model_path)
#             print("保存最佳模型")
#         else:
#             trigger_times += 1
#             if trigger_times >= patience:
#                 print("Early stopping!")
#                 break
#     # 绘制损失曲线
#     plt.figure(figsize=(10, 5))
#     plt.plot(train_losses, label='Training Loss')
#     plt.plot(val_losses, label='Validation Loss')
#     plt.title('Training and Validation Loss Curves')
#     plt.xlabel('Epoch')
#     plt.ylabel('Loss')
#     plt.legend()
#     plt.grid(True)
#     plt.savefig('training_validation_loss_GCN.png')
#     plt.close()
#     # 加载最佳模型
#     model.load_state_dict(torch.load(best_model_path))
#     print("加载最佳模型完成")
#     # 预测功能
#     def predict_on_file(file_path, output_path, batch_size=64):
#         df = pd.read_csv(file_path, encoding='gbk')
#         # 确保预测数据的特征列与训练数据一致
#         if not all(df.columns[4:] == dataset.feature_columns):
#             # 如果列名不一致，尝试重新排列列的顺序
#             if set(df.columns[4:]) == set(dataset.feature_columns):
#                 df = df[dataset.feature_columns]
#             else:
#                 raise ValueError("预测数据的特征列与训练数据不一致")
#         # 转换为数值类型，确保没有非数值列
#         df[dataset.feature_columns] = df[dataset.feature_columns].apply(pd.to_numeric, errors='coerce')
#         # 处理缺失值
#         df[dataset.feature_columns] = df[dataset.feature_columns].fillna(0)
#         # 对预测数据进行标准化处理
#         df[dataset.feature_columns] = dataset.scaler.transform(df[dataset.feature_columns])
#         model.eval()
#         similarities = []
#         batch = []
#         for _, row in df.iterrows():
#             # 确保特征列的数据类型为数值类型
#             features = row[dataset.feature_columns].values.astype(np.float32)
#             features = torch.tensor(features, dtype=torch.float32)
#             features = torch.nan_to_num(features, nan=0.0, posinf=1e9, neginf=-1e9)
#             features = torch.clamp(features, min=-1e9, max=1e9)
#             node_features = features.view(-1, 1)
#             num_nodes = node_features.size(0)
#             # 根据相关性矩阵构建边
#             edge_indices = torch.where(dataset.correlation_matrix > 0.3)
#             edge_index = torch.stack(edge_indices)
#             mask = edge_index[0] != edge_index[1]
#             edge_index = edge_index[:, mask]
#             batch.append(Data(x=node_features, edge_index=edge_index))
#
#             # 当批次大小达到阈值时进行预测
#             if len(batch) >= batch_size:
#                 loader = DataLoader(batch, batch_size=batch_size)
#                 for data in loader:
#                     preds = model(data)
#                     similarities.extend(preds.squeeze().tolist())
#                 batch = []
#         # 处理剩余样本
#         if batch:
#             loader = DataLoader(batch, batch_size=len(batch))
#             for data in loader:
#                 preds = model(data)
#                 similarities.extend(preds.squeeze().tolist())
#         # 将预测结果保存到CSV文件
#         pd.DataFrame(similarities, columns=['similarity']).to_csv(output_path, index=False)
#         print(f'预测结果已保存至{output_path}')
#
#     t1 = time.time()
#     # 预测并保存结果
#     predict_on_file('E:\GAT实验\GAT危险性评价\\20240526_prediction_samples.csv', 'gcn_hazard_end.csv')
#     t2 = time.time()
#     print(f'预测过程耗时: {t2-t1:.2f}秒')

"改为读取4列二阶降雨特征"
import torch
import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.preprocessing import MinMaxScaler

# 数据预处理模块
class LandslideDataset:
    def __init__(self, pos_file, neg_file):
        # 分别读取正负样本文件
        self.pos_df = pd.read_csv(pos_file, encoding='gbk')
        self.neg_df = pd.read_csv(neg_file, encoding='gbk')
        # 特征列和标签列
        self.feature_columns = self.pos_df.columns[4:27]  # 假设特征从第5列开始，共23个特征
        if len(self.feature_columns) != 23:
            raise ValueError(f"特征列数量不正确，应为23个，实际为{len(self.feature_columns)}个")
        self.label_column = 'label'
        # 添加标签列
        self.pos_df[self.label_column] = 1  # 正样本标签为1
        self.neg_df[self.label_column] = 0  # 负样本标签为0
        # 特征标准化
        self.scaler = MinMaxScaler()
        # 转换为数值类型，确保没有非数值列
        self.pos_df[self.feature_columns] = self.pos_df[self.feature_columns].apply(pd.to_numeric, errors='coerce')
        self.neg_df[self.feature_columns] = self.neg_df[self.feature_columns].apply(pd.to_numeric, errors='coerce')
        # 处理缺失值
        self.pos_df[self.feature_columns] = self.pos_df[self.feature_columns].fillna(0)
        self.neg_df[self.feature_columns] = self.neg_df[self.feature_columns].fillna(0)
        # 标准化
        self.pos_df[self.feature_columns] = self.scaler.fit_transform(self.pos_df[self.feature_columns])
        self.neg_df[self.feature_columns] = self.scaler.transform(self.neg_df[self.feature_columns])
        # 计算特征相关性矩阵
        combined_df = pd.concat([self.pos_df, self.neg_df])
        correlation_matrix = combined_df[self.feature_columns].corr().abs()
        # 将 pandas DataFrame 转换为 PyTorch 张量
        self.correlation_matrix = torch.tensor(correlation_matrix.values, dtype=torch.float)

    def _create_graph(self, row):
        # 确保特征列的数据类型为数值类型
        features = row[self.feature_columns].values.astype(np.float32)
        features = torch.tensor(features, dtype=torch.float32)
        features = torch.nan_to_num(features, nan=0.0, posinf=1e9, neginf=-1e9)
        features = torch.clamp(features, min=-1e9, max=1e9)
        node_features = features.view(-1, 1)
        num_nodes = node_features.size(0)
        # 根据相关性矩阵构建边
        edge_indices = torch.where(self.correlation_matrix > 0.3)
        edge_index = torch.stack(edge_indices)
        mask = edge_index[0] != edge_index[1]
        edge_index = edge_index[:, mask]
        return Data(x=node_features, edge_index=edge_index, y=torch.tensor([row[self.label_column]], dtype=torch.float32))

    def get_datasets(self):
        """生成训练集和测试集"""
        # 分割正样本
        pos_split = int(0.8 * len(self.pos_df))
        train_pos = [self._create_graph(row) for _, row in self.pos_df.iloc[:pos_split].iterrows()]
        test_pos = [self._create_graph(row) for _, row in self.pos_df.iloc[pos_split:].iterrows()]
        # 分割负样本
        neg_split = int(0.8 * len(self.neg_df))
        train_neg = [self._create_graph(row) for _, row in self.neg_df.iloc[:neg_split].iterrows()]
        test_neg = [self._create_graph(row) for _, row in self.neg_df.iloc[neg_split:].iterrows()]
        return train_pos + train_neg, test_pos + test_neg


# GCN模型架构
class GCNLandslide(torch.nn.Module):
    def __init__(self, in_channels=1, hidden_dim=64):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(32, 1),
            torch.nn.Sigmoid()
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.conv2(x, edge_index)
        x = global_mean_pool(x, batch)
        return self.classifier(x)


# 训练与评估模块
class Trainer:
    def __init__(self, model, train_loader, test_loader):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=50, eta_min=1e-5)
        self.criterion = torch.nn.BCELoss()

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        for batch in self.train_loader:
            self.optimizer.zero_grad()
            out = self.model(batch)
            loss = self.criterion(out, batch.y.float().unsqueeze(1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        y_true, y_pred = [], []
        for batch in self.test_loader:
            preds = self.model(batch)
            y_true.extend(batch.y.tolist())
            y_pred.extend(preds.squeeze().tolist())
        y_pred = np.nan_to_num(y_pred, nan=0).clip(0, 1)
        y_pred_binary = (np.array(y_pred) > 0.6).astype(int)
        # 计算最佳模型的性能指标并存储
        TP = len([x for x, y in zip(y_pred_binary, y_true) if x == 1 and y == 1])
        FP = len([x for x, y in zip(y_pred_binary, y_true) if x == 1 and y == 0])
        TN = len([x for x, y in zip(y_pred_binary, y_true) if x == 0 and y == 0])
        FN = len([x for x, y in zip(y_pred_binary, y_true) if x == 0 and y == 1])

        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (TP + TN) / len(y_true)
        miss_rate = FN / (TP + FN) if (TP + FN) > 0 else 0
        false_alarm = FP / (FP + TN) if (FP + TN) > 0 else 0

        # 存储指标
        self.best_metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'miss_rate': miss_rate,
            'false_alarm': false_alarm
        }

        self._generate_diagnostic_report(y_true, y_pred_binary, y_pred)
        return {
            'auc': roc_auc_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.5,
            'f1': f1_score(y_true, y_pred_binary),
            'val_loss': self.criterion(torch.tensor(y_pred, dtype=torch.float32).unsqueeze(1),
                                       torch.tensor(y_true, dtype=torch.float32).unsqueeze(1)).item()
        }

    def _generate_diagnostic_report(self, y_true, y_pred_binary, y_pred):
        test_data = pd.DataFrame({'label': y_true, 'pred': y_pred_binary, 'prob': y_pred})
        TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
        FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
        TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
        FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (TP + TN) / len(test_data)
        print(f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
        print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
        print("----- 性能指标 -----")
        print(f"准确率 (Accuracy): {accuracy:.2%}")
        print(f"精确率 (Precision): {precision:.2%}")
        print(f"召回率 (Recall): {recall:.2%}")
        print(f"F1 Score: {f1:.2%}")
        print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
        print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")


# 主程序
if __name__ == "__main__":
    # 初始化数据集
    dataset = LandslideDataset(
        pos_file="危险性样本集正new降雨纠正.csv",
        # neg_file = "危险性样本集负new降雨纠正1.csv"
        neg_file = "危险性样本集_时空随机_负降雨纠正1.csv"
    )
    train_data, test_data = dataset.get_datasets()
    # 数据加载器
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=32)
    # 模型训练
    model = GCNLandslide()
    trainer = Trainer(model, train_loader, test_loader)
    # 记录训练损失和验证损失
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience = 15
    trigger_times = 0
    best_model_path = "best_gcn_landslide.pth"
    for epoch in range(200):
        loss = trainer.train_epoch()
        metrics = trainer.evaluate()
        train_losses.append(loss)
        val_losses.append(metrics['val_loss'])
        trainer.scheduler.step(metrics['val_loss'])
        print(f"Epoch {epoch:02d} | "
              f"Loss: {loss:.4f} | "
              f"Val Loss: {metrics['val_loss']:.4f} | "
              f"AUC: {metrics['auc']:.4f} | "
              f"F1: {metrics['f1']:.4f}")
        # 早停机制和保存最佳模型
        if metrics['val_loss'] < best_val_loss:
            best_val_loss = metrics['val_loss']
            trigger_times = 0
            torch.save(model.state_dict(), best_model_path)
            print("保存最佳模型")
        else:
            trigger_times += 1
            if trigger_times >= patience:
                print("Early stopping!")
                break
    # 绘制损失曲线
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_validation_loss_GCN.png')
    plt.close()
    # 加载最佳模型
    model.load_state_dict(torch.load(best_model_path))
    print("加载最佳模型完成")

    # 重新评估最佳模型并打印6个指标值
    trainer.evaluate()
    best_metrics = trainer.best_metrics
    print("\n最佳模型的6个指标值:")
    print(f"准确率 (Accuracy): {best_metrics['accuracy']:.2%}")
    print(f"精确率 (Precision): {best_metrics['precision']:.2%}")
    print(f"召回率 (Recall): {best_metrics['recall']:.2%}")
    print(f"F1 Score: {best_metrics['f1']:.2%}")
    print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.2%}")
    print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.2%}")

    # 预测功能
    def predict_on_file(file_path, output_path, batch_size=64):
        df = pd.read_csv(file_path, encoding='gbk')
        # 确保预测数据的特征列与训练数据一致
        if not all(df.columns[4:27] == dataset.feature_columns):
            # 如果列名不一致，尝试重新排列列的顺序
            if set(df.columns[4:27]) == set(dataset.feature_columns):
                df = df[dataset.feature_columns]
            else:
                raise ValueError("预测数据的特征列与训练数据不一致")
        # 转换为数值类型，确保没有非数值列
        df[dataset.feature_columns] = df[dataset.feature_columns].apply(pd.to_numeric, errors='coerce')
        # 处理缺失值
        df[dataset.feature_columns] = df[dataset.feature_columns].fillna(0)
        # 对预测数据进行标准化处理
        df[dataset.feature_columns] = dataset.scaler.transform(df[dataset.feature_columns])
        model.eval()
        similarities = []
        batch = []
        for _, row in df.iterrows():
            # 确保特征列的数据类型为数值类型
            features = row[dataset.feature_columns].values.astype(np.float32)
            features = torch.tensor(features, dtype=torch.float32)
            features = torch.nan_to_num(features, nan=0.0, posinf=1e9, neginf=-1e9)
            features = torch.clamp(features, min=-1e9, max=1e9)
            node_features = features.view(-1, 1)
            num_nodes = node_features.size(0)
            # 根据相关性矩阵构建边
            edge_indices = torch.where(dataset.correlation_matrix > 0.3)
            edge_index = torch.stack(edge_indices)
            mask = edge_index[0] != edge_index[1]
            edge_index = edge_index[:, mask]
            batch.append(Data(x=node_features, edge_index=edge_index))

            # 当批次大小达到阈值时进行预测
            if len(batch) >= batch_size:
                loader = DataLoader(batch, batch_size=batch_size)
                for data in loader:
                    preds = model(data)
                    similarities.extend(preds.squeeze().tolist())
                batch = []
        # 处理剩余样本
        if batch:
            loader = DataLoader(batch, batch_size=len(batch))
            for data in loader:
                preds = model(data)
                similarities.extend(preds.squeeze().tolist())
        # 将预测结果保存到CSV文件
        pd.DataFrame(similarities, columns=['similarity']).to_csv(output_path, index=False)
        print(f'预测结果已保存至{output_path}')

    t1 = time.time()
    # 预测并保存结果
    predict_on_file('E:\GAT实验\GAT危险性评价\\20250930_prediction_samples.csv', 'gcn_hazard_endnew.csv')
    t2 = time.time()
    print(f'预测过程耗时: {t2-t1:.2f}秒')