# -*- coding = utf-8 -*-
# @Time: 2025/1/16
# @Author: Qinghao Liu
# @File: LR.py
# @Software: PyCharm
# @Email: 1580748414@qq.com

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
import numpy as np

# 读取正负样本文件
data_positive = pd.read_csv('危险性样本集正new降雨纠正.csv', encoding='gbk')
# data_negative = pd.read_csv('危险性样本集负new降雨纠正1.csv', encoding='gbk')
data_negative = pd.read_csv('危险性样本集_时空随机_负降雨纠正1.csv', encoding='gbk')


# 数据划分（保持原数据划分逻辑）
train_positive = data_positive.head(int(len(data_positive) * 0.8))
test_positive = data_positive.tail(len(data_positive) - len(train_positive))

train_negative = data_negative.head(int(len(data_negative) * 0.8))
test_negative = data_negative.tail(len(data_negative) - len(train_negative))

# 合并数据集
X_train = np.vstack([train_positive.iloc[:, 4:27].values, train_negative.iloc[:, 4:27].values])
y_train = np.hstack([train_positive.iloc[:, 0].values, train_negative.iloc[:, 0].values])

X_test = np.vstack([test_positive.iloc[:, 4:27].values, test_negative.iloc[:, 4:27].values])
y_test = np.hstack([test_positive.iloc[:, 0].values, test_negative.iloc[:, 0].values])

# 填充缺失值
imputer = SimpleImputer(strategy='constant', fill_value=0)
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# 标准化处理
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 初始化逻辑回归模型
lr_classifier = LogisticRegression(C=1.0, solver='liblinear', max_iter=1000)
lr_classifier.fit(X_train_scaled, y_train)

# 预测与评估
y_pred_labels = lr_classifier.predict(X_test_scaled)

# 将预测值转换为二分类标签（0 或 1），使用 0.5 作为阈值
y_pred_labels = (y_pred_labels >= 0.6).astype(int)

# 混淆矩阵计算
test_data = pd.DataFrame({'pred': y_pred_labels, 'label': y_test})
TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]

# 核心指标计算
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

# 输出诊断报告
print(f"[类别分布] 正样本: {len(test_positive)}, 负样本: {len(test_negative)}")
print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
print("----- 性能指标 -----")
print(f"准确率 (Accuracy): {(TP + TN) / (TP + FP + TN + FN):.2%}")
print(f"精确率 (Precision): {precision:.2%}")
print(f"召回率 (Recall): {recall:.2%}")
print(f"F1 Score: {f1:.2%}")
print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}")
print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}")

# 预测样本处理
pred_samples = pd.read_csv('E:\GAT实验\GAT危险性评价\\20250930_prediction_samples.csv', encoding='gbk')
x_pred = np.clip(pred_samples.iloc[:, 4:27].values, 0, None)
x_pred = imputer.transform(x_pred)  # 使用训练时的填充器处理预测数据
x_pred_scaled = scaler.transform(x_pred)

# 输出预测概率
y_pred = lr_classifier.predict_proba(x_pred_scaled)[:, 1]

# 保存结果
def save_y_pred(y_pred, file_path):
    pd.DataFrame(y_pred, columns=['Predicted_Value']).to_csv(file_path, index=False)

save_y_pred(y_pred, 'LR_hazard_prednew.csv')
