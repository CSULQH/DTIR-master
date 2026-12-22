"去除样本扩充和噪声增强"
# import pandas as pd
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score
# from sklearn.preprocessing import StandardScaler
# import numpy as np
# from torch.optim.lr_scheduler import StepLR
# import math
# from sklearn.model_selection import train_test_split
# import warnings
# import pickle
# import os
#
# warnings.filterwarnings('ignore')
#
# # 检查GPU可用性
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
#
# # 加载数据
# def load_data(file_path):
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     """
#     生成PI-Transformer的详细性能报告
#     """
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#
#     print(
#         f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
#
# class HybridPITransformer(nn.Module):
#     """
#     混合PI-Transformer：结合端到端时序学习和特征工程的优势
#     """
#
#     def __init__(self, engineered_feature_dim, d_model=96, nhead=4, num_layers=1, dropout=0.4):
#         super(HybridPITransformer, self).__init__()
#         self.pos_encoding = PositionalEncoding(d_model, max_len=10)
#         self.temporal_projection = nn.Linear(1, d_model)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=d_model,
#             dropout=dropout,
#             activation='gelu',
#             batch_first=True,
#             norm_first=True
#         )
#         self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#         self.temporal_compressor = nn.Sequential(
#             nn.Linear(d_model, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Dropout(dropout * 0.8)
#         )
#         self.feature_branch = nn.Sequential(
#             nn.Linear(engineered_feature_dim, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(d_model, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Dropout(dropout * 0.7)
#         )
#         self.cross_attention = nn.MultiheadAttention(
#             embed_dim=d_model // 2, num_heads=2, dropout=dropout, batch_first=True
#         )
#         self.branch_weight_predictor = nn.Sequential(
#             nn.Linear(d_model, 16),
#             nn.GELU(),
#             nn.Linear(16, 2),
#             nn.Softmax(dim=1)
#         )
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model // 2, 16),
#             nn.LayerNorm(16),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(16, 2)
#         )
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, rainfall_sequence, engineered_features):
#         batch_size = rainfall_sequence.size(0)
#         temporal_embedded = self.temporal_projection(rainfall_sequence)
#         temporal_embedded = self.pos_encoding(temporal_embedded)
#         temporal_encoded = self.temporal_transformer(temporal_embedded)
#         temporal_pooled = torch.mean(temporal_encoded, dim=1)
#         temporal_features = self.temporal_compressor(temporal_pooled)
#         engineered_features_processed = self.feature_branch(engineered_features)
#         # Ensure engineered_features_processed is 3-D
#         if len(engineered_features_processed.shape) != 3:
#             engineered_features_processed = engineered_features_processed.unsqueeze(1)
#         temporal_enhanced, _ = self.cross_attention(
#             temporal_features.unsqueeze(1),
#             engineered_features_processed,
#             engineered_features_processed
#         )
#         temporal_enhanced = temporal_enhanced.squeeze(1)
#         combined_for_weight = torch.cat([temporal_enhanced, engineered_features_processed.squeeze(1)], dim=1)
#         branch_weights = self.branch_weight_predictor(combined_for_weight)
#         weighted_temporal = temporal_enhanced * branch_weights[:, 0:1]
#         weighted_engineered = engineered_features_processed.squeeze(1) * branch_weights[:, 1:2]
#         fused_features = weighted_temporal + weighted_engineered
#         logits = self.classifier(fused_features)
#         return logits
#
#
# class PositionalEncoding(nn.Module):
#     """位置编码"""
#
#     def __init__(self, d_model, max_len=10):
#         super(PositionalEncoding, self).__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len).unsqueeze(1).float()
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         return x + self.pe[:, :x.size(1)]
#
#
# def engineer_rainfall_features(rainfall_seq):
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#     n_samples = rainfall_seq.shape[0]
#     rainfall_sum = np.sum(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_mean = np.mean(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_std = np.std(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_max = np.max(rainfall_seq, axis=1).reshape(-1, 1)
#     decay_weights = np.array([0.9 ** i for i in range(10)])
#     weighted_rainfall = np.sum(rainfall_seq * decay_weights, axis=1).reshape(-1, 1)
#     continuous_days = []
#     for i in range(n_samples):
#         seq = rainfall_seq[i]
#         continuous = 0
#         max_continuous = 0
#         for rain in seq:
#             if rain > 0.1:
#                 continuous += 1
#                 max_continuous = max(max_continuous, continuous)
#             else:
#                 continuous = 0
#         continuous_days.append(max_continuous)
#     continuous_days = np.array(continuous_days).reshape(-1, 1)
#     if rainfall_seq.shape[1] > 1:
#         rainfall_diff = np.diff(rainfall_seq, axis=1)
#         max_increase = np.max(rainfall_diff, axis=1).reshape(-1, 1)
#         max_decrease = np.min(rainfall_diff, axis=1).reshape(-1, 1)
#     else:
#         max_increase = np.zeros((n_samples, 1))
#         max_decrease = np.zeros((n_samples, 1))
#     peak_positions = []
#     for i in range(n_samples):
#         seq = rainfall_seq[i]
#         if np.max(seq) > 0:
#             peak_pos = np.argmax(seq) / max(len(seq) - 1, 1)
#         else:
#             peak_pos = 0.5
#         peak_positions.append(peak_pos)
#     peak_positions = np.array(peak_positions).reshape(-1, 1)
#     mid_point = rainfall_seq.shape[1] // 2
#     early_rain = np.sum(rainfall_seq[:, :mid_point], axis=1)
#     late_rain = np.sum(rainfall_seq[:, mid_point:], axis=1)
#     rain_ratio = np.where(late_rain > 0, early_rain / (late_rain + 1e-8), early_rain).reshape(-1, 1)
#     features_list = [rainfall_sum, rainfall_mean, rainfall_std, rainfall_max,
#                      weighted_rainfall, continuous_days, max_increase, max_decrease,
#                      peak_positions, rain_ratio]
#     for i, feat in enumerate(features_list):
#         feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
#         features_list[i] = feat
#     engineered_features = np.hstack(features_list)
#     return engineered_features
#
#
# def engineer_interaction_features(static_env, rainfall_agg, rainfall_seq):
#     static_env = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg = np.nan_to_num(rainfall_agg, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#     n_samples = static_env.shape[0]
#     interactions = []
#     if static_env.shape[1] >= 13:
#         slope = static_env[:, 12]
#     else:
#         slope = static_env[:, -1]
#     if static_env.shape[1] >= 21:
#         elevation = static_env[:, 20]
#     else:
#         elevation = static_env[:, min(20, static_env.shape[1] - 1)]
#     if static_env.shape[1] >= 11:
#         soil_type = static_env[:, 10]
#     else:
#         soil_type = static_env[:, min(10, static_env.shape[1] - 1)]
#     total_rainfall = np.sum(rainfall_seq, axis=1)
#     max_rainfall = np.max(rainfall_seq, axis=1)
#     if rainfall_agg.shape[1] >= 1:
#         max_hourly_rain = rainfall_agg[:, 0]
#     else:
#         max_hourly_rain = max_rainfall
#     slope_rain_interaction = slope * total_rainfall
#     interactions.append(slope_rain_interaction.reshape(-1, 1))
#     elevation_rain_interaction = elevation * total_rainfall
#     interactions.append(elevation_rain_interaction.reshape(-1, 1))
#     soil_rain_interaction = soil_type * max_rainfall
#     interactions.append(soil_rain_interaction.reshape(-1, 1))
#     terrain_complexity = slope * elevation / (np.max(slope * elevation) + 1e-8)
#     interactions.append(terrain_complexity.reshape(-1, 1))
#     comprehensive_risk = terrain_complexity * total_rainfall * max_hourly_rain
#     interactions.append(comprehensive_risk.reshape(-1, 1))
#     for i, feat in enumerate(interactions):
#         feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
#         interactions[i] = feat
#     interaction_features = np.hstack(interactions)
#     return interaction_features
#
#
# def enhanced_preprocess_data(data, env_scaler=None, trigger_scaler=None, seq_scaler=None,
#                              interaction_scaler=None, rainfall_eng_scaler=None):
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 19].values
#     rainfall_agg_features = data.iloc[:, 4 + 19:4 + 19 + 4].values
#     rainfall_seq_features = data.iloc[:, 4 + 19 + 4: 4 + 19 + 4 + 10].values
#     print(f"原始特征维度:")
#     print(f"静态环境特征: {static_env_features.shape}")
#     print(f"降雨聚合特征: {rainfall_agg_features.shape}")
#     print(f"历史降雨序列: {rainfall_seq_features.shape}")
#     print("开始特征工程...")
#     rainfall_engineered = engineer_rainfall_features(rainfall_seq_features)
#     print(f"工程化降雨特征: {rainfall_engineered.shape}")
#     interaction_features = engineer_interaction_features(static_env_features, rainfall_agg_features,
#                                                          rainfall_seq_features)
#     print(f"交互特征: {interaction_features.shape}")
#     static_env_features = pd.DataFrame(static_env_features).fillna(pd.DataFrame(static_env_features).mean()).values
#     rainfall_agg_features = pd.DataFrame(rainfall_agg_features).fillna(
#         pd.DataFrame(rainfall_agg_features).mean()).values
#     rainfall_seq_features = pd.DataFrame(rainfall_seq_features).fillna(
#         pd.DataFrame(rainfall_seq_features).mean()).values
#     print("开始标准化...")
#     if env_scaler is None:
#         env_scaler = StandardScaler()
#         static_env_scaled = env_scaler.fit_transform(static_env_features)
#         print("  静态环境特征: 训练新的scaler")
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         print("  静态环境特征: 使用已有scaler")
#     if trigger_scaler is None:
#         trigger_scaler = StandardScaler()
#         rainfall_agg_scaled = trigger_scaler.fit_transform(rainfall_agg_features)
#         print("  降雨聚合特征: 训练新的scaler")
#     else:
#         rainfall_agg_scaled = trigger_scaler.transform(rainfall_agg_features)
#         print("  降雨聚合特征: 使用已有scaler")
#     if seq_scaler is None:
#         seq_scaler = StandardScaler()
#         rainfall_seq_scaled = seq_scaler.fit_transform(rainfall_seq_features)
#         print("  降雨序列特征: 训练新的scaler")
#     else:
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#         print("  降雨序列特征: 使用已有scaler")
#     if rainfall_eng_scaler is None:
#         rainfall_eng_scaler = StandardScaler()
#         rainfall_engineered_scaled = rainfall_eng_scaler.fit_transform(rainfall_engineered)
#         print(f"  工程化降雨特征: 训练新的scaler, 输入维度={rainfall_engineered.shape}")
#     else:
#         print(
#             f"  工程化降雨特征: 使用已有scaler, 期望维度={rainfall_eng_scaler.n_features_in_}, 实际维度={rainfall_engineered.shape[1]}")
#         if rainfall_engineered.shape[1] != rainfall_eng_scaler.n_features_in_:
#             print(f"  ❌ 维度不匹配! 重新训练scaler...")
#             rainfall_eng_scaler = StandardScaler()
#             rainfall_engineered_scaled = rainfall_eng_scaler.fit_transform(rainfall_engineered)
#         else:
#             rainfall_engineered_scaled = rainfall_eng_scaler.transform(rainfall_engineered)
#     if interaction_scaler is None:
#         interaction_scaler = StandardScaler()
#         interaction_scaled = interaction_scaler.fit_transform(interaction_features)
#         print(f"  交互特征: 训练新的scaler, 输入维度={interaction_features.shape}")
#     else:
#         print(
#             f"  交互特征: 使用已有scaler, 期望维度={interaction_scaler.n_features_in_}, 实际维度={interaction_features.shape[1]}")
#         if interaction_features.shape[1] != interaction_scaler.n_features_in_:
#             print(f"  ❌ 维度不匹配! 重新训练scaler...")
#             interaction_scaler = StandardScaler()
#             interaction_scaled = interaction_scaler.fit_transform(interaction_features)
#         else:
#             interaction_scaled = interaction_scaler.transform(interaction_features)
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg_scaled = np.nan_to_num(rainfall_agg_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_engineered_scaled = np.nan_to_num(rainfall_engineered_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     interaction_scaled = np.nan_to_num(interaction_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     print(f"最终标准化特征维度:")
#     print(f"静态环境: {static_env_scaled.shape}")
#     print(f"降雨聚合: {rainfall_agg_scaled.shape}")
#     print(f"降雨序列: {rainfall_seq_scaled.shape}")
#     print(f"工程化降雨: {rainfall_engineered_scaled.shape}")
#     print(f"交互特征: {interaction_scaled.shape}")
#     return (static_env_scaled, rainfall_agg_scaled, rainfall_seq_scaled,
#             rainfall_engineered_scaled, interaction_scaled, y,
#             env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler)
#
#
# def save_scalers(env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler,
#                  feature_indices, feature_importances, feature_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'trigger_scaler': trigger_scaler,
#         'seq_scaler': seq_scaler,
#         'rainfall_eng_scaler': rainfall_eng_scaler,
#         'interaction_scaler': interaction_scaler,
#         'feature_indices': feature_indices,
#         'feature_importances': feature_importances,
#         'feature_dim': feature_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers, feature indices and importances saved to {scaler_path}")
#
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers, feature indices and importances loaded from {scaler_path}")
#     return (scalers['env_scaler'], scalers['trigger_scaler'], scalers['seq_scaler'],
#             scalers['rainfall_eng_scaler'], scalers['interaction_scaler'],
#             scalers['feature_indices'], scalers['feature_importances'], scalers['feature_dim'])
#
#
# def predict(model, file_path, env_scaler, trigger_scaler, seq_scaler,
#             rainfall_eng_scaler, interaction_scaler, feature_indices, feature_dim):
#     data = load_data(file_path)
#     data_with_dummy_label = data.copy()
#     data_with_dummy_label.insert(0, 'dummy_label', 0)
#     (static_env_test, rainfall_agg_test, rainfall_seq_test, rainfall_eng_test,
#      interaction_test, _, _, _, _, _, _) = enhanced_preprocess_data(
#         data_with_dummy_label,
#         env_scaler, trigger_scaler, seq_scaler,
#         interaction_scaler, rainfall_eng_scaler
#     )
#     engineered_features_test = np.hstack([
#         static_env_test, rainfall_agg_test,
#         rainfall_eng_test, interaction_test
#     ])
#     # 确保特征维度与训练时一致
#     if engineered_features_test.shape[1] != feature_dim:
#         raise ValueError(f"特征维度不匹配! 训练时维度: {feature_dim}, 当前维度: {engineered_features_test.shape[1]}")
#     selected_engineered_features_test = engineered_features_test[:, feature_indices]
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, 10, 1)
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(selected_engineered_features_test, dtype=torch.float32)
#     )
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, eng_batch in test_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             logits = model(seq_batch, eng_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#     return np.array(risk_probabilities)
#
#
# def train_hybrid_pi_transformer_with_save(random_seed=42, verbose=True):
#     print(f"🚀 开始混合PI-Transformer训练并保存所有必要组件... (种子: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#     train_indices, test_indices = train_test_split(
#         range(len(all_data)),
#         test_size=0.2,
#         random_state=random_seed,
#         stratify=y_labels
#     )
#     train_data = all_data.iloc[train_indices].reset_index(drop=True)
#     test_data = all_data.iloc[test_indices].reset_index(drop=True)
#     y_train = y_labels[train_indices]
#     y_test = y_labels[test_indices]
#     if verbose:
#         print(f"训练集: {len(train_data)} 样本")
#         print(f"测试集: {len(test_data)} 样本")
#     (static_env_train, rainfall_agg_train, rainfall_seq_train, rainfall_eng_train,
#      interaction_train, y_train_processed,
#      env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler) = enhanced_preprocess_data(
#         train_data)
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, 10, 1)
#     engineered_features_train = np.hstack([
#         static_env_train, rainfall_agg_train,
#         rainfall_eng_train, interaction_train
#     ])
#     labels_train = y_train
#
#     from imblearn.over_sampling import BorderlineSMOTE
#     X_train_combined = np.hstack([rainfall_sequences_train.reshape(rainfall_sequences_train.shape[0], -1),
#                                   engineered_features_train])
#     sampler = BorderlineSMOTE(random_state=random_seed, k_neighbors=3)
#     X_train_balanced, y_train_balanced = sampler.fit_resample(X_train_combined, labels_train)
#     seq_dim = rainfall_sequences_train.shape[1] * rainfall_sequences_train.shape[2]
#     X_train_seq_balanced = X_train_balanced[:, :seq_dim].reshape(-1, 10, 1)
#     X_train_eng_balanced = X_train_balanced[:, seq_dim:]
#     if verbose:
#         print(f"平衡后训练集: {X_train_seq_balanced.shape[0]} 样本")
#     train_dataset = TensorDataset(
#         torch.tensor(X_train_seq_balanced, dtype=torch.float32),
#         torch.tensor(X_train_eng_balanced, dtype=torch.float32),
#         torch.tensor(y_train_balanced, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_train, dtype=torch.float32),
#         torch.tensor(engineered_features_train, dtype=torch.float32),
#         torch.tensor(labels_train, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#     feature_dim = engineered_features_train.shape[1]
#     model = HybridPITransformer(
#         engineered_feature_dim=feature_dim,
#         d_model=96,
#         nhead=4,
#         num_layers=1,
#         dropout=0.4
#     ).to(device)
#     if verbose:
#         print(f"混合PI-Transformer参数量: {sum(p.numel() for p in model.parameters()):,}")
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#     best_f1 = 0
#     best_metrics = {}
#     patience = 10
#     patience_counter = 0
#     for epoch in range(150):
#         model.train()
#         total_loss = 0
#         for seq_batch, eng_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             targets = targets.to(device)
#             optimizer.zero_grad()
#             logits = model(seq_batch, eng_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#             total_loss += loss.item()
#         if epoch % 5 == 0 or not verbose:
#             model.eval()
#             y_true = []
#             y_pred = []
#             y_prob = []
#             with torch.no_grad():
#                 for seq_batch, eng_batch, targets in test_loader:
#                     seq_batch = seq_batch.to(device)
#                     eng_batch = eng_batch.to(device)
#                     targets = targets.to(device)
#                     logits = model(seq_batch, eng_batch)
#                     probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                     predicted = torch.argmax(logits, dim=1).cpu().numpy()
#                     y_true.extend(targets.cpu().numpy())
#                     y_pred.extend(predicted)
#                     y_prob.extend(probabilities[:, 1])
#             f1 = f1_score(y_true, y_pred)
#             auc = roc_auc_score(y_true, y_prob)
#             precision = precision_score(y_true, y_pred)
#             recall = recall_score(y_true, y_pred)
#             accuracy = accuracy_score(y_true, y_pred)
#             current_metrics = {
#                 'f1': f1,
#                 'auc': auc,
#                 'precision': precision,
#                 'recall': recall,
#                 'accuracy': accuracy
#             }
#             if verbose and epoch % 5 == 0:
#                 _generate_pi_transformer_report(y_true, y_pred, y_prob)
#             if f1 > best_f1:
#                 best_f1 = f1
#                 best_metrics = current_metrics.copy()
#                 patience_counter = 0
#                 torch.save(model.state_dict(), f'hybrid_pi_transformer_best_{random_seed}.pth')
#                 if verbose:
#                     print(f"★ 新的最佳模型 (Epoch {epoch}): F1={best_f1:.4f}, AUC={auc:.4f}")
#             else:
#                 patience_counter += 1
#             if verbose and epoch % 15 == 0:
#                 print(f"Epoch {epoch}: Loss={total_loss / len(train_loader):.4f}, F1={f1:.4f}, AUC={auc:.4f}")
#         scheduler.step()
#         if patience_counter >= patience:
#             if verbose:
#                 print(f"\n早停触发 - 在第 {epoch} 轮停止训练")
#             break
#     print(f"\n🎯 开始阈值优化...")
#     model.load_state_dict(torch.load(f'hybrid_pi_transformer_best_{random_seed}.pth'))
#     model.eval()
#     y_true = []
#     y_prob = []
#     with torch.no_grad():
#         for seq_batch, eng_batch, targets in test_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             targets = targets.to(device)
#             logits = model(seq_batch, eng_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             y_true.extend(targets.cpu().numpy())
#             y_prob.extend(probabilities[:, 1])
#     original_f1 = best_metrics['f1']
#     best_threshold_f1 = original_f1
#     optimal_threshold = 0.5
#     for threshold in np.arange(0.25, 0.85, 0.01):
#         y_pred_threshold = (np.array(y_prob) >= threshold).astype(int)
#         current_f1 = f1_score(y_true, y_pred_threshold)
#         if current_f1 > best_threshold_f1:
#             best_threshold_f1 = current_f1
#             optimal_threshold = threshold
#     if best_threshold_f1 > original_f1:
#         if verbose:
#             print(f"✅ 阈值优化成功: {original_f1:.4f} → {best_threshold_f1:.4f} (阈值={optimal_threshold:.3f})")
#         y_pred_optimal = (np.array(y_prob) >= optimal_threshold).astype(int)
#         best_metrics.update({
#             'f1': best_threshold_f1,
#             'precision': precision_score(y_true, y_pred_optimal),
#             'recall': recall_score(y_true, y_pred_optimal),
#             'accuracy': accuracy_score(y_true, y_pred_optimal),
#             'optimal_threshold': optimal_threshold
#         })
#         test_data_optimal = pd.DataFrame({'label': y_true, 'pred': y_pred_optimal, 'prob': y_prob})
#         TP = test_data_optimal[(test_data_optimal['pred'] == 1) & (test_data_optimal['label'] == 1)].shape[0]
#         FP = test_data_optimal[(test_data_optimal['pred'] == 1) & (test_data_optimal['label'] == 0)].shape[0]
#         TN = test_data_optimal[(test_data_optimal['pred'] == 0) & (test_data_optimal['label'] == 0)].shape[0]
#         FN = test_data_optimal[(test_data_optimal['pred'] == 0) & (test_data_optimal['label'] == 1)].shape[0]
#         best_metrics.update({'TP': TP, 'FP': FP, 'TN': TN, 'FN': FN})
#         if verbose:
#             print(f"优化后指标 - 精确率: {best_metrics['precision']:.4f}, 召回率: {best_metrics['recall']:.4f}")
#             print(f"优化后混淆矩阵 - TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     else:
#         if verbose:
#             print(f"🔸 阈值优化无改进，保持原始结果")
#         best_metrics['optimal_threshold'] = 0.5
#     if verbose:
#         print(f"\n🎉 混合PI-Transformer训练完成!")
#         print(f"最终F1分数: {best_metrics['f1']:.4f}")
#         print(f"最终精确率分数: {best_metrics['precision']:.4f}")
#         print(f"最终召回率分数: {best_metrics['recall']:.4f}")
#         print(f"最终准确率分数: {best_metrics['accuracy']:.4f}")
#     # 保存训练时的特征维度
#     feature_dim = engineered_features_train.shape[1]
#     save_scalers(env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler,
#                  feature_indices=None, feature_importances=None, feature_dim=feature_dim, random_seed=random_seed)
#     return best_metrics
#
#
# if __name__ == "__main__":
#     train_result = train_hybrid_pi_transformer_with_save(random_seed=42, verbose=True)
#
#     # 加载预处理工具和特征维度
#     env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler, feature_indices, _, feature_dim = load_scalers(
#         42)
#
#     # 初始化并加载模型
#     model = HybridPITransformer(
#         engineered_feature_dim=feature_dim,
#         d_model=96,
#         nhead=4,
#         num_layers=1,
#         dropout=0.4
#     ).to(device)
#     model.load_state_dict(torch.load('hybrid_pi_transformer_best_42.pth', map_location=device))
#
#     # 进行预测
#     predictions = predict(
#         model,
#         '20240122_prediction_samples.csv',
#         env_scaler, trigger_scaler, seq_scaler,
#         rainfall_eng_scaler, interaction_scaler, feature_indices, feature_dim
#     )
#
#     # 保存预测结果
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('TTT_similarities_end.csv', index=False)
"按照顺序，8:2，重新划分训练、测试集"
# import pandas as pd
# import time
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score
# from sklearn.preprocessing import StandardScaler
# import numpy as np
# from torch.optim.lr_scheduler import StepLR
# import math
# import warnings
# import pickle
# import os
#
# warnings.filterwarnings('ignore')
#
# # 检查GPU可用性
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
#
# # 加载数据
# def load_data(file_path):
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     """
#     生成PI-Transformer的详细性能报告
#     """
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#
#     print(
#         f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
#
# class HybridPITransformer(nn.Module):
#     """
#     混合PI-Transformer：结合端到端时序学习和特征工程的优势
#     """
#
#     def __init__(self, engineered_feature_dim, d_model=96, nhead=4, num_layers=1, dropout=0.4):
#         super(HybridPITransformer, self).__init__()
#         self.pos_encoding = PositionalEncoding(d_model, max_len=10)
#         self.temporal_projection = nn.Linear(1, d_model)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=d_model,
#             dropout=dropout,
#             activation='gelu',
#             batch_first=True,
#             norm_first=True
#         )
#         self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#         self.temporal_compressor = nn.Sequential(
#             nn.Linear(d_model, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Dropout(dropout * 0.8)
#         )
#         self.feature_branch = nn.Sequential(
#             nn.Linear(engineered_feature_dim, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(d_model, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Dropout(dropout * 0.7)
#         )
#         self.cross_attention = nn.MultiheadAttention(
#             embed_dim=d_model // 2, num_heads=2, dropout=dropout, batch_first=True
#         )
#         self.branch_weight_predictor = nn.Sequential(
#             nn.Linear(d_model, 16),
#             nn.GELU(),
#             nn.Linear(16, 2),
#             nn.Softmax(dim=1)
#         )
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model // 2, 16),
#             nn.LayerNorm(16),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(16, 2)
#         )
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, rainfall_sequence, engineered_features):
#         batch_size = rainfall_sequence.size(0)
#         temporal_embedded = self.temporal_projection(rainfall_sequence)
#         temporal_embedded = self.pos_encoding(temporal_embedded)
#         temporal_encoded = self.temporal_transformer(temporal_embedded)
#         temporal_pooled = torch.mean(temporal_encoded, dim=1)
#         temporal_features = self.temporal_compressor(temporal_pooled)
#         engineered_features_processed = self.feature_branch(engineered_features)
#         # Ensure engineered_features_processed is 3-D
#         if len(engineered_features_processed.shape) != 3:
#             engineered_features_processed = engineered_features_processed.unsqueeze(1)
#         temporal_enhanced, _ = self.cross_attention(
#             temporal_features.unsqueeze(1),
#             engineered_features_processed,
#             engineered_features_processed
#         )
#         temporal_enhanced = temporal_enhanced.squeeze(1)
#         combined_for_weight = torch.cat([temporal_enhanced, engineered_features_processed.squeeze(1)], dim=1)
#         branch_weights = self.branch_weight_predictor(combined_for_weight)
#         weighted_temporal = temporal_enhanced * branch_weights[:, 0:1]
#         weighted_engineered = engineered_features_processed.squeeze(1) * branch_weights[:, 1:2]
#         fused_features = weighted_temporal + weighted_engineered
#         logits = self.classifier(fused_features)
#         return logits
#
#
# class PositionalEncoding(nn.Module):
#     """位置编码"""
#
#     def __init__(self, d_model, max_len=10):
#         super(PositionalEncoding, self).__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len).unsqueeze(1).float()
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         return x + self.pe[:, :x.size(1)]
#
#
# def engineer_rainfall_features(rainfall_seq):
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#     n_samples = rainfall_seq.shape[0]
#     rainfall_sum = np.sum(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_mean = np.mean(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_std = np.std(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_max = np.max(rainfall_seq, axis=1).reshape(-1, 1)
#     decay_weights = np.array([0.9 ** i for i in range(10)])
#     weighted_rainfall = np.sum(rainfall_seq * decay_weights, axis=1).reshape(-1, 1)
#     continuous_days = []
#     for i in range(n_samples):
#         seq = rainfall_seq[i]
#         continuous = 0
#         max_continuous = 0
#         for rain in seq:
#             if rain > 0.1:
#                 continuous += 1
#                 max_continuous = max(max_continuous, continuous)
#             else:
#                 continuous = 0
#         continuous_days.append(max_continuous)
#     continuous_days = np.array(continuous_days).reshape(-1, 1)
#     if rainfall_seq.shape[1] > 1:
#         rainfall_diff = np.diff(rainfall_seq, axis=1)
#         max_increase = np.max(rainfall_diff, axis=1).reshape(-1, 1)
#         max_decrease = np.min(rainfall_diff, axis=1).reshape(-1, 1)
#     else:
#         max_increase = np.zeros((n_samples, 1))
#         max_decrease = np.zeros((n_samples, 1))
#     peak_positions = []
#     for i in range(n_samples):
#         seq = rainfall_seq[i]
#         if np.max(seq) > 0:
#             peak_pos = np.argmax(seq) / max(len(seq) - 1, 1)
#         else:
#             peak_pos = 0.5
#         peak_positions.append(peak_pos)
#     peak_positions = np.array(peak_positions).reshape(-1, 1)
#     mid_point = rainfall_seq.shape[1] // 2
#     early_rain = np.sum(rainfall_seq[:, :mid_point], axis=1)
#     late_rain = np.sum(rainfall_seq[:, mid_point:], axis=1)
#     rain_ratio = np.where(late_rain > 0, early_rain / (late_rain + 1e-8), early_rain).reshape(-1, 1)
#     features_list = [rainfall_sum, rainfall_mean, rainfall_std, rainfall_max,
#                      weighted_rainfall, continuous_days, max_increase, max_decrease,
#                      peak_positions, rain_ratio]
#     for i, feat in enumerate(features_list):
#         feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
#         features_list[i] = feat
#     engineered_features = np.hstack(features_list)
#     return engineered_features
#
#
# def engineer_interaction_features(static_env, rainfall_agg, rainfall_seq):
#     static_env = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg = np.nan_to_num(rainfall_agg, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#     n_samples = static_env.shape[0]
#     interactions = []
#     if static_env.shape[1] >= 13:
#         slope = static_env[:, 12]
#     else:
#         slope = static_env[:, -1]
#     if static_env.shape[1] >= 21:
#         elevation = static_env[:, 20]
#     else:
#         elevation = static_env[:, min(20, static_env.shape[1] - 1)]
#     if static_env.shape[1] >= 11:
#         soil_type = static_env[:, 10]
#     else:
#         soil_type = static_env[:, min(10, static_env.shape[1] - 1)]
#     total_rainfall = np.sum(rainfall_seq, axis=1)
#     max_rainfall = np.max(rainfall_seq, axis=1)
#     if rainfall_agg.shape[1] >= 1:
#         max_hourly_rain = rainfall_agg[:, 0]
#     else:
#         max_hourly_rain = max_rainfall
#     slope_rain_interaction = slope * total_rainfall
#     interactions.append(slope_rain_interaction.reshape(-1, 1))
#     elevation_rain_interaction = elevation * total_rainfall
#     interactions.append(elevation_rain_interaction.reshape(-1, 1))
#     soil_rain_interaction = soil_type * max_rainfall
#     interactions.append(soil_rain_interaction.reshape(-1, 1))
#     terrain_complexity = slope * elevation / (np.max(slope * elevation) + 1e-8)
#     interactions.append(terrain_complexity.reshape(-1, 1))
#     comprehensive_risk = terrain_complexity * total_rainfall * max_hourly_rain
#     interactions.append(comprehensive_risk.reshape(-1, 1))
#     for i, feat in enumerate(interactions):
#         feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
#         interactions[i] = feat
#     interaction_features = np.hstack(interactions)
#     return interaction_features
#
#
# def enhanced_preprocess_data(data, env_scaler=None, trigger_scaler=None, seq_scaler=None,
#                              interaction_scaler=None, rainfall_eng_scaler=None):
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 19].values
#     rainfall_agg_features = data.iloc[:, 4 + 19:4 + 19 + 4].values
#     rainfall_seq_features = data.iloc[:, 4 + 19 + 4: 4 + 19 + 4 + 10].values
#     print(f"原始特征维度:")
#     print(f"静态环境特征: {static_env_features.shape}")
#     print(f"降雨聚合特征: {rainfall_agg_features.shape}")
#     print(f"历史降雨序列: {rainfall_seq_features.shape}")
#     print("开始特征工程...")
#     rainfall_engineered = engineer_rainfall_features(rainfall_seq_features)
#     print(f"工程化降雨特征: {rainfall_engineered.shape}")
#     interaction_features = engineer_interaction_features(static_env_features, rainfall_agg_features,
#                                                          rainfall_seq_features)
#     print(f"交互特征: {interaction_features.shape}")
#     static_env_features = pd.DataFrame(static_env_features).fillna(pd.DataFrame(static_env_features).mean()).values
#     rainfall_agg_features = pd.DataFrame(rainfall_agg_features).fillna(
#         pd.DataFrame(rainfall_agg_features).mean()).values
#     rainfall_seq_features = pd.DataFrame(rainfall_seq_features).fillna(
#         pd.DataFrame(rainfall_seq_features).mean()).values
#     print("开始标准化...")
#     if env_scaler is None:
#         env_scaler = StandardScaler()
#         static_env_scaled = env_scaler.fit_transform(static_env_features)
#         print("  静态环境特征: 训练新的scaler")
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         print("  静态环境特征: 使用已有scaler")
#     if trigger_scaler is None:
#         trigger_scaler = StandardScaler()
#         rainfall_agg_scaled = trigger_scaler.fit_transform(rainfall_agg_features)
#         print("  降雨聚合特征: 训练新的scaler")
#     else:
#         rainfall_agg_scaled = trigger_scaler.transform(rainfall_agg_features)
#         print("  降雨聚合特征: 使用已有scaler")
#     if seq_scaler is None:
#         seq_scaler = StandardScaler()
#         rainfall_seq_scaled = seq_scaler.fit_transform(rainfall_seq_features)
#         print("  降雨序列特征: 训练新的scaler")
#     else:
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#         print("  降雨序列特征: 使用已有scaler")
#     if rainfall_eng_scaler is None:
#         rainfall_eng_scaler = StandardScaler()
#         rainfall_engineered_scaled = rainfall_eng_scaler.fit_transform(rainfall_engineered)
#         print(f"  工程化降雨特征: 训练新的scaler, 输入维度={rainfall_engineered.shape}")
#     else:
#         print(
#             f"  工程化降雨特征: 使用已有scaler, 期望维度={rainfall_eng_scaler.n_features_in_}, 实际维度={rainfall_engineered.shape[1]}")
#         if rainfall_engineered.shape[1] != rainfall_eng_scaler.n_features_in_:
#             print(f"  ❌ 维度不匹配! 重新训练scaler...")
#             rainfall_eng_scaler = StandardScaler()
#             rainfall_engineered_scaled = rainfall_eng_scaler.fit_transform(rainfall_engineered)
#         else:
#             rainfall_engineered_scaled = rainfall_eng_scaler.transform(rainfall_engineered)
#     if interaction_scaler is None:
#         interaction_scaler = StandardScaler()
#         interaction_scaled = interaction_scaler.fit_transform(interaction_features)
#         print(f"  交互特征: 训练新的scaler, 输入维度={interaction_features.shape}")
#     else:
#         print(
#             f"  交互特征: 使用已有scaler, 期望维度={interaction_scaler.n_features_in_}, 实际维度={interaction_features.shape[1]}")
#         if interaction_features.shape[1] != interaction_scaler.n_features_in_:
#             print(f"  ❌ 维度不匹配! 重新训练scaler...")
#             interaction_scaler = StandardScaler()
#             interaction_scaled = interaction_scaler.fit_transform(interaction_features)
#         else:
#             interaction_scaled = interaction_scaler.transform(interaction_features)
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg_scaled = np.nan_to_num(rainfall_agg_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_engineered_scaled = np.nan_to_num(rainfall_engineered_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     interaction_scaled = np.nan_to_num(interaction_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     print(f"最终标准化特征维度:")
#     print(f"静态环境: {static_env_scaled.shape}")
#     print(f"降雨聚合: {rainfall_agg_scaled.shape}")
#     print(f"降雨序列: {rainfall_seq_scaled.shape}")
#     print(f"工程化降雨: {rainfall_engineered_scaled.shape}")
#     print(f"交互特征: {interaction_scaled.shape}")
#     return (static_env_scaled, rainfall_agg_scaled, rainfall_seq_scaled,
#             rainfall_engineered_scaled, interaction_scaled, y,
#             env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler)
#
#
# def save_scalers(env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler,
#                  feature_indices, feature_importances, feature_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'trigger_scaler': trigger_scaler,
#         'seq_scaler': seq_scaler,
#         'rainfall_eng_scaler': rainfall_eng_scaler,
#         'interaction_scaler': interaction_scaler,
#         'feature_indices': feature_indices,
#         'feature_importances': feature_importances,
#         'feature_dim': feature_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers, feature indices and importances saved to {scaler_path}")
#
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers, feature indices and importances loaded from {scaler_path}")
#     return (scalers['env_scaler'], scalers['trigger_scaler'], scalers['seq_scaler'],
#             scalers['rainfall_eng_scaler'], scalers['interaction_scaler'],
#             scalers['feature_indices'], scalers['feature_importances'], scalers['feature_dim'])
#
#
# def predict(model, file_path, env_scaler, trigger_scaler, seq_scaler,
#             rainfall_eng_scaler, interaction_scaler, feature_indices, feature_dim):
#     data = load_data(file_path)
#     data_with_dummy_label = data.copy()
#     data_with_dummy_label.insert(0, 'dummy_label', 0)
#     (static_env_test, rainfall_agg_test, rainfall_seq_test, rainfall_eng_test,
#      interaction_test, _, _, _, _, _, _) = enhanced_preprocess_data(
#         data_with_dummy_label,
#         env_scaler, trigger_scaler, seq_scaler,
#         interaction_scaler, rainfall_eng_scaler
#     )
#     engineered_features_test = np.hstack([
#         static_env_test, rainfall_agg_test,
#         rainfall_eng_test, interaction_test
#     ])
#     # 确保特征维度与训练时一致
#     if engineered_features_test.shape[1] != feature_dim:
#         raise ValueError(f"特征维度不匹配! 训练时维度: {feature_dim}, 当前维度: {engineered_features_test.shape[1]}")
#     selected_engineered_features_test = engineered_features_test[:, feature_indices]
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, 10, 1)
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(selected_engineered_features_test, dtype=torch.float32)
#     )
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, eng_batch in test_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             logits = model(seq_batch, eng_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#     return np.array(risk_probabilities)
#
#
# def train_hybrid_pi_transformer_with_save(random_seed=42, verbose=True):
#     print(f"🚀 开始混合PI-Transformer训练并保存所有必要组件... (种子: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     # 分别处理正负样本集，按照要求的方式划分训练集和测试集
#     pos_train_count = int(len(pos_data) * 0.8)
#     neg_train_count = int(len(neg_data) * 0.8)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"训练集: {len(train_data)} 样本")
#         print(f"测试集: {len(test_data)} 样本")
#     (static_env_train, rainfall_agg_train, rainfall_seq_train, rainfall_eng_train,
#      interaction_train, y_train_processed,
#      env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler) = enhanced_preprocess_data(
#         train_data)
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, 10, 1)
#     engineered_features_train = np.hstack([
#         static_env_train, rainfall_agg_train,
#         rainfall_eng_train, interaction_train
#     ])
#     labels_train = y_train
#
#     (static_env_test, rainfall_agg_test, rainfall_seq_test, rainfall_eng_test,
#      interaction_test, y_test_processed,
#      _, _, _, _, _) = enhanced_preprocess_data(
#         test_data, env_scaler, trigger_scaler, seq_scaler,
#         interaction_scaler, rainfall_eng_scaler
#     )
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, 10, 1)
#     engineered_features_test = np.hstack([
#         static_env_test, rainfall_agg_test,
#         rainfall_eng_test, interaction_test
#     ])
#     labels_test = y_test_processed
#
#     from imblearn.over_sampling import BorderlineSMOTE
#     X_train_combined = np.hstack([rainfall_sequences_train.reshape(rainfall_sequences_train.shape[0], -1),
#                                   engineered_features_train])
#     sampler = BorderlineSMOTE(random_state=random_seed, k_neighbors=3)
#     X_train_balanced, y_train_balanced = sampler.fit_resample(X_train_combined, labels_train)
#     seq_dim = rainfall_sequences_train.shape[1] * rainfall_sequences_train.shape[2]
#     X_train_seq_balanced = X_train_balanced[:, :seq_dim].reshape(-1, 10, 1)
#     X_train_eng_balanced = X_train_balanced[:, seq_dim:]
#     if verbose:
#         print(f"平衡后训练集: {X_train_seq_balanced.shape[0]} 样本")
#     train_dataset = TensorDataset(
#         torch.tensor(X_train_seq_balanced, dtype=torch.float32),
#         torch.tensor(X_train_eng_balanced, dtype=torch.float32),
#         torch.tensor(y_train_balanced, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(engineered_features_test, dtype=torch.float32),
#         torch.tensor(labels_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#     feature_dim = engineered_features_train.shape[1]
#     model = HybridPITransformer(
#         engineered_feature_dim=feature_dim,
#         d_model=96,
#         nhead=4,
#         num_layers=1,
#         dropout=0.4
#     ).to(device)
#     if verbose:
#         print(f"混合PI-Transformer参数量: {sum(p.numel() for p in model.parameters()):,}")
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#     best_f1 = 0
#     best_metrics = {}
#     patience = 10
#     patience_counter = 0
#     for epoch in range(150):
#         model.train()
#         total_loss = 0
#         for seq_batch, eng_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             targets = targets.to(device)
#             optimizer.zero_grad()
#             logits = model(seq_batch, eng_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#             total_loss += loss.item()
#         if epoch % 5 == 0 or not verbose:
#             model.eval()
#             y_true = []
#             y_pred = []
#             y_prob = []
#             with torch.no_grad():
#                 for seq_batch, eng_batch, targets in test_loader:
#                     seq_batch = seq_batch.to(device)
#                     eng_batch = eng_batch.to(device)
#                     targets = targets.to(device)
#                     logits = model(seq_batch, eng_batch)
#                     probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                     predicted = torch.argmax(logits, dim=1).cpu().numpy()
#                     y_true.extend(targets.cpu().numpy())
#                     y_pred.extend(predicted)
#                     y_prob.extend(probabilities[:, 1])
#             f1 = f1_score(y_true, y_pred)
#             auc = roc_auc_score(y_true, y_prob)
#             precision = precision_score(y_true, y_pred)
#             recall = recall_score(y_true, y_pred)
#             accuracy = accuracy_score(y_true, y_pred)
#             current_metrics = {
#                 'f1': f1,
#                 'auc': auc,
#                 'precision': precision,
#                 'recall': recall,
#                 'accuracy': accuracy
#             }
#             if verbose and epoch % 5 == 0:
#                 _generate_pi_transformer_report(y_true, y_pred, y_prob)
#             if f1 > best_f1:
#                 best_f1 = f1
#                 best_metrics = current_metrics.copy()
#                 patience_counter = 0
#                 torch.save(model.state_dict(), f'hybrid_pi_transformer_best_{random_seed}.pth')
#                 if verbose:
#                     print(f"★ 新的最佳模型 (Epoch {epoch}): F1={best_f1:.4f}, AUC={auc:.4f}")
#             else:
#                 patience_counter += 1
#             if verbose and epoch % 15 == 0:
#                 print(f"Epoch {epoch}: Loss={total_loss / len(train_loader):.4f}, F1={f1:.4f}, AUC={auc:.4f}")
#         scheduler.step()
#         if patience_counter >= patience:
#             if verbose:
#                 print(f"\n早停触发 - 在第 {epoch} 轮停止训练")
#             break
#     print(f"\n🎯 开始阈值优化...")
#     model.load_state_dict(torch.load(f'hybrid_pi_transformer_best_{random_seed}.pth'))
#     model.eval()
#     y_true = []
#     y_prob = []
#     with torch.no_grad():
#         for seq_batch, eng_batch, targets in test_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             targets = targets.to(device)
#             logits = model(seq_batch, eng_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             y_true.extend(targets.cpu().numpy())
#             y_prob.extend(probabilities[:, 1])
#     original_f1 = best_metrics['f1']
#     best_threshold_f1 = original_f1
#     optimal_threshold = 0.5
#     for threshold in np.arange(0.25, 0.85, 0.01):
#         y_pred_threshold = (np.array(y_prob) >= threshold).astype(int)
#         current_f1 = f1_score(y_true, y_pred_threshold)
#         if current_f1 > best_threshold_f1:
#             best_threshold_f1 = current_f1
#             optimal_threshold = threshold
#     if best_threshold_f1 > original_f1:
#         if verbose:
#             print(f"✅ 阈值优化成功: {original_f1:.4f} → {best_threshold_f1:.4f} (阈值={optimal_threshold:.3f})")
#         y_pred_optimal = (np.array(y_prob) >= optimal_threshold).astype(int)
#         best_metrics.update({
#             'f1': best_threshold_f1,
#             'precision': precision_score(y_true, y_pred_optimal),
#             'recall': recall_score(y_true, y_pred_optimal),
#             'accuracy': accuracy_score(y_true, y_pred_optimal),
#             'optimal_threshold': optimal_threshold
#         })
#         test_data_optimal = pd.DataFrame({'label': y_true, 'pred': y_pred_optimal, 'prob': y_prob})
#         TP = test_data_optimal[(test_data_optimal['pred'] == 1) & (test_data_optimal['label'] == 1)].shape[0]
#         FP = test_data_optimal[(test_data_optimal['pred'] == 1) & (test_data_optimal['label'] == 0)].shape[0]
#         TN = test_data_optimal[(test_data_optimal['pred'] == 0) & (test_data_optimal['label'] == 0)].shape[0]
#         FN = test_data_optimal[(test_data_optimal['pred'] == 0) & (test_data_optimal['label'] == 1)].shape[0]
#         best_metrics.update({'TP': TP, 'FP': FP, 'TN': TN, 'FN': FN})
#         if verbose:
#             print(f"优化后指标 - 精确率: {best_metrics['precision']:.4f}, 召回率: {best_metrics['recall']:.4f}")
#             print(f"优化后混淆矩阵 - TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     else:
#         if verbose:
#             print(f"🔸 阈值优化无改进，保持原始结果")
#         best_metrics['optimal_threshold'] = 0.5
#     if verbose:
#         print(f"\n🎉 混合PI-Transformer训练完成!")
#         print(f"最终F1分数: {best_metrics['f1']:.4f}")
#         print(f"最终精确率分数: {best_metrics['precision']:.4f}")
#         print(f"最终召回率分数: {best_metrics['recall']:.4f}")
#         print(f"最终准确率分数: {best_metrics['accuracy']:.4f}")
#     # 保存训练时的特征维度
#     feature_dim = engineered_features_train.shape[1]
#     save_scalers(env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler,
#                  feature_indices=None, feature_importances=None, feature_dim=feature_dim, random_seed=random_seed)
#     return best_metrics
#
#
# if __name__ == "__main__":
#     t1 = time.time()
#     train_result = train_hybrid_pi_transformer_with_save(random_seed=42, verbose=True)
#
#     # 加载预处理工具和特征维度
#     env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler, feature_indices, _, feature_dim = load_scalers(
#         42)
#
#     # 初始化并加载模型
#     model = HybridPITransformer(
#         engineered_feature_dim=feature_dim,
#         d_model=96,
#         nhead=4,
#         num_layers=1,
#         dropout=0.4
#     ).to(device)
#     model.load_state_dict(torch.load('hybrid_pi_transformer_best_42.pth', map_location=device))
#
#     # 进行预测
#     predictions = predict(
#         model,
#         '20240122_prediction_samples.csv',
#         env_scaler, trigger_scaler, seq_scaler,
#         rainfall_eng_scaler, interaction_scaler, feature_indices, feature_dim
#     )
#
#     # 保存预测结果
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('TTT_similarities_end.csv', index=False)
#     t2 = time.time()
#     print(f'预测过程耗时: {t2 - t1:.2f}秒')
"取消样本均衡处理、补充注释等改进"
# import pandas as pd
# import time
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score
# from sklearn.preprocessing import StandardScaler
# import numpy as np
# import math
# import warnings
# import pickle
# import os
#
# warnings.filterwarnings('ignore')
#
# # 检查GPU可用性
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
# # 加载数据
# def load_data(file_path):
#     """
#     加载数据文件
#     """
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     """
#     生成PI-Transformer的详细性能报告
#     """
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#
#     print(f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
# class HybridPITransformer(nn.Module):
#     """
#     混合PI-Transformer：结合端到端时序学习和特征工程的优势
#     """
#
#     def __init__(self, engineered_feature_dim, d_model=96, nhead=4, num_layers=1, dropout=0.5):  # 增大Dropout比例
#         super(HybridPITransformer, self).__init__()
#         self.pos_encoding = PositionalEncoding(d_model, max_len=10)
#         self.temporal_projection = nn.Linear(1, d_model)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=d_model,
#             dropout=dropout,
#             activation='gelu',
#             batch_first=True,
#             norm_first=True
#         )
#         self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#         self.temporal_compressor = nn.Sequential(
#             nn.Linear(d_model, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Dropout(dropout * 0.8)
#         )
#         self.feature_branch = nn.Sequential(
#             nn.Linear(engineered_feature_dim, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(d_model, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Dropout(dropout * 0.7)
#         )
#         self.cross_attention = nn.MultiheadAttention(
#             embed_dim=d_model // 2, num_heads=2, dropout=dropout, batch_first=True
#         )
#         self.branch_weight_predictor = nn.Sequential(
#             nn.Linear(d_model, 16),
#             nn.GELU(),
#             nn.Linear(16, 2),
#             nn.Softmax(dim=1)
#         )
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model // 2, 16),
#             nn.LayerNorm(16),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(16, 2)
#         )
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, rainfall_sequence, engineered_features):
#         batch_size = rainfall_sequence.size(0)
#         temporal_embedded = self.temporal_projection(rainfall_sequence)
#         temporal_embedded = self.pos_encoding(temporal_embedded)
#         temporal_encoded = self.temporal_transformer(temporal_embedded)
#         temporal_pooled = torch.mean(temporal_encoded, dim=1)
#         temporal_features = self.temporal_compressor(temporal_pooled)
#         engineered_features_processed = self.feature_branch(engineered_features)
#         # Ensure engineered_features_processed is 3-D
#         if len(engineered_features_processed.shape) != 3:
#             engineered_features_processed = engineered_features_processed.unsqueeze(1)
#         temporal_enhanced, _ = self.cross_attention(
#             temporal_features.unsqueeze(1),
#             engineered_features_processed,
#             engineered_features_processed
#         )
#         temporal_enhanced = temporal_enhanced.squeeze(1)
#         combined_for_weight = torch.cat([temporal_enhanced, engineered_features_processed.squeeze(1)], dim=1)
#         branch_weights = self.branch_weight_predictor(combined_for_weight)
#         weighted_temporal = temporal_enhanced * branch_weights[:, 0:1]
#         weighted_engineered = engineered_features_processed.squeeze(1) * branch_weights[:, 1:2]
#         fused_features = weighted_temporal + weighted_engineered
#         logits = self.classifier(fused_features)
#         # 保存中间变量
#         self.saved_temporal_enhanced = temporal_enhanced
#         self.saved_branch_weights = branch_weights
#         self.saved_engineered_features_processed = engineered_features_processed
#         return logits
#
# class PositionalEncoding(nn.Module):
#     """位置编码"""
#
#     def __init__(self, d_model, max_len=10):
#         super(PositionalEncoding, self).__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len).unsqueeze(1).float()
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         return x + self.pe[:, :x.size(1)]
#
# def engineer_rainfall_features(rainfall_seq):
#     """
#     工程化降雨特征
#     """
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#     n_samples = rainfall_seq.shape[0]
#     rainfall_sum = np.sum(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_mean = np.mean(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_std = np.std(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_max = np.max(rainfall_seq, axis=1).reshape(-1, 1)
#     decay_weights = np.array([0.9 ** i for i in range(10)])
#     weighted_rainfall = np.sum(rainfall_seq * decay_weights, axis=1).reshape(-1, 1)
#     continuous_days = []
#     for i in range(n_samples):
#         seq = rainfall_seq[i]
#         continuous = 0
#         max_continuous = 0
#         for rain in seq:
#             if rain > 0.1:
#                 continuous += 1
#                 max_continuous = max(max_continuous, continuous)
#             else:
#                 continuous = 0
#         continuous_days.append(max_continuous)
#     continuous_days = np.array(continuous_days).reshape(-1, 1)
#     if rainfall_seq.shape[1] > 1:
#         rainfall_diff = np.diff(rainfall_seq, axis=1)
#         max_increase = np.max(rainfall_diff, axis=1).reshape(-1, 1)
#         max_decrease = np.min(rainfall_diff, axis=1).reshape(-1, 1)
#     else:
#         max_increase = np.zeros((n_samples, 1))
#         max_decrease = np.zeros((n_samples, 1))
#     peak_positions = []
#     for i in range(n_samples):
#         seq = rainfall_seq[i]
#         if np.max(seq) > 0:
#             peak_pos = np.argmax(seq) / max(len(seq) - 1, 1)
#         else:
#             peak_pos = 0.5
#         peak_positions.append(peak_pos)
#     peak_positions = np.array(peak_positions).reshape(-1, 1)
#     mid_point = rainfall_seq.shape[1] // 2
#     early_rain = np.sum(rainfall_seq[:, :mid_point], axis=1)
#     late_rain = np.sum(rainfall_seq[:, mid_point:], axis=1)
#     rain_ratio = np.where(late_rain > 0, early_rain / (late_rain + 1e-8), early_rain).reshape(-1, 1)
#     features_list = [rainfall_sum, rainfall_mean, rainfall_std, rainfall_max,
#                      weighted_rainfall, continuous_days, max_increase, max_decrease,
#                      peak_positions, rain_ratio]
#     for i, feat in enumerate(features_list):
#         feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
#         features_list[i] = feat
#     engineered_features = np.hstack(features_list)
#     return engineered_features
#
# def engineer_interaction_features(static_env, rainfall_agg, rainfall_seq):
#     """
#     工程化交互特征
#     """
#     static_env = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg = np.nan_to_num(rainfall_agg, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#     n_samples = static_env.shape[0]
#     interactions = []
#     if static_env.shape[1] >= 13:
#         slope = static_env[:, 12]
#     else:
#         slope = static_env[:, -1]
#     if static_env.shape[1] >= 21:
#         elevation = static_env[:, 20]
#     else:
#         elevation = static_env[:, min(20, static_env.shape[1] - 1)]
#     if static_env.shape[1] >= 11:
#         soil_type = static_env[:, 10]
#     else:
#         soil_type = static_env[:, min(10, static_env.shape[1] - 1)]
#     total_rainfall = np.sum(rainfall_seq, axis=1)
#     max_rainfall = np.max(rainfall_seq, axis=1)
#     if rainfall_agg.shape[1] >= 1:
#         max_hourly_rain = rainfall_agg[:, 0]
#     else:
#         max_hourly_rain = max_rainfall
#     slope_rain_interaction = slope * total_rainfall
#     interactions.append(slope_rain_interaction.reshape(-1, 1))
#     elevation_rain_interaction = elevation * total_rainfall
#     interactions.append(elevation_rain_interaction.reshape(-1, 1))
#     soil_rain_interaction = soil_type * max_rainfall
#     interactions.append(soil_rain_interaction.reshape(-1, 1))
#     terrain_complexity = slope * elevation / (np.max(slope * elevation) + 1e-8)
#     interactions.append(terrain_complexity.reshape(-1, 1))
#     comprehensive_risk = terrain_complexity * total_rainfall * max_hourly_rain
#     interactions.append(comprehensive_risk.reshape(-1, 1))
#     for i, feat in enumerate(interactions):
#         feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
#         interactions[i] = feat
#     interaction_features = np.hstack(interactions)
#     return interaction_features
#
# def enhanced_preprocess_data(data, env_scaler=None, trigger_scaler=None, seq_scaler=None,
#                              interaction_scaler=None, rainfall_eng_scaler=None):
#     """
#     增强型数据预处理函数
#     """
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 19].values
#     rainfall_agg_features = data.iloc[:, 4 + 19:4 + 19 + 4].values
#     rainfall_seq_features = data.iloc[:, 4 + 19 + 4: 4 + 19 + 4 + 10].values
#     print(f"原始特征维度:")
#     print(f"静态环境特征: {static_env_features.shape}")
#     print(f"降雨聚合特征: {rainfall_agg_features.shape}")
#     print(f"历史降雨序列: {rainfall_seq_features.shape}")
#     print("开始特征工程...")
#     rainfall_engineered = engineer_rainfall_features(rainfall_seq_features)
#     print(f"工程化降雨特征: {rainfall_engineered.shape}")
#     interaction_features = engineer_interaction_features(static_env_features, rainfall_agg_features,
#                                                          rainfall_seq_features)
#     print(f"交互特征: {interaction_features.shape}")
#     static_env_features = pd.DataFrame(static_env_features).fillna(pd.DataFrame(static_env_features).mean()).values
#     rainfall_agg_features = pd.DataFrame(rainfall_agg_features).fillna(
#         pd.DataFrame(rainfall_agg_features).mean()).values
#     rainfall_seq_features = pd.DataFrame(rainfall_seq_features).fillna(
#         pd.DataFrame(rainfall_seq_features).mean()).values
#     print("开始标准化...")
#     if env_scaler is None:
#         env_scaler = StandardScaler()
#         static_env_scaled = env_scaler.fit_transform(static_env_features)
#         print("  静态环境特征: 训练新的scaler")
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         print("  静态环境特征: 使用已有scaler")
#     if trigger_scaler is None:
#         trigger_scaler = StandardScaler()
#         rainfall_agg_scaled = trigger_scaler.fit_transform(rainfall_agg_features)
#         print("  降雨聚合特征: 训练新的scaler")
#     else:
#         rainfall_agg_scaled = trigger_scaler.transform(rainfall_agg_features)
#         print("  降雨聚合特征: 使用已有scaler")
#     if seq_scaler is None:
#         seq_scaler = StandardScaler()
#         rainfall_seq_scaled = seq_scaler.fit_transform(rainfall_seq_features)
#         print("  降雨序列特征: 训练新的scaler")
#     else:
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#         print("  降雨序列特征: 使用已有scaler")
#     if rainfall_eng_scaler is None:
#         rainfall_eng_scaler = StandardScaler()
#         rainfall_engineered_scaled = rainfall_eng_scaler.fit_transform(rainfall_engineered)
#         print(f"  工程化降雨特征: 训练新的scaler, 输入维度={rainfall_engineered.shape}")
#     else:
#         print(
#             f"  工程化降雨特征: 使用已有scaler, 期望维度={rainfall_eng_scaler.n_features_in_}, 实际维度={rainfall_engineered.shape[1]}")
#         if rainfall_engineered.shape[1] != rainfall_eng_scaler.n_features_in_:
#             print(f"  ❌ 维度不匹配! 重新训练scaler...")
#             rainfall_eng_scaler = StandardScaler()
#             rainfall_engineered_scaled = rainfall_eng_scaler.fit_transform(rainfall_engineered)
#         else:
#             rainfall_engineered_scaled = rainfall_eng_scaler.transform(rainfall_engineered)
#     if interaction_scaler is None:
#         interaction_scaler = StandardScaler()
#         interaction_scaled = interaction_scaler.fit_transform(interaction_features)
#         print(f"  交互特征: 训练新的scaler, 输入维度={interaction_features.shape}")
#     else:
#         print(
#             f"  交互特征: 使用已有scaler, 期望维度={interaction_scaler.n_features_in_}, 实际维度={interaction_features.shape[1]}")
#         if interaction_features.shape[1] != interaction_scaler.n_features_in_:
#             print(f"  ❌ 维度不匹配! 重新训练scaler...")
#             interaction_scaler = StandardScaler()
#             interaction_scaled = interaction_scaler.fit_transform(interaction_features)
#         else:
#             interaction_scaled = interaction_scaler.transform(interaction_features)
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg_scaled = np.nan_to_num(rainfall_agg_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_engineered_scaled = np.nan_to_num(rainfall_engineered_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     interaction_scaled = np.nan_to_num(interaction_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     print(f"最终标准化特征维度:")
#     print(f"静态环境: {static_env_scaled.shape}")
#     print(f"降雨聚合: {rainfall_agg_scaled.shape}")
#     print(f"降雨序列: {rainfall_seq_scaled.shape}")
#     print(f"工程化降雨: {rainfall_engineered_scaled.shape}")
#     print(f"交互特征: {interaction_scaled.shape}")
#     return (static_env_scaled, rainfall_agg_scaled, rainfall_seq_scaled,
#             rainfall_engineered_scaled, interaction_scaled, y,
#             env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler)
#
# def save_scalers(env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler,
#                  feature_indices, feature_importances, feature_dim, random_seed=42):
#     """
#     保存标准化器和其他特征信息
#     """
#     scalers = {
#         'env_scaler': env_scaler,
#         'trigger_scaler': trigger_scaler,
#         'seq_scaler': seq_scaler,
#         'rainfall_eng_scaler': rainfall_eng_scaler,
#         'interaction_scaler': interaction_scaler,
#         'feature_indices': feature_indices,
#         'feature_importances': feature_importances,
#         'feature_dim': feature_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers, feature indices and importances saved to {scaler_path}")
#
# def load_scalers(random_seed=42):
#     """
#     加载标准化器和其他特征信息
#     """
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers, feature indices and importances loaded from {scaler_path}")
#     return (scalers['env_scaler'], scalers['trigger_scaler'], scalers['seq_scaler'],
#             scalers['rainfall_eng_scaler'], scalers['interaction_scaler'],
#             scalers['feature_indices'], scalers['feature_importances'], scalers['feature_dim'])
#
# def predict(model, file_path, env_scaler, trigger_scaler, seq_scaler,
#             rainfall_eng_scaler, interaction_scaler, feature_indices, feature_dim):
#     """
#     预测函数
#     """
#     data = load_data(file_path)
#     data_with_dummy_label = data.copy()
#     data_with_dummy_label.insert(0, 'dummy_label', 0)
#     (static_env_test, rainfall_agg_test, rainfall_seq_test, rainfall_eng_test,
#      interaction_test, _, _, _, _, _, _) = enhanced_preprocess_data(
#         data_with_dummy_label,
#         env_scaler, trigger_scaler, seq_scaler,
#         interaction_scaler, rainfall_eng_scaler
#     )
#     engineered_features_test = np.hstack([
#         static_env_test, rainfall_agg_test,
#         rainfall_eng_test, interaction_test
#     ])
#     # 确保特征维度与训练时一致
#     if engineered_features_test.shape[1] != feature_dim:
#         raise ValueError(f"特征维度不匹配! 训练时维度: {feature_dim}, 当前维度: {engineered_features_test.shape[1]}")
#     selected_engineered_features_test = engineered_features_test[:, feature_indices]
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, 10, 1)
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(selected_engineered_features_test, dtype=torch.float32)
#     )
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#     model.eval()
#     risk_probabilities = []
#     temporal_enhanced_list = []
#     branch_weights_list = []
#     engineered_features_processed_list = []
#     with torch.no_grad():
#         for seq_batch, eng_batch in test_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             logits = model(seq_batch, eng_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#             # 保存中间变量
#             temporal_enhanced_list.append(model.saved_temporal_enhanced.cpu().numpy())
#             branch_weights_list.append(model.saved_branch_weights.cpu().numpy())
#             engineered_features_processed_list.append(model.saved_engineered_features_processed.cpu().numpy())
#     return np.array(risk_probabilities)
#
# def train_hybrid_pi_transformer_with_save(random_seed=42, verbose=True):
#     """
#     训练混合PI-Transformer模型并保存所有必要组件
#     """
#     print(f"🚀 开始混合PI-Transformer训练并保存所有必要组件... (种子: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     # 分别处理正负样本集，按照要求的方式划分训练集和测试集
#     pos_train_count = int(len(pos_data) * 0.8)
#     neg_train_count = int(len(neg_data) * 0.8)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"训练集: {len(train_data)} 样本")
#         print(f"测试集: {len(test_data)} 样本")
#     (static_env_train, rainfall_agg_train, rainfall_seq_train, rainfall_eng_train,
#      interaction_train, y_train_processed,
#      env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler) = enhanced_preprocess_data(
#         train_data)
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, 10, 1)
#     engineered_features_train = np.hstack([
#         static_env_train, rainfall_agg_train,
#         rainfall_eng_train, interaction_train
#     ])
#     labels_train = y_train
#
#     (static_env_test, rainfall_agg_test, rainfall_seq_test, rainfall_eng_test,
#      interaction_test, y_test_processed,
#      _, _, _, _, _) = enhanced_preprocess_data(
#         test_data, env_scaler, trigger_scaler, seq_scaler,
#         interaction_scaler, rainfall_eng_scaler
#     )
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, 10, 1)
#     engineered_features_test = np.hstack([
#         static_env_test, rainfall_agg_test,
#         rainfall_eng_test, interaction_test
#     ])
#     labels_test = y_test_processed
#
#     # 删除过采样代码
#     # from imblearn.over_sampling import BorderlineSMOTE
#     # X_train_combined = np.hstack([rainfall_sequences_train.reshape(rainfall_sequences_train.shape[0], -1),
#     #                               engineered_features_train])
#     # sampler = BorderlineSMOTE(random_state=random_seed, k_neighbors=3)
#     # X_train_balanced, y_train_balanced = sampler.fit_resample(X_train_combined, labels_train)
#     # seq_dim = rainfall_sequences_train.shape[1] * rainfall_sequences_train.shape[2]
#     # X_train_seq_balanced = X_train_balanced[:, :seq_dim].reshape(-1, 10, 1)
#     # X_train_eng_balanced = X_train_balanced[:, seq_dim:]
#     # if verbose:
#     #     print(f"平衡后训练集: {X_train_seq_balanced.shape[0]} 样本")
#     # train_dataset = TensorDataset(
#     #     torch.tensor(X_train_seq_balanced, dtype=torch.float32),
#     #     torch.tensor(X_train_eng_balanced, dtype=torch.float32),
#     #     torch.tensor(y_train_balanced, dtype=torch.long)
#     # )
#
#     # 使用原始训练数据
#     train_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_train, dtype=torch.float32),
#         torch.tensor(engineered_features_train, dtype=torch.float32),
#         torch.tensor(labels_train, dtype=torch.long)
#     )
#
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(engineered_features_test, dtype=torch.float32),
#         torch.tensor(labels_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#     feature_dim = engineered_features_train.shape[1]
#     model = HybridPITransformer(
#         engineered_feature_dim=feature_dim,
#         d_model=96,
#         nhead=4,
#         num_layers=1,
#         dropout=0.5  # 增大Dropout比例
#     ).to(device)
#     if verbose:
#         print(f"混合PI-Transformer参数量: {sum(p.numel() for p in model.parameters()):,}")
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#     best_f1 = 0
#     best_metrics = {}
#     patience = 10
#     patience_counter = 0
#     for epoch in range(150):
#         model.train()
#         total_loss = 0
#         for seq_batch, eng_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             targets = targets.to(device)
#             optimizer.zero_grad()
#             logits = model(seq_batch, eng_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#             total_loss += loss.item()
#         if epoch % 5 == 0 or not verbose:
#             model.eval()
#             y_true = []
#             y_pred = []
#             y_prob = []
#             with torch.no_grad():
#                 for seq_batch, eng_batch, targets in test_loader:
#                     seq_batch = seq_batch.to(device)
#                     eng_batch = eng_batch.to(device)
#                     targets = targets.to(device)
#                     logits = model(seq_batch, eng_batch)
#                     probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                     predicted = torch.argmax(logits, dim=1).cpu().numpy()
#                     y_true.extend(targets.cpu().numpy())
#                     y_pred.extend(predicted)
#                     y_prob.extend(probabilities[:, 1])
#             f1 = f1_score(y_true, y_pred)
#             auc = roc_auc_score(y_true, y_prob)
#             precision = precision_score(y_true, y_pred)
#             recall = recall_score(y_true, y_pred)
#             accuracy = accuracy_score(y_true, y_pred)
#             current_metrics = {
#                 'f1': f1,
#                 'auc': auc,
#                 'precision': precision,
#                 'recall': recall,
#                 'accuracy': accuracy
#             }
#             if verbose and epoch % 5 == 0:
#                 _generate_pi_transformer_report(y_true, y_pred, y_prob)
#             if f1 > best_f1:
#                 best_f1 = f1
#                 best_metrics = current_metrics.copy()
#                 patience_counter = 0
#                 torch.save(model.state_dict(), f'hybrid_pi_transformer_best_{random_seed}.pth')
#                 if verbose:
#                     print(f"★ 新的最佳模型 (Epoch {epoch}): F1={best_f1:.4f}, AUC={auc:.4f}")
#             else:
#                 patience_counter += 1
#             if verbose and epoch % 15 == 0:
#                 print(f"Epoch {epoch}: Loss={total_loss / len(train_loader):.4f}, F1={f1:.4f}, AUC={auc:.4f}")
#         scheduler.step()
#         if patience_counter >= patience:
#             if verbose:
#                 print(f"\n早停触发 - 在第 {epoch} 轮停止训练")
#             break
#     print(f"\n🎯 开始阈值优化...")
#     model.load_state_dict(torch.load(f'hybrid_pi_transformer_best_{random_seed}.pth'))
#     model.eval()
#     y_true = []
#     y_prob = []
#     with torch.no_grad():
#         for seq_batch, eng_batch, targets in test_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             targets = targets.to(device)
#             logits = model(seq_batch, eng_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             y_true.extend(targets.cpu().numpy())
#             y_prob.extend(probabilities[:, 1])
#     original_f1 = best_metrics['f1']
#     best_threshold_f1 = original_f1
#     optimal_threshold = 0.5
#     for threshold in np.arange(0.25, 0.85, 0.01):
#         y_pred_threshold = (np.array(y_prob) >= threshold).astype(int)
#         current_f1 = f1_score(y_true, y_pred_threshold)
#         if current_f1 > best_threshold_f1:
#             best_threshold_f1 = current_f1
#             optimal_threshold = threshold
#     if best_threshold_f1 > original_f1:
#         if verbose:
#             print(f"✅ 阈值优化成功: {original_f1:.4f} → {best_threshold_f1:.4f} (阈值={optimal_threshold:.3f})")
#         y_pred_optimal = (np.array(y_prob) >= optimal_threshold).astype(int)
#         best_metrics.update({
#             'f1': best_threshold_f1,
#             'precision': precision_score(y_true, y_pred_optimal),
#             'recall': recall_score(y_true, y_pred_optimal),
#             'accuracy': accuracy_score(y_true, y_pred_optimal),
#             'optimal_threshold': optimal_threshold
#         })
#         test_data_optimal = pd.DataFrame({'label': y_true, 'pred': y_pred_optimal, 'prob': y_prob})
#         TP = test_data_optimal[(test_data_optimal['pred'] == 1) & (test_data_optimal['label'] == 1)].shape[0]
#         FP = test_data_optimal[(test_data_optimal['pred'] == 1) & (test_data_optimal['label'] == 0)].shape[0]
#         TN = test_data_optimal[(test_data_optimal['pred'] == 0) & (test_data_optimal['label'] == 0)].shape[0]
#         FN = test_data_optimal[(test_data_optimal['pred'] == 0) & (test_data_optimal['label'] == 1)].shape[0]
#         best_metrics.update({'TP': TP, 'FP': FP, 'TN': TN, 'FN': FN})
#         if verbose:
#             print(f"优化后指标 - 精确率: {best_metrics['precision']:.4f}, 召回率: {best_metrics['recall']:.4f}")
#             print(f"优化后混淆矩阵 - TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     else:
#         if verbose:
#             print(f"🔸 阈值优化无改进，保持原始结果")
#         best_metrics['optimal_threshold'] = 0.5
#     if verbose:
#         print(f"\n🎉 混合PI-Transformer训练完成!")
#         print(f"最终F1分数: {best_metrics['f1']:.4f}")
#         print(f"最终精确率分数: {best_metrics['precision']:.4f}")
#         print(f"最终召回率分数: {best_metrics['recall']:.4f}")
#         print(f"最终准确率分数: {best_metrics['accuracy']:.4f}")
#     # 保存训练时的特征维度
#     feature_dim = engineered_features_train.shape[1]
#     save_scalers(env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler,
#                  feature_indices=None, feature_importances=None, feature_dim=feature_dim, random_seed=random_seed)
#     return best_metrics
#
# if __name__ == "__main__":
#     t1 = time.time()
#     train_result = train_hybrid_pi_transformer_with_save(random_seed=42, verbose=True)
#
#     # 加载预处理工具和特征维度
#     env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler, feature_indices, _, feature_dim = load_scalers(
#         42)
#
#     # 初始化并加载模型
#     model = HybridPITransformer(
#         engineered_feature_dim=feature_dim,
#         d_model=96,
#         nhead=4,
#         num_layers=1,
#         dropout=0.5  # 增大Dropout比例
#     ).to(device)
#     model.load_state_dict(torch.load('hybrid_pi_transformer_best_42.pth', map_location=device))
#
#     # 进行预测
#     predictions = predict(
#         model,
#         '20240122_prediction_samples.csv',
#         env_scaler, trigger_scaler, seq_scaler,
#         rainfall_eng_scaler, interaction_scaler, feature_indices, feature_dim
#     )
#
#     # 保存预测结果
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('TTT_similarities_end.csv', index=False)
#     t2 = time.time()
#     print(f'预测过程耗时: {t2 - t1:.2f}秒')
"去掉阈值优化部分，缺失值填充为0"
# import pandas as pd
# import time
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score
# from sklearn.preprocessing import StandardScaler
# import numpy as np
# from torch.optim.lr_scheduler import StepLR
# import math
# import warnings
# import pickle
# import os
#
# warnings.filterwarnings('ignore')
#
# # 检查GPU可用性
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
# # 加载数据
# def load_data(file_path):
#     """
#     加载数据文件
#     """
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     """
#     生成PI-Transformer的详细性能报告
#     """
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#
#     print(f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
# class HybridPITransformer(nn.Module):
#     """
#     混合PI-Transformer：结合端到端时序学习和特征工程的优势
#     """
#
#     def __init__(self, engineered_feature_dim, d_model=96, nhead=4, num_layers=1, dropout=0.5):  # 增大Dropout比例
#         super(HybridPITransformer, self).__init__()
#         self.pos_encoding = PositionalEncoding(d_model, max_len=10)
#         self.temporal_projection = nn.Linear(1, d_model)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=d_model,
#             dropout=dropout,
#             activation='gelu',
#             batch_first=True,
#             norm_first=True
#         )
#         self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#         self.temporal_compressor = nn.Sequential(
#             nn.Linear(d_model, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Dropout(dropout * 0.8)
#         )
#         self.feature_branch = nn.Sequential(
#             nn.Linear(engineered_feature_dim, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(d_model, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Dropout(dropout * 0.7)
#         )
#         self.cross_attention = nn.MultiheadAttention(
#             embed_dim=d_model // 2, num_heads=2, dropout=dropout, batch_first=True
#         )
#         self.branch_weight_predictor = nn.Sequential(
#             nn.Linear(d_model, 16),
#             nn.GELU(),
#             nn.Linear(16, 2),
#             nn.Softmax(dim=1)
#         )
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model // 2, 16),
#             nn.LayerNorm(16),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(16, 2)
#         )
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, rainfall_sequence, engineered_features):
#         batch_size = rainfall_sequence.size(0)
#         temporal_embedded = self.temporal_projection(rainfall_sequence)
#         temporal_embedded = self.pos_encoding(temporal_embedded)
#         temporal_encoded = self.temporal_transformer(temporal_embedded)
#         temporal_pooled = torch.mean(temporal_encoded, dim=1)
#         temporal_features = self.temporal_compressor(temporal_pooled)
#         engineered_features_processed = self.feature_branch(engineered_features)
#         # Ensure engineered_features_processed is 3-D
#         if len(engineered_features_processed.shape) != 3:
#             engineered_features_processed = engineered_features_processed.unsqueeze(1)
#         temporal_enhanced, _ = self.cross_attention(
#             temporal_features.unsqueeze(1),
#             engineered_features_processed,
#             engineered_features_processed
#         )
#         temporal_enhanced = temporal_enhanced.squeeze(1)
#         combined_for_weight = torch.cat([temporal_enhanced, engineered_features_processed.squeeze(1)], dim=1)
#         branch_weights = self.branch_weight_predictor(combined_for_weight)
#         # print(branch_weights)
#         weighted_temporal = temporal_enhanced * branch_weights[:, 0:1]
#         weighted_engineered = engineered_features_processed.squeeze(1) * branch_weights[:, 1:2]
#         fused_features = weighted_temporal + weighted_engineered
#         logits = self.classifier(fused_features)
#         # 保存中间变量
#         self.saved_temporal_enhanced = temporal_enhanced
#         self.saved_branch_weights = branch_weights
#         self.saved_engineered_features_processed = engineered_features_processed
#         branch_info = {
#             'temporal_features': temporal_enhanced,
#             'engineered_features': engineered_features_processed,
#             'branch_weights': branch_weights.mean(dim=0),
#             'fusion_features': fused_features
#         }
#         return logits
#
# class PositionalEncoding(nn.Module):
#     """位置编码"""
#
#     def __init__(self, d_model, max_len=10):
#         super(PositionalEncoding, self).__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len).unsqueeze(1).float()
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         return x + self.pe[:, :x.size(1)]
#
# def engineer_rainfall_features(rainfall_seq):
#     """
#     工程化降雨特征
#     """
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#     n_samples = rainfall_seq.shape[0]
#     rainfall_sum = np.sum(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_mean = np.mean(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_std = np.std(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_max = np.max(rainfall_seq, axis=1).reshape(-1, 1)
#     decay_weights = np.array([0.9 ** i for i in range(10)])
#     weighted_rainfall = np.sum(rainfall_seq * decay_weights, axis=1).reshape(-1, 1)
#     continuous_days = []
#     for i in range(n_samples):
#         seq = rainfall_seq[i]
#         continuous = 0
#         max_continuous = 0
#         for rain in seq:
#             if rain > 0.1:
#                 continuous += 1
#                 max_continuous = max(max_continuous, continuous)
#             else:
#                 continuous = 0
#         continuous_days.append(max_continuous)
#     continuous_days = np.array(continuous_days).reshape(-1, 1)
#     if rainfall_seq.shape[1] > 1:
#         rainfall_diff = np.diff(rainfall_seq, axis=1)
#         max_increase = np.max(rainfall_diff, axis=1).reshape(-1, 1)
#         max_decrease = np.min(rainfall_diff, axis=1).reshape(-1, 1)
#     else:
#         max_increase = np.zeros((n_samples, 1))
#         max_decrease = np.zeros((n_samples, 1))
#     peak_positions = []
#     for i in range(n_samples):
#         seq = rainfall_seq[i]
#         if np.max(seq) > 0:
#             peak_pos = np.argmax(seq) / max(len(seq) - 1, 1)
#         else:
#             peak_pos = 0.5
#         peak_positions.append(peak_pos)
#     peak_positions = np.array(peak_positions).reshape(-1, 1)
#     mid_point = rainfall_seq.shape[1] // 2
#     early_rain = np.sum(rainfall_seq[:, :mid_point], axis=1)
#     late_rain = np.sum(rainfall_seq[:, mid_point:], axis=1)
#     rain_ratio = np.where(late_rain > 0, early_rain / (late_rain + 1e-8), early_rain).reshape(-1, 1)
#     features_list = [rainfall_sum, rainfall_mean, rainfall_std, rainfall_max,
#                      weighted_rainfall, continuous_days, max_increase, max_decrease,
#                      peak_positions, rain_ratio]
#     for i, feat in enumerate(features_list):
#         feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
#         features_list[i] = feat
#     engineered_features = np.hstack(features_list)
#     return engineered_features
#
# def engineer_interaction_features(static_env, rainfall_agg, rainfall_seq):
#     """
#     工程化交互特征
#     """
#     static_env = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg = np.nan_to_num(rainfall_agg, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#     n_samples = static_env.shape[0]
#     interactions = []
#     if static_env.shape[1] >= 13:
#         slope = static_env[:, 12]
#     else:
#         slope = static_env[:, -1]
#     if static_env.shape[1] >= 21:
#         elevation = static_env[:, 20]
#     else:
#         elevation = static_env[:, min(20, static_env.shape[1] - 1)]
#     if static_env.shape[1] >= 11:
#         soil_type = static_env[:, 10]
#     else:
#         soil_type = static_env[:, min(10, static_env.shape[1] - 1)]
#     total_rainfall = np.sum(rainfall_seq, axis=1)
#     max_rainfall = np.max(rainfall_seq, axis=1)
#     if rainfall_agg.shape[1] >= 1:
#         max_hourly_rain = rainfall_agg[:, 0]
#     else:
#         max_hourly_rain = max_rainfall
#     slope_rain_interaction = slope * total_rainfall
#     interactions.append(slope_rain_interaction.reshape(-1, 1))
#     elevation_rain_interaction = elevation * total_rainfall
#     interactions.append(elevation_rain_interaction.reshape(-1, 1))
#     soil_rain_interaction = soil_type * max_rainfall
#     interactions.append(soil_rain_interaction.reshape(-1, 1))
#     terrain_complexity = slope * elevation / (np.max(slope * elevation) + 1e-8)
#     interactions.append(terrain_complexity.reshape(-1, 1))
#     comprehensive_risk = terrain_complexity * total_rainfall * max_hourly_rain
#     interactions.append(comprehensive_risk.reshape(-1, 1))
#     for i, feat in enumerate(interactions):
#         feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
#         interactions[i] = feat
#     interaction_features = np.hstack(interactions)
#     return interaction_features
#
# def enhanced_preprocess_data(data, env_scaler=None, trigger_scaler=None, seq_scaler=None,
#                              interaction_scaler=None, rainfall_eng_scaler=None):
#     """
#     增强型数据预处理函数
#     """
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 19].values
#     rainfall_agg_features = data.iloc[:, 4 + 19:4 + 19 + 4].values
#     rainfall_seq_features = data.iloc[:, 4 + 19 + 4: 4 + 19 + 4 + 10].values
#     print(f"原始特征维度:")
#     print(f"静态环境特征: {static_env_features.shape}")
#     print(f"降雨聚合特征: {rainfall_agg_features.shape}")
#     print(f"历史降雨序列: {rainfall_seq_features.shape}")
#     print("开始特征工程...")
#     rainfall_engineered = engineer_rainfall_features(rainfall_seq_features)
#     print(f"工程化降雨特征: {rainfall_engineered.shape}")
#     interaction_features = engineer_interaction_features(static_env_features, rainfall_agg_features,
#                                                          rainfall_seq_features)
#     print(f"交互特征: {interaction_features.shape}")
#     # 填充缺失值为0
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg_features = np.nan_to_num(rainfall_agg_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#     print("开始标准化...")
#     if env_scaler is None:
#         env_scaler = StandardScaler()
#         static_env_scaled = env_scaler.fit_transform(static_env_features)
#         print("  静态环境特征: 训练新的scaler")
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         print("  静态环境特征: 使用已有scaler")
#     if trigger_scaler is None:
#         trigger_scaler = StandardScaler()
#         rainfall_agg_scaled = trigger_scaler.fit_transform(rainfall_agg_features)
#         print("  降雨聚合特征: 训练新的scaler")
#     else:
#         rainfall_agg_scaled = trigger_scaler.transform(rainfall_agg_features)
#         print("  降雨聚合特征: 使用已有scaler")
#     if seq_scaler is None:
#         seq_scaler = StandardScaler()
#         rainfall_seq_scaled = seq_scaler.fit_transform(rainfall_seq_features)
#         print("  降雨序列特征: 训练新的scaler")
#     else:
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#         print("  降雨序列特征: 使用已有scaler")
#     if rainfall_eng_scaler is None:
#         rainfall_eng_scaler = StandardScaler()
#         rainfall_engineered_scaled = rainfall_eng_scaler.fit_transform(rainfall_engineered)
#         print(f"  工程化降雨特征: 训练新的scaler, 输入维度={rainfall_engineered.shape}")
#     else:
#         print(
#             f"  工程化降雨特征: 使用已有scaler, 期望维度={rainfall_eng_scaler.n_features_in_}, 实际维度={rainfall_engineered.shape[1]}")
#         if rainfall_engineered.shape[1] != rainfall_eng_scaler.n_features_in_:
#             print(f"  ❌ 维度不匹配! 重新训练scaler...")
#             rainfall_eng_scaler = StandardScaler()
#             rainfall_engineered_scaled = rainfall_eng_scaler.fit_transform(rainfall_engineered)
#         else:
#             rainfall_engineered_scaled = rainfall_eng_scaler.transform(rainfall_engineered)
#     if interaction_scaler is None:
#         interaction_scaler = StandardScaler()
#         interaction_scaled = interaction_scaler.fit_transform(interaction_features)
#         print(f"  交互特征: 训练新的scaler, 输入维度={interaction_features.shape}")
#     else:
#         print(
#             f"  交互特征: 使用已有scaler, 期望维度={interaction_scaler.n_features_in_}, 实际维度={interaction_features.shape[1]}")
#         if interaction_features.shape[1] != interaction_scaler.n_features_in_:
#             print(f"  ❌ 维度不匹配! 重新训练scaler...")
#             interaction_scaler = StandardScaler()
#             interaction_scaled = interaction_scaler.fit_transform(interaction_features)
#         else:
#             interaction_scaled = interaction_scaler.transform(interaction_features)
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg_scaled = np.nan_to_num(rainfall_agg_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_engineered_scaled = np.nan_to_num(rainfall_engineered_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     interaction_scaled = np.nan_to_num(interaction_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     print(f"最终标准化特征维度:")
#     print(f"静态环境: {static_env_scaled.shape}")
#     print(f"降雨聚合: {rainfall_agg_scaled.shape}")
#     print(f"降雨序列: {rainfall_seq_scaled.shape}")
#     print(f"工程化降雨: {rainfall_engineered_scaled.shape}")
#     print(f"交互特征: {interaction_scaled.shape}")
#     return (static_env_scaled, rainfall_agg_scaled, rainfall_seq_scaled,
#             rainfall_engineered_scaled, interaction_scaled, y,
#             env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler)
#
# def save_scalers(env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler,
#                  feature_indices, feature_importances, feature_dim, random_seed=42):
#     """
#     保存标准化器和其他特征信息
#     """
#     scalers = {
#         'env_scaler': env_scaler,
#         'trigger_scaler': trigger_scaler,
#         'seq_scaler': seq_scaler,
#         'rainfall_eng_scaler': rainfall_eng_scaler,
#         'interaction_scaler': interaction_scaler,
#         'feature_indices': feature_indices,
#         'feature_importances': feature_importances,
#         'feature_dim': feature_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers, feature indices and importances saved to {scaler_path}")
#
# def load_scalers(random_seed=42):
#     """
#     加载标准化器和其他特征信息
#     """
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers, feature indices and importances loaded from {scaler_path}")
#     return (scalers['env_scaler'], scalers['trigger_scaler'], scalers['seq_scaler'],
#             scalers['rainfall_eng_scaler'], scalers['interaction_scaler'],
#             scalers['feature_indices'], scalers['feature_importances'], scalers['feature_dim'])
#
# def predict(model, file_path, env_scaler, trigger_scaler, seq_scaler,
#             rainfall_eng_scaler, interaction_scaler, feature_indices, feature_dim):
#     """
#     预测函数
#     """
#     data = load_data(file_path)
#     data_with_dummy_label = data.copy()
#     data_with_dummy_label.insert(0, 'dummy_label', 0)
#     (static_env_test, rainfall_agg_test, rainfall_seq_test, rainfall_eng_test,
#      interaction_test, _, _, _, _, _, _) = enhanced_preprocess_data(
#         data_with_dummy_label,
#         env_scaler, trigger_scaler, seq_scaler,
#         interaction_scaler, rainfall_eng_scaler
#     )
#     engineered_features_test = np.hstack([
#         static_env_test, rainfall_agg_test,
#         rainfall_eng_test, interaction_test
#     ])
#     # 确保特征维度与训练时一致
#     if engineered_features_test.shape[1] != feature_dim:
#         raise ValueError(f"特征维度不匹配! 训练时维度: {feature_dim}, 当前维度: {engineered_features_test.shape[1]}")
#     selected_engineered_features_test = engineered_features_test[:, feature_indices]
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, 10, 1)
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(selected_engineered_features_test, dtype=torch.float32)
#     )
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#     model.eval()
#     risk_probabilities = []
#     temporal_enhanced_list = []
#     branch_weights_list = []
#     engineered_features_processed_list = []
#     with torch.no_grad():
#         for seq_batch, eng_batch in test_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             logits = model(seq_batch, eng_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#             # 保存中间变量
#             temporal_enhanced_list.append(model.saved_temporal_enhanced.cpu().numpy())
#             branch_weights_list.append(model.saved_branch_weights.cpu().numpy())
#             engineered_features_processed_list.append(model.saved_engineered_features_processed.cpu().numpy())
#     return np.array(risk_probabilities)
#
# def train_hybrid_pi_transformer_with_save(random_seed=42, verbose=True):
#     """
#     训练混合PI-Transformer模型并保存所有必要组件
#     """
#     print(f"🚀 开始混合PI-Transformer训练并保存所有必要组件... (种子: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     pos_train_count = int(len(pos_data) * 0.8)
#     neg_train_count = int(len(neg_data) * 0.8)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"训练集: {len(train_data)} 样本")
#         print(f"测试集: {len(test_data)} 样本")
#     (static_env_train, rainfall_agg_train, rainfall_seq_train, rainfall_eng_train,
#      interaction_train, y_train_processed,
#      env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler) = enhanced_preprocess_data(
#         train_data)
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, 10, 1)
#     engineered_features_train = np.hstack([
#         static_env_train, rainfall_agg_train,
#         rainfall_eng_train, interaction_train
#     ])
#     labels_train = y_train
#
#     (static_env_test, rainfall_agg_test, rainfall_seq_test, rainfall_eng_test,
#      interaction_test, y_test_processed,
#      _, _, _, _, _) = enhanced_preprocess_data(
#         test_data, env_scaler, trigger_scaler, seq_scaler,
#         interaction_scaler, rainfall_eng_scaler
#     )
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, 10, 1)
#     engineered_features_test = np.hstack([
#         static_env_test, rainfall_agg_test,
#         rainfall_eng_test, interaction_test
#     ])
#     labels_test = y_test_processed
#
#     train_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_train, dtype=torch.float32),
#         torch.tensor(engineered_features_train, dtype=torch.float32),
#         torch.tensor(labels_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(engineered_features_test, dtype=torch.float32),
#         torch.tensor(labels_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#     feature_dim = engineered_features_train.shape[1]
#     model = HybridPITransformer(
#         engineered_feature_dim=feature_dim,
#         d_model=96,
#         nhead=4,
#         num_layers=1,
#         dropout=0.5  # 增大Dropout比例
#     ).to(device)
#     if verbose:
#         print(f"混合PI-Transformer参数量: {sum(p.numel() for p in model.parameters()):,}")
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#     best_f1 = 0
#     best_metrics = {}
#     patience = 10
#     patience_counter = 0
#     for epoch in range(150):
#         model.train()
#         total_loss = 0
#         for seq_batch, eng_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             targets = targets.to(device)
#             optimizer.zero_grad()
#             logits = model(seq_batch, eng_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#             total_loss += loss.item()
#         if epoch % 5 == 0 or not verbose:
#             model.eval()
#             y_true = []
#             y_pred = []
#             y_prob = []
#             with torch.no_grad():
#                 for seq_batch, eng_batch, targets in test_loader:
#                     seq_batch = seq_batch.to(device)
#                     eng_batch = eng_batch.to(device)
#                     targets = targets.to(device)
#                     logits = model(seq_batch, eng_batch)
#                     probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                     predicted = torch.argmax(logits, dim=1).cpu().numpy()
#                     y_true.extend(targets.cpu().numpy())
#                     y_pred.extend(predicted)
#                     y_prob.extend(probabilities[:, 1])
#             f1 = f1_score(y_true, y_pred)
#             auc = roc_auc_score(y_true, y_prob)
#             precision = precision_score(y_true, y_pred)
#             recall = recall_score(y_true, y_pred)
#             accuracy = accuracy_score(y_true, y_pred)
#             current_metrics = {
#                 'f1': f1,
#                 'auc': auc,
#                 'precision': precision,
#                 'recall': recall,
#                 'accuracy': accuracy
#             }
#             if verbose and epoch % 5 == 0:
#                 _generate_pi_transformer_report(y_true, y_pred, y_prob)
#             if f1 > best_f1:
#                 best_f1 = f1
#                 best_metrics = current_metrics.copy()
#                 patience_counter = 0
#                 torch.save(model.state_dict(), f'hybrid_pi_transformer_best_{random_seed}.pth')
#                 if verbose:
#                     print(f"★ 新的最佳模型 (Epoch {epoch}): F1={best_f1:.4f}, AUC={auc:.4f}")
#             else:
#                 patience_counter += 1
#             if verbose and epoch % 15 == 0:
#                 print(f"Epoch {epoch}: Loss={total_loss / len(train_loader):.4f}, F1={f1:.4f}, AUC={auc:.4f}")
#         scheduler.step()
#         if patience_counter >= patience:
#             if verbose:
#                 print(f"\n早停触发 - 在第 {epoch} 轮停止训练")
#             break
#     if verbose:
#         print(f"\n🎉 混合PI-Transformer训练完成!")
#         print(f"最终F1分数: {best_metrics['f1']:.4f}")
#         print(f"最终精确率分数: {best_metrics['precision']:.4f}")
#         print(f"最终召回率分数: {best_metrics['recall']:.4f}")
#         print(f"最终准确率分数: {best_metrics['accuracy']:.4f}")
#     feature_dim = engineered_features_train.shape[1]
#     save_scalers(env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler,
#                  feature_indices=None, feature_importances=None, feature_dim=feature_dim, random_seed=random_seed)
#     return best_metrics
#
# if __name__ == "__main__":
#     t1 = time.time()
#     train_result = train_hybrid_pi_transformer_with_save(random_seed=42, verbose=True)
#
#     env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler, feature_indices, _, feature_dim = load_scalers(
#         42)
#
#     model = HybridPITransformer(
#         engineered_feature_dim=feature_dim,
#         d_model=96,
#         nhead=4,
#         num_layers=1,
#         dropout=0.5  # 增大Dropout比例
#     ).to(device)
#     model.load_state_dict(torch.load('hybrid_pi_transformer_best_42.pth', map_location=device))
#
#     predictions = predict(
#         model,
#         '20240122_prediction_samples.csv',
#         env_scaler, trigger_scaler, seq_scaler,
#         rainfall_eng_scaler, interaction_scaler, feature_indices, feature_dim
#     )
#
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('TTT_similarities_end.csv', index=False)
#     t2 = time.time()
#     print(f'预测过程耗时: {t2 - t1:.2f}秒')
"补充打印分支权重，调整归一化方式为最大最小归一化"
# import pandas as pd
# import time
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score
# from sklearn.preprocessing import MinMaxScaler  # 修改为MinMaxScaler
# import numpy as np
# import math
# import warnings
# import pickle
# import os
# warnings.filterwarnings('ignore')
#
# # 检查GPU可用性
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
# # 加载数据
# def load_data(file_path):
#     """
#     加载数据文件
#     """
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     """
#     生成PI-Transformer的详细性能报告
#     """
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#
#     print(f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
# class HybridPITransformer(nn.Module):
#     """
#     混合PI-Transformer：结合端到端时序学习和特征工程的优势
#     """
#
#     def __init__(self, engineered_feature_dim, d_model=96, nhead=4, num_layers=1, dropout=0.5):  # 增大Dropout比例
#         super(HybridPITransformer, self).__init__()
#         self.pos_encoding = PositionalEncoding(d_model, max_len=10)
#         self.temporal_projection = nn.Linear(1, d_model)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=d_model,
#             dropout=dropout,
#             activation='gelu',
#             batch_first=True,
#             norm_first=True
#         )
#         self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#         self.temporal_compressor = nn.Sequential(
#             nn.Linear(d_model, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Dropout(dropout * 0.8)
#         )
#         self.feature_branch = nn.Sequential(
#             nn.Linear(engineered_feature_dim, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(d_model, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Dropout(dropout * 0.7)
#         )
#         self.cross_attention = nn.MultiheadAttention(
#             embed_dim=d_model // 2, num_heads=2, dropout=dropout, batch_first=True
#         )
#         self.branch_weight_predictor = nn.Sequential(
#             nn.Linear(d_model, 16),
#             nn.GELU(),
#             nn.Linear(16, 2),
#             nn.Softmax(dim=1)
#         )
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model // 2, 16),
#             nn.LayerNorm(16),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(16, 2)
#         )
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, rainfall_sequence, engineered_features):
#         batch_size = rainfall_sequence.size(0)
#         temporal_embedded = self.temporal_projection(rainfall_sequence)
#         temporal_embedded = self.pos_encoding(temporal_embedded)
#         temporal_encoded = self.temporal_transformer(temporal_embedded)
#         temporal_pooled = torch.mean(temporal_encoded, dim=1)
#         temporal_features = self.temporal_compressor(temporal_pooled)
#         engineered_features_processed = self.feature_branch(engineered_features)
#         # Ensure engineered_features_processed is 3-D
#         if len(engineered_features_processed.shape) != 3:
#             engineered_features_processed = engineered_features_processed.unsqueeze(1)
#         temporal_enhanced, _ = self.cross_attention(
#             temporal_features.unsqueeze(1),
#             engineered_features_processed,
#             engineered_features_processed
#         )
#         temporal_enhanced = temporal_enhanced.squeeze(1)
#         combined_for_weight = torch.cat([temporal_enhanced, engineered_features_processed.squeeze(1)], dim=1)
#         branch_weights = self.branch_weight_predictor(combined_for_weight)
#
#         weighted_temporal = temporal_enhanced * branch_weights[:, 0:1]
#         weighted_engineered = engineered_features_processed.squeeze(1) * branch_weights[:, 1:2]
#         fused_features = weighted_temporal + weighted_engineered
#         logits = self.classifier(fused_features)
#         # 保存中间变量
#         self.saved_temporal_enhanced = temporal_enhanced
#         self.saved_branch_weights = branch_weights
#         self.saved_engineered_features_processed = engineered_features_processed
#         branch_info = {
#             'temporal_features': temporal_enhanced,
#             'engineered_features': engineered_features_processed,
#             'branch_weights': branch_weights.mean(dim=0),
#             'fusion_features': fused_features
#         }
#         return logits, branch_info
#
# class PositionalEncoding(nn.Module):
#     """位置编码"""
#
#     def __init__(self, d_model, max_len=10):
#         super(PositionalEncoding, self).__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len).unsqueeze(1).float()
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         return x + self.pe[:, :x.size(1)]
#
# def engineer_rainfall_features(rainfall_seq):
#     """
#     工程化降雨特征
#     """
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#     n_samples = rainfall_seq.shape[0]
#     rainfall_sum = np.sum(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_mean = np.mean(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_std = np.std(rainfall_seq, axis=1).reshape(-1, 1)
#     rainfall_max = np.max(rainfall_seq, axis=1).reshape(-1, 1)
#     decay_weights = np.array([0.9 ** i for i in range(10)])
#     weighted_rainfall = np.sum(rainfall_seq * decay_weights, axis=1).reshape(-1, 1)
#     continuous_days = []
#     for i in range(n_samples):
#         seq = rainfall_seq[i]
#         continuous = 0
#         max_continuous = 0
#         for rain in seq:
#             if rain > 0.1:
#                 continuous += 1
#                 max_continuous = max(max_continuous, continuous)
#             else:
#                 continuous = 0
#         continuous_days.append(max_continuous)
#     continuous_days = np.array(continuous_days).reshape(-1, 1)
#     if rainfall_seq.shape[1] > 1:
#         rainfall_diff = np.diff(rainfall_seq, axis=1)
#         max_increase = np.max(rainfall_diff, axis=1).reshape(-1, 1)
#         max_decrease = np.min(rainfall_diff, axis=1).reshape(-1, 1)
#     else:
#         max_increase = np.zeros((n_samples, 1))
#         max_decrease = np.zeros((n_samples, 1))
#     peak_positions = []
#     for i in range(n_samples):
#         seq = rainfall_seq[i]
#         if np.max(seq) > 0:
#             peak_pos = np.argmax(seq) / max(len(seq) - 1, 1)
#         else:
#             peak_pos = 0.5
#         peak_positions.append(peak_pos)
#     peak_positions = np.array(peak_positions).reshape(-1, 1)
#     mid_point = rainfall_seq.shape[1] // 2
#     early_rain = np.sum(rainfall_seq[:, :mid_point], axis=1)
#     late_rain = np.sum(rainfall_seq[:, mid_point:], axis=1)
#     rain_ratio = np.where(late_rain > 0, early_rain / (late_rain + 1e-8), early_rain).reshape(-1, 1)
#     features_list = [rainfall_sum, rainfall_mean, rainfall_std, rainfall_max,
#                      weighted_rainfall, continuous_days, max_increase, max_decrease,
#                      peak_positions, rain_ratio]
#     for i, feat in enumerate(features_list):
#         feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
#         features_list[i] = feat
#     engineered_features = np.hstack(features_list)
#     return engineered_features
#
# def engineer_interaction_features(static_env, rainfall_agg, rainfall_seq):
#     """
#     工程化交互特征
#     """
#     static_env = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg = np.nan_to_num(rainfall_agg, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#     n_samples = static_env.shape[0]
#     interactions = []
#     if static_env.shape[1] >= 13:
#         slope = static_env[:, 12]
#     else:
#         slope = static_env[:, -1]
#     if static_env.shape[1] >= 21:
#         elevation = static_env[:, 20]
#     else:
#         elevation = static_env[:, min(20, static_env.shape[1] - 1)]
#     if static_env.shape[1] >= 11:
#         soil_type = static_env[:, 10]
#     else:
#         soil_type = static_env[:, min(10, static_env.shape[1] - 1)]
#     total_rainfall = np.sum(rainfall_seq, axis=1)
#     max_rainfall = np.max(rainfall_seq, axis=1)
#     if rainfall_agg.shape[1] >= 1:
#         max_hourly_rain = rainfall_agg[:, 0]
#     else:
#         max_hourly_rain = max_rainfall
#     slope_rain_interaction = slope * total_rainfall
#     interactions.append(slope_rain_interaction.reshape(-1, 1))
#     elevation_rain_interaction = elevation * total_rainfall
#     interactions.append(elevation_rain_interaction.reshape(-1, 1))
#     soil_rain_interaction = soil_type * max_rainfall
#     interactions.append(soil_rain_interaction.reshape(-1, 1))
#     terrain_complexity = slope * elevation / (np.max(slope * elevation) + 1e-8)
#     interactions.append(terrain_complexity.reshape(-1, 1))
#     comprehensive_risk = terrain_complexity * total_rainfall * max_hourly_rain
#     interactions.append(comprehensive_risk.reshape(-1, 1))
#     for i, feat in enumerate(interactions):
#         feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
#         interactions[i] = feat
#     interaction_features = np.hstack(interactions)
#     return interaction_features
#
# def enhanced_preprocess_data(data, env_scaler=None, trigger_scaler=None, seq_scaler=None,
#                              interaction_scaler=None, rainfall_eng_scaler=None):
#     """
#     增强型数据预处理函数
#     """
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 19].values
#     rainfall_agg_features = data.iloc[:, 4 + 19:4 + 19 + 4].values
#     rainfall_seq_features = data.iloc[:, 4 + 19 + 4: 4 + 19 + 4 + 10].values
#     print(f"原始特征维度:")
#     print(f"静态环境特征: {static_env_features.shape}")
#     print(f"降雨聚合特征: {rainfall_agg_features.shape}")
#     print(f"历史降雨序列: {rainfall_seq_features.shape}")
#     print("开始特征工程...")
#     rainfall_engineered = engineer_rainfall_features(rainfall_seq_features)
#     print(f"工程化降雨特征: {rainfall_engineered.shape}")
#     interaction_features = engineer_interaction_features(static_env_features, rainfall_agg_features,
#                                                          rainfall_seq_features)
#     print(f"交互特征: {interaction_features.shape}")
#     # 填充缺失值为0
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg_features = np.nan_to_num(rainfall_agg_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#     print("开始标准化...")
#     if env_scaler is None:
#         env_scaler = MinMaxScaler()  # 修改为MinMaxScaler
#         static_env_scaled = env_scaler.fit_transform(static_env_features)
#         print("  静态环境特征: 训练新的scaler")
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         print("  静态环境特征: 使用已有scaler")
#     if trigger_scaler is None:
#         trigger_scaler = MinMaxScaler()  # 修改为MinMaxScaler
#         rainfall_agg_scaled = trigger_scaler.fit_transform(rainfall_agg_features)
#         print("  降雨聚合特征: 训练新的scaler")
#     else:
#         rainfall_agg_scaled = trigger_scaler.transform(rainfall_agg_features)
#         print("  降雨聚合特征: 使用已有scaler")
#     if seq_scaler is None:
#         seq_scaler = MinMaxScaler()  # 修改为MinMaxScaler
#         rainfall_seq_scaled = seq_scaler.fit_transform(rainfall_seq_features)
#         print("  降雨序列特征: 训练新的scaler")
#     else:
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#         print("  降雨序列特征: 使用已有scaler")
#     if rainfall_eng_scaler is None:
#         rainfall_eng_scaler = MinMaxScaler()  # 修改为MinMaxScaler
#         rainfall_engineered_scaled = rainfall_eng_scaler.fit_transform(rainfall_engineered)
#         print(f"  工程化降雨特征: 训练新的scaler, 输入维度={rainfall_engineered.shape}")
#     else:
#         print(
#             f"  工程化降雨特征: 使用已有scaler, 期望维度={rainfall_eng_scaler.n_features_in_}, 实际维度={rainfall_engineered.shape[1]}")
#         if rainfall_engineered.shape[1] != rainfall_eng_scaler.n_features_in_:
#             print(f"  ❌ 维度不匹配! 重新训练scaler...")
#             rainfall_eng_scaler = MinMaxScaler()  # 修改为MinMaxScaler
#             rainfall_engineered_scaled = rainfall_eng_scaler.fit_transform(rainfall_engineered)
#         else:
#             rainfall_engineered_scaled = rainfall_eng_scaler.transform(rainfall_engineered)
#     if interaction_scaler is None:
#         interaction_scaler = MinMaxScaler()  # 修改为MinMaxScaler
#         interaction_scaled = interaction_scaler.fit_transform(interaction_features)
#         print(f"  交互特征: 训练新的scaler, 输入维度={interaction_features.shape}")
#     else:
#         print(
#             f"  交互特征: 使用已有scaler, 期望维度={interaction_scaler.n_features_in_}, 实际维度={interaction_features.shape[1]}")
#         if interaction_features.shape[1] != interaction_scaler.n_features_in_:
#             print(f"  ❌ 维度不匹配! 重新训练scaler...")
#             interaction_scaler = MinMaxScaler()  # 修改为MinMaxScaler
#             interaction_scaled = interaction_scaler.fit_transform(interaction_features)
#         else:
#             interaction_scaled = interaction_scaler.transform(interaction_features)
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg_scaled = np.nan_to_num(rainfall_agg_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_engineered_scaled = np.nan_to_num(rainfall_engineered_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     interaction_scaled = np.nan_to_num(interaction_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     print(f"最终标准化特征维度:")
#     print(f"静态环境: {static_env_scaled.shape}")
#     print(f"降雨聚合: {rainfall_agg_scaled.shape}")
#     print(f"降雨序列: {rainfall_seq_scaled.shape}")
#     print(f"工程化降雨: {rainfall_engineered_scaled.shape}")
#     print(f"交互特征: {interaction_scaled.shape}")
#     return (static_env_scaled, rainfall_agg_scaled, rainfall_seq_scaled,
#             rainfall_engineered_scaled, interaction_scaled, y,
#             env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler)
#
# def save_scalers(env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler,
#                  feature_indices, feature_importances, feature_dim, random_seed=42):
#     """
#     保存标准化器和其他特征信息
#     """
#     scalers = {
#         'env_scaler': env_scaler,
#         'trigger_scaler': trigger_scaler,
#         'seq_scaler': seq_scaler,
#         'rainfall_eng_scaler': rainfall_eng_scaler,
#         'interaction_scaler': interaction_scaler,
#         'feature_indices': feature_indices,
#         'feature_importances': feature_importances,
#         'feature_dim': feature_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers, feature indices and importances saved to {scaler_path}")
#
# def load_scalers(random_seed=42):
#     """
#     加载标准化器和其他特征信息
#     """
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers, feature indices and importances loaded from {scaler_path}")
#     return (scalers['env_scaler'], scalers['trigger_scaler'], scalers['seq_scaler'],
#             scalers['rainfall_eng_scaler'], scalers['interaction_scaler'],
#             scalers['feature_indices'], scalers['feature_importances'], scalers['feature_dim'])
#
# def predict(model, file_path, env_scaler, trigger_scaler, seq_scaler,
#             rainfall_eng_scaler, interaction_scaler, feature_indices, feature_dim):
#     """
#     预测函数
#     """
#     data = load_data(file_path)
#     data_with_dummy_label = data.copy()
#     data_with_dummy_label.insert(0, 'dummy_label', 0)
#     (static_env_test, rainfall_agg_test, rainfall_seq_test, rainfall_eng_test,
#      interaction_test, _, _, _, _, _, _) = enhanced_preprocess_data(
#         data_with_dummy_label,
#         env_scaler, trigger_scaler, seq_scaler,
#         interaction_scaler, rainfall_eng_scaler
#     )
#     engineered_features_test = np.hstack([
#         static_env_test, rainfall_agg_test,
#         rainfall_eng_test, interaction_test
#     ])
#     # 确保特征维度与训练时一致
#     if engineered_features_test.shape[1] != feature_dim:
#         raise ValueError(f"特征维度不匹配! 训练时维度: {feature_dim}, 当前维度: {engineered_features_test.shape[1]}")
#     selected_engineered_features_test = engineered_features_test[:, feature_indices]
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, 10, 1)
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(selected_engineered_features_test, dtype=torch.float32)
#     )
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#     model.eval()
#     risk_probabilities = []
#     temporal_enhanced_list = []
#     branch_weights_list = []
#     engineered_features_processed_list = []
#     with torch.no_grad():
#         for seq_batch, eng_batch in test_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             logits, branch_info = model(seq_batch, eng_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#             # 保存分支权重信息
#             branch_weights_list.append(branch_info['branch_weights'].cpu().numpy())
#     # 打印分支权重分析
#     avg_branch_weights = np.mean(branch_weights_list, axis=0)
#     print(f"平均分支权重 - 时序学习: {avg_branch_weights[0]:.3f}, 特征工程: {avg_branch_weights[1]:.3f}")
#     return np.array(risk_probabilities)
#
# def train_hybrid_pi_transformer_with_save(random_seed=42, verbose=True):
#     """
#     训练混合PI-Transformer模型并保存所有必要组件
#     """
#     print(f"🚀 开始混合PI-Transformer训练并保存所有必要组件... (种子: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     pos_train_count = int(len(pos_data) * 0.8)
#     neg_train_count = int(len(neg_data) * 0.8)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"训练集: {len(train_data)} 样本")
#         print(f"测试集: {len(test_data)} 样本")
#     (static_env_train, rainfall_agg_train, rainfall_seq_train, rainfall_eng_train,
#      interaction_train, y_train_processed,
#      env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler) = enhanced_preprocess_data(
#         train_data)
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, 10, 1)
#     engineered_features_train = np.hstack([
#         static_env_train, rainfall_agg_train,
#         rainfall_eng_train, interaction_train
#     ])
#     labels_train = y_train
#
#     (static_env_test, rainfall_agg_test, rainfall_seq_test, rainfall_eng_test,
#      interaction_test, y_test_processed,
#      _, _, _, _, _) = enhanced_preprocess_data(
#         test_data, env_scaler, trigger_scaler, seq_scaler,
#         interaction_scaler, rainfall_eng_scaler
#     )
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, 10, 1)
#     engineered_features_test = np.hstack([
#         static_env_test, rainfall_agg_test,
#         rainfall_eng_test, interaction_test
#     ])
#     labels_test = y_test_processed
#
#     train_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_train, dtype=torch.float32),
#         torch.tensor(engineered_features_train, dtype=torch.float32),
#         torch.tensor(labels_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(engineered_features_test, dtype=torch.float32),
#         torch.tensor(labels_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#     feature_dim = engineered_features_train.shape[1]
#     model = HybridPITransformer(
#         engineered_feature_dim=feature_dim,
#         d_model=96,
#         nhead=4,
#         num_layers=1,
#         dropout=0.5  # 增大Dropout比例
#     ).to(device)
#     if verbose:
#         print(f"混合PI-Transformer参数量: {sum(p.numel() for p in model.parameters()):,}")
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#     best_f1 = 0
#     best_metrics = {}
#     patience = 10
#     patience_counter = 0
#     for epoch in range(150):
#         model.train()
#         total_loss = 0
#         for seq_batch, eng_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             eng_batch = eng_batch.to(device)
#             targets = targets.to(device)
#             optimizer.zero_grad()
#             logits, _ = model(seq_batch, eng_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#             total_loss += loss.item()
#         if epoch % 5 == 0 or not verbose:
#             model.eval()
#             y_true = []
#             y_pred = []
#             y_prob = []
#             all_branch_weights = []
#             with torch.no_grad():
#                 for seq_batch, eng_batch, targets in test_loader:
#                     seq_batch = seq_batch.to(device)
#                     eng_batch = eng_batch.to(device)
#                     targets = targets.to(device)
#                     logits, branch_info = model(seq_batch, eng_batch)
#                     probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                     predicted = torch.argmax(logits, dim=1).cpu().numpy()
#                     y_true.extend(targets.cpu().numpy())
#                     y_pred.extend(predicted)
#                     y_prob.extend(probabilities[:, 1])
#                     # 收集分支权重
#                     all_branch_weights.append(branch_info['branch_weights'].cpu().numpy())
#             f1 = f1_score(y_true, y_pred)
#             auc = roc_auc_score(y_true, y_prob)
#             precision = precision_score(y_true, y_pred)
#             recall = recall_score(y_true, y_pred)
#             accuracy = accuracy_score(y_true, y_pred)
#             current_metrics = {
#                 'f1': f1,
#                 'auc': auc,
#                 'precision': precision,
#                 'recall': recall,
#                 'accuracy': accuracy
#             }
#
#             if verbose and epoch % 5 == 0:
#                 _generate_pi_transformer_report(y_true, y_pred, y_prob)
#             if f1 > best_f1:
#                 best_f1 = f1
#                 best_metrics = current_metrics.copy()
#                 patience_counter = 0
#                 torch.save(model.state_dict(), f'hybrid_pi_transformer_best_{random_seed}.pth')
#                 if verbose:
#                     print(f"★ 新的最佳模型 (Epoch {epoch}): F1={best_f1:.4f}, AUC={auc:.4f}")
#             else:
#                 patience_counter += 1
#             if verbose and epoch % 15 == 0:
#                 print(f"Epoch {epoch}: Loss={total_loss / len(train_loader):.4f}, F1={f1:.4f}, AUC={auc:.4f}")
#         scheduler.step()
#         if patience_counter >= patience:
#             if verbose:
#                 print(f"\n早停触发 - 在第 {epoch} 轮停止训练")
#             break
#     if verbose:
#         print(f"\n🎉 混合PI-Transformer训练完成!")
#         print(f"最终F1分数: {best_metrics['f1']:.4f}")
#         print(f"最终精确率分数: {best_metrics['precision']:.4f}")
#         print(f"最终召回率分数: {best_metrics['recall']:.4f}")
#         print(f"最终准确率分数: {best_metrics['accuracy']:.4f}")
#     feature_dim = engineered_features_train.shape[1]
#     save_scalers(env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler,
#                  feature_indices=None, feature_importances=None, feature_dim=feature_dim, random_seed=random_seed)
#     return best_metrics
#
# if __name__ == "__main__":
#     t1 = time.time()
#     train_result = train_hybrid_pi_transformer_with_save(random_seed=42, verbose=True)
#
#     env_scaler, trigger_scaler, seq_scaler, rainfall_eng_scaler, interaction_scaler, feature_indices, _, feature_dim = load_scalers(
#         42)
#
#     model = HybridPITransformer(
#         engineered_feature_dim=feature_dim,
#         d_model=96,
#         nhead=4,
#         num_layers=1,
#         dropout=0.5  # 增大Dropout比例
#     ).to(device)
#     model.load_state_dict(torch.load('hybrid_pi_transformer_best_42.pth', map_location=device))
#
#     predictions = predict(
#         model,
#         '20240122_prediction_samples.csv',
#         env_scaler, trigger_scaler, seq_scaler,
#         rainfall_eng_scaler, interaction_scaler, feature_indices, feature_dim
#     )
#
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('TTT_similarities_end.csv', index=False)
#     t2 = time.time()
#     print(f'预测过程耗时: {t2 - t1:.2f}秒')
"去除降雨特征和交互特征的生成"
# import pandas as pd
# import time
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score
# from sklearn.preprocessing import MinMaxScaler
# import numpy as np
# import math
# import warnings
# import pickle
# import os
#
# warnings.filterwarnings('ignore')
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
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#
#     print(f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
# class HybridPITransformer(nn.Module):
#     def __init__(self, static_feature_dim, seq_feature_dim, d_model=96, nhead=4, num_layers=1, dropout=0.5):
#         super(HybridPITransformer, self).__init__()
#         self.pos_encoding = PositionalEncoding(d_model, max_len=10)
#         self.temporal_projection = nn.Linear(1, d_model)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=d_model,
#             dropout=dropout,
#             activation='gelu',
#             batch_first=True,
#             norm_first=True
#         )
#         self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#         self.temporal_compressor = nn.Sequential(
#             nn.Linear(d_model, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Dropout(dropout * 0.8)
#         )
#         self.static_branch = nn.Sequential(
#             nn.Linear(static_feature_dim, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(d_model, d_model // 2),
#             nn.LayerNorm(d_model // 2),
#             nn.GELU(),
#             nn.Dropout(dropout * 0.7)
#         )
#         self.cross_attention = nn.MultiheadAttention(
#             embed_dim=d_model // 2, num_heads=2, dropout=dropout, batch_first=True
#         )
#         self.branch_weight_predictor = nn.Sequential(
#             nn.Linear(d_model, 16),
#             nn.GELU(),
#             nn.Linear(16, 2),
#             nn.Softmax(dim=1)
#         )
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model // 2, 16),
#             nn.LayerNorm(16),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(16, 2)
#         )
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, rainfall_sequence, static_features):
#         batch_size = rainfall_sequence.size(0)
#         temporal_embedded = self.temporal_projection(rainfall_sequence)
#         temporal_embedded = self.pos_encoding(temporal_embedded)
#         temporal_encoded = self.temporal_transformer(temporal_embedded)
#         temporal_pooled = torch.mean(temporal_encoded, dim=1)
#         temporal_features = self.temporal_compressor(temporal_pooled)
#         static_features_processed = self.static_branch(static_features)
#         if len(static_features_processed.shape) != 3:
#             static_features_processed = static_features_processed.unsqueeze(1)
#         temporal_enhanced, _ = self.cross_attention(
#             temporal_features.unsqueeze(1),
#             static_features_processed,
#             static_features_processed
#         )
#         temporal_enhanced = temporal_enhanced.squeeze(1)
#         combined_for_weight = torch.cat([temporal_enhanced, static_features_processed.squeeze(1)], dim=1)
#         branch_weights = self.branch_weight_predictor(combined_for_weight)
#
#         weighted_temporal = temporal_enhanced * branch_weights[:, 0:1]
#         weighted_static = static_features_processed.squeeze(1) * branch_weights[:, 1:2]
#         fused_features = weighted_temporal + weighted_static
#         logits = self.classifier(fused_features)
#         self.saved_temporal_enhanced = temporal_enhanced
#         self.saved_branch_weights = branch_weights
#         self.saved_static_features_processed = static_features_processed
#         branch_info = {
#             'temporal_features': temporal_enhanced,
#             'static_features': static_features_processed,
#             'branch_weights': branch_weights.mean(dim=0),
#             'fusion_features': fused_features
#         }
#         return logits, branch_info
#
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=10):
#         super(PositionalEncoding, self).__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len).unsqueeze(1).float()
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         return x + self.pe[:, :x.size(1)]
#
# def enhanced_preprocess_data(data, env_scaler=None, trigger_scaler=None, seq_scaler=None):
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 19].values
#     rainfall_agg_features = data.iloc[:, 4 + 19:4 + 19 + 4].values
#     rainfall_seq_features = data.iloc[:, 4 + 19 + 4:4 + 19 + 4 + 10].values
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg_features = np.nan_to_num(rainfall_agg_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if env_scaler is None:
#         env_scaler = MinMaxScaler()
#         static_env_scaled = env_scaler.fit_transform(static_env_features)
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#     if trigger_scaler is None:
#         trigger_scaler = MinMaxScaler()
#         rainfall_agg_scaled = trigger_scaler.fit_transform(rainfall_agg_features)
#     else:
#         rainfall_agg_scaled = trigger_scaler.transform(rainfall_agg_features)
#
#     if seq_scaler is None:
#         seq_scaler = MinMaxScaler()
#         rainfall_seq_scaled = seq_scaler.fit_transform(rainfall_seq_features)
#     else:
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_agg_scaled = np.nan_to_num(rainfall_agg_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_agg_scaled, rainfall_seq_scaled, y, env_scaler, trigger_scaler, seq_scaler
#
# def save_scalers(env_scaler, trigger_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'trigger_scaler': trigger_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['trigger_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
# def predict(model, file_path, env_scaler, trigger_scaler, seq_scaler, static_dim, seq_dim):
#     data = load_data(file_path)
#     data_with_dummy_label = data.copy()
#     data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_test, rainfall_agg_test, rainfall_seq_test, _, _, _, _ = enhanced_preprocess_data(
#         data_with_dummy_label,
#         env_scaler, trigger_scaler, seq_scaler
#     )
#     static_features_test = np.hstack([static_env_test, rainfall_agg_test])
#     if static_features_test.shape[1] != static_dim:
#         raise ValueError(f"Static feature dimension mismatch! Training dimension: {static_dim}, Current dimension: {static_features_test.shape[1]}")
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, 10, 1)
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_features_test, dtype=torch.float32)
#     )
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in test_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             logits, _ = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#     return np.array(risk_probabilities)
#
# def train_hybrid_pi_transformer_with_save(random_seed=42, verbose=True):
#     print(f"🚀 Starting training of Hybrid PI-Transformer and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     pos_train_count = int(len(pos_data) * 0.8)
#     neg_train_count = int(len(neg_data) * 0.8)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     static_env_train, rainfall_agg_train, rainfall_seq_train, y_train_processed, env_scaler, trigger_scaler, seq_scaler = enhanced_preprocess_data(train_data)
#     static_features_train = np.hstack([static_env_train, rainfall_agg_train])
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, 10, 1)
#     labels_train = y_train
#
#     static_env_test, rainfall_agg_test, rainfall_seq_test, y_test_processed, _, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, trigger_scaler, seq_scaler
#     )
#     static_features_test = np.hstack([static_env_test, rainfall_agg_test])
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, 10, 1)
#     labels_test = y_test_processed
#
#     train_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_train, dtype=torch.float32),
#         torch.tensor(static_features_train, dtype=torch.float32),
#         torch.tensor(labels_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_features_test, dtype=torch.float32),
#         torch.tensor(labels_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_features_train.shape[1]
#     seq_dim = rainfall_sequences_train.shape[2]
#     model = HybridPITransformer(
#         static_feature_dim=static_dim,
#         seq_feature_dim=seq_dim,
#         d_model=96,
#         nhead=4,
#         num_layers=1,
#         dropout=0.5
#     ).to(device)
#     if verbose:
#         print(f"Number of parameters in Hybrid PI-Transformer: {sum(p.numel() for p in model.parameters()):,}")
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#     best_f1 = 0
#     best_metrics = {}
#     patience = 10
#     patience_counter = 0
#     for epoch in range(150):
#         model.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#             optimizer.zero_grad()
#             logits, _ = model(seq_batch, static_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#             total_loss += loss.item()
#         if epoch % 5 == 0 or not verbose:
#             model.eval()
#             y_true = []
#             y_pred = []
#             y_prob = []
#             with torch.no_grad():
#                 for seq_batch, static_batch, targets in test_loader:
#                     seq_batch = seq_batch.to(device)
#                     static_batch = static_batch.to(device)
#                     targets = targets.to(device)
#                     logits, _ = model(seq_batch, static_batch)
#                     probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                     predicted = torch.argmax(logits, dim=1).cpu().numpy()
#                     y_true.extend(targets.cpu().numpy())
#                     y_pred.extend(predicted)
#                     y_prob.extend(probabilities[:, 1])
#             f1 = f1_score(y_true, y_pred)
#             auc = roc_auc_score(y_true, y_prob)
#             precision = precision_score(y_true, y_pred)
#             recall = recall_score(y_true, y_pred)
#             accuracy = accuracy_score(y_true, y_pred)
#             current_metrics = {
#                 'f1': f1,
#                 'auc': auc,
#                 'precision': precision,
#                 'recall': recall,
#                 'accuracy': accuracy
#             }
#
#             if verbose and epoch % 5 == 0:
#                 _generate_pi_transformer_report(y_true, y_pred, y_prob)
#             if f1 > best_f1:
#                 best_f1 = f1
#                 best_metrics = current_metrics.copy()
#                 patience_counter = 0
#                 torch.save(model.state_dict(), f'hybrid_pi_transformer_best_{random_seed}.pth')
#                 if verbose:
#                     print(f"★ New best model (Epoch {epoch}): F1={best_f1:.4f}, AUC={auc:.4f}")
#             else:
#                 patience_counter += 1
#             if verbose and epoch % 15 == 0:
#                 print(f"Epoch {epoch}: Loss={total_loss / len(train_loader):.4f}, F1={f1:.4f}, AUC={auc:.4f}")
#         scheduler.step()
#         if patience_counter >= patience:
#             if verbose:
#                 print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#     save_scalers(env_scaler, trigger_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#     return best_metrics
#
# if __name__ == "__main__":
#     t1 = time.time()
#     train_result = train_hybrid_pi_transformer_with_save(random_seed=42, verbose=True)
#
#     env_scaler, trigger_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#
#     model = HybridPITransformer(
#         static_feature_dim=static_dim,
#         seq_feature_dim=seq_dim,
#         d_model=96,
#         nhead=4,
#         num_layers=1,
#         dropout=0.5
#     ).to(device)
#     model.load_state_dict(torch.load('hybrid_pi_transformer_best_42.pth', map_location=device))
#
#     predictions = predict(
#         model,
#         '20240122_prediction_samples.csv',
#         env_scaler, trigger_scaler, seq_scaler,
#         static_dim, seq_dim
#     )
#
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('TTT_similarities_end.csv', index=False)
#     t2 = time.time()
#     print(f'Prediction process time: {t2 - t1:.2f} seconds')
"构建DPFIN网络，用transformer和1Dcnn学习双组特征（静态、动态）"
# import pandas as pd
# import time
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score
# from sklearn.preprocessing import MinMaxScaler
# import numpy as np
# import math
# import warnings
# import pickle
# import os
#
# warnings.filterwarnings('ignore')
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
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#
#     print(
#         f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
# class DPFIN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=14, d_model=64, nhead=4, sequence_length=14):
#         super(DPFIN, self).__init__()
#         self.d_model = d_model
#         self.dynamic_dim = dynamic_dim
#         self.sequence_length = sequence_length  # 添加序列长度参数
#
#         # 静态路径：Transformer编码器
#         self.static_proj = nn.Linear(static_dim, d_model)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=d_model * 4,
#             dropout=0.1,
#             activation='gelu',
#             batch_first=True,
#             norm_first=True
#         )
#         self.static_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
#
#         # 动态路径：1D-CNN
#         self.dynamic_cnn = nn.Sequential(
#             nn.Conv1d(dynamic_dim, 32, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm1d(32),
#             nn.ReLU(),
#             nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm1d(64),
#             nn.ReLU(),
#             nn.Conv1d(64, d_model, kernel_size=3, stride=1, padding=1),
#         )
#
#         # 交叉注意力
#         self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
#
#         # 外积交互层
#         self.outer_prod_dim = d_model * d_model
#         self.outer_prod_proj = nn.Sequential(
#             nn.Linear(self.outer_prod_dim, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.2)
#         )
#
#         # 动态门控单元
#         self.gate = nn.Sequential(
#             nn.Linear(d_model * 3, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Linear(d_model, d_model),
#             nn.Sigmoid()
#         )
#
#         # 最终分类器
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model * 2, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(d_model, 2)
#         )
#
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, dynamic_sequence, static_features):
#         # 静态路径
#         s = self.static_proj(static_features)  # (B, static_dim) -> (B, d_model)
#         s = s.unsqueeze(1)  # (B, 1, d_model)
#         s_feat = self.static_encoder(s).squeeze(1)  # (B, d_model)
#
#         # 动态路径
#         d = dynamic_sequence  # (B, seq_len, dynamic_dim)
#         d = d.permute(0, 2, 1)  # (B, dynamic_dim, seq_len)
#         d = self.dynamic_cnn(d).permute(0, 2, 1)  # (B, seq_len, d_model)
#         d_feat = torch.mean(d, dim=1)  # (B, d_model)
#         d_seq = d  # 保留序列信息用于交叉注意力
#
#         # 交叉注意力
#         cross_attn_out, _ = self.cross_attn(
#             query=s_feat.unsqueeze(1),
#             key=d_seq,
#             value=d_seq
#         )
#         cross_attn_out = cross_attn_out.squeeze(1)  # (B, d_model)
#
#         # 外积交互
#         outer_prod = torch.einsum('bi,bj->bij', s_feat, d_feat)  # (B, d_model, d_model)
#         outer_flat = outer_prod.view(outer_prod.size(0), -1)  # (B, d_model*d_model)
#         outer_proj = self.outer_prod_proj(outer_flat)  # (B, d_model)
#
#         # 动态门控单元
#         gate_input = torch.cat([s_feat, cross_attn_out, outer_proj], dim=1)  # (B, 3*d_model)
#         gate_weights = self.gate(gate_input)  # (B, d_model)
#
#         # 融合特征
#         fused = gate_weights * s_feat + (1 - gate_weights) * cross_attn_out
#
#         # 最终特征
#         final_feat = torch.cat([fused, outer_proj], dim=1)
#
#         # 分类
#         logits = self.classifier(final_feat)
#
#         return logits, {
#             'static_features': s_feat,
#             'dynamic_features': d_feat,
#             'cross_attn_features': cross_attn_out,
#             'outer_product_features': outer_proj,
#             'fused_features': fused
#         }
#
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=19):
#         super(PositionalEncoding, self).__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len).unsqueeze(1).float()
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         return x + self.pe[:, :x.size(1)]
#
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None):
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 19].values  # 19列地质特征
#     rainfall_seq_features = data.iloc[:, 4 + 19:4 + 19 + 14].values  # 14列降雨序列
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if env_scaler is None:
#         env_scaler = MinMaxScaler()
#         static_env_scaled = env_scaler.fit_transform(static_env_features)
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#     if seq_scaler is None:
#         seq_scaler = MinMaxScaler()
#         rainfall_seq_scaled = seq_scaler.fit_transform(rainfall_seq_features)
#     else:
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_seq_scaled, y, env_scaler, seq_scaler
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
# def predict(model, file_path, env_scaler, seq_scaler, static_dim, seq_dim, sequence_length):
#     data = load_data(file_path)
#     data_with_dummy_label = data.copy()
#     data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         data_with_dummy_label,
#         env_scaler, seq_scaler
#     )
#
#     if static_env_test.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Current dimension: {static_env_test.shape[1]}")
#
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, sequence_length, seq_dim // sequence_length)
#
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_env_test, dtype=torch.float32)
#     )
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in test_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             logits, _ = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     return np.array(risk_probabilities)
#
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     print(f"🚀 Starting training of DPFIN and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     pos_train_count = int(len(pos_data) * 0.8)
#     neg_train_count = int(len(neg_data) * 0.8)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     static_env_train, rainfall_seq_train, y_train_processed, env_scaler, seq_scaler = enhanced_preprocess_data(
#         train_data)
#
#     sequence_length = 14  # 根据实际数据设置序列长度
#     feature_per_step = 1
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, sequence_length, feature_per_step)
#
#     labels_train = y_train
#
#     static_env_test, rainfall_seq_test, y_test_processed, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, seq_scaler
#     )
#
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, sequence_length, feature_per_step)
#     labels_test = y_test_processed
#
#     train_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_train, dtype=torch.float32),
#         torch.tensor(static_env_train, dtype=torch.float32),
#         torch.tensor(labels_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_env_test, dtype=torch.float32),
#         torch.tensor(labels_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim = rainfall_seq_train.shape[1]
#
#     # 模型初始化
#     model = DPFIN(
#         static_dim=static_dim,
#         dynamic_dim=1,
#         d_model=96,
#         nhead=4,
#         sequence_length=sequence_length  # 传递序列长度参数
#     ).to(device)
#
#     if verbose:
#         print(f"Number of parameters in DPFIN: {sum(p.numel() for p in model.parameters()):,}")
#
#     # 优化器和损失函数
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#
#     # 训练过程
#     best_f1 = 0
#     best_metrics = {}
#     patience = 10
#     patience_counter = 0
#
#     for epoch in range(150):
#         # 训练阶段
#         model.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#
#             optimizer.zero_grad()
#             logits, _ = model(seq_batch, static_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#
#             total_loss += loss.item()
#
#         # 测试阶段
#         if epoch % 5 == 0 or not verbose:
#             model.eval()
#             y_true = []
#             y_pred = []
#             y_prob = []
#             with torch.no_grad():
#                 for seq_batch, static_batch, targets in test_loader:
#                     seq_batch = seq_batch.to(device)
#                     static_batch = static_batch.to(device)
#                     targets = targets.to(device)
#
#                     logits, _ = model(seq_batch, static_batch)
#                     probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                     predicted = torch.argmax(logits, dim=1).cpu().numpy()
#                     y_true.extend(targets.cpu().numpy())
#                     y_pred.extend(predicted)
#                     y_prob.extend(probabilities[:, 1])
#
#             # 计算指标
#             f1 = f1_score(y_true, y_pred)
#             auc = roc_auc_score(y_true, y_prob)
#             precision = precision_score(y_true, y_pred)
#             recall = recall_score(y_true, y_pred)
#             accuracy = accuracy_score(y_true, y_pred)
#             current_metrics = {
#                 'f1': f1,
#                 'auc': auc,
#                 'precision': precision,
#                 'recall': recall,
#                 'accuracy': accuracy
#             }
#
#             # 打印报告
#             if verbose and epoch % 5 == 0:
#                 _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#             # 保存最佳模型
#             if f1 > best_f1:
#                 best_f1 = f1
#                 best_metrics = current_metrics.copy()
#                 patience_counter = 0
#                 torch.save(model.state_dict(), f'dpfin_best_{random_seed}.pth')
#                 if verbose:
#                     print(f"★ New best model (Epoch {epoch}): F1={best_f1:.4f}, AUC={auc:.4f}")
#             else:
#                 patience_counter += 1
#
#             # 打印摘要
#             if verbose and epoch % 15 == 0:
#                 print(f"Epoch {epoch}: Loss={total_loss / len(train_loader):.4f}, F1={f1:.4f}, AUC={auc:.4f}")
#
#         # 学习率调度
#         scheduler.step()
#
#         # 早停
#         if patience_counter >= patience:
#             if verbose:
#                 print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#
#     # 保存缩放器
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#
#     return best_metrics
#
# if __name__ == "__main__":
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#
#     model = DPFIN(
#         static_dim=static_dim,
#         dynamic_dim=1,
#         d_model=96,
#         nhead=4,
#         sequence_length=14  # 传递序列长度参数
#     ).to(device)
#     model.load_state_dict(torch.load('dpfin_best_42.pth', map_location=device))
#
#     predictions = predict(
#         model,
#         '20240122_prediction_samples.csv',
#         env_scaler, seq_scaler,
#         static_dim, seq_dim,
#         sequence_length=14  # 传递序列长度参数
#     )
#
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('TTT_similarities_end.csv', index=False)
#     t2 = time.time()
#     print(f'Prediction process time: {t2 - t1:.2f} seconds')
"调整了特征分组，前19+4，后10"
# import pandas as pd
# import time
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score
# from sklearn.preprocessing import MinMaxScaler
# import numpy as np
# import math
# import warnings
# import pickle
# import os
#
# warnings.filterwarnings('ignore')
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
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#
#     print(
#         f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
# class DPFIN(nn.Module):
#     def __init__(self, static_dim=23, dynamic_dim=10, d_model=64, nhead=4, sequence_length=10):
#         super(DPFIN, self).__init__()
#         self.d_model = d_model
#         self.dynamic_dim = dynamic_dim
#         self.sequence_length = sequence_length
#
#         # 静态路径：Transformer编码器
#         self.static_proj = nn.Linear(static_dim, d_model)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=d_model * 4,
#             dropout=0.1,
#             activation='gelu',
#             batch_first=True,
#             norm_first=True
#         )
#         self.static_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
#
#         # 动态路径：1D-CNN
#         self.dynamic_cnn = nn.Sequential(
#             nn.Conv1d(dynamic_dim, 32, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm1d(32),
#             nn.ReLU(),
#             nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm1d(64),
#             nn.ReLU(),
#             nn.Conv1d(64, d_model, kernel_size=3, stride=1, padding=1),
#         )
#
#         # 交叉注意力
#         self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
#
#         # 外积交互层
#         self.outer_prod_dim = d_model * d_model
#         self.outer_prod_proj = nn.Sequential(
#             nn.Linear(self.outer_prod_dim, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.2)
#         )
#
#         # 动态门控单元
#         self.gate = nn.Sequential(
#             nn.Linear(d_model * 3, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Linear(d_model, d_model),
#             nn.Sigmoid()
#         )
#
#         # 最终分类器
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model * 2, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(d_model, 2)
#         )
#
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, dynamic_sequence, static_features):
#         # 静态路径
#         s = self.static_proj(static_features)  # (B, static_dim) -> (B, d_model)
#         s = s.unsqueeze(1)  # (B, 1, d_model)
#         s_feat = self.static_encoder(s).squeeze(1)  # (B, d_model)
#
#         # 动态路径
#         d = dynamic_sequence  # (B, seq_len, dynamic_dim)
#         d = d.permute(0, 2, 1)  # (B, dynamic_dim, seq_len)
#         d = self.dynamic_cnn(d).permute(0, 2, 1)  # (B, seq_len, d_model)
#         d_feat = torch.mean(d, dim=1)  # (B, d_model)
#         d_seq = d  # 保留序列信息用于交叉注意力
#
#         # 交叉注意力
#         cross_attn_out, _ = self.cross_attn(
#             query=s_feat.unsqueeze(1),
#             key=d_seq,
#             value=d_seq
#         )
#         cross_attn_out = cross_attn_out.squeeze(1)  # (B, d_model)
#
#         # 外积交互
#         outer_prod = torch.einsum('bi,bj->bij', s_feat, d_feat)  # (B, d_model, d_model)
#         outer_flat = outer_prod.view(outer_prod.size(0), -1)  # (B, d_model*d_model)
#         outer_proj = self.outer_prod_proj(outer_flat)  # (B, d_model)
#
#         # 动态门控单元
#         gate_input = torch.cat([s_feat, cross_attn_out, outer_proj], dim=1)  # (B, 3*d_model)
#         gate_weights = self.gate(gate_input)  # (B, d_model)
#
#         # 融合特征
#         fused = gate_weights * s_feat + (1 - gate_weights) * cross_attn_out
#
#         # 最终特征
#         final_feat = torch.cat([fused, outer_proj], dim=1)
#
#         # 分类
#         logits = self.classifier(final_feat)
#
#         return logits, {
#             'static_features': s_feat,
#             'dynamic_features': d_feat,
#             'cross_attn_features': cross_attn_out,
#             'outer_product_features': outer_proj,
#             'fused_features': fused
#         }
#
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=23):
#         super(PositionalEncoding, self).__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len).unsqueeze(1).float()
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         return x + self.pe[:, :x.size(1)]
#
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None):
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 23].values  # 23列特征（19列环境特征 + 4列降雨二阶特征）
#     rainfall_seq_features = data.iloc[:, 4 + 23:4 + 23 + 10].values  # 10列降雨数值特征
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if env_scaler is None:
#         env_scaler = MinMaxScaler()
#         static_env_scaled = env_scaler.fit_transform(static_env_features)
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#     if seq_scaler is None:
#         seq_scaler = MinMaxScaler()
#         rainfall_seq_scaled = seq_scaler.fit_transform(rainfall_seq_features)
#     else:
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_seq_scaled, y, env_scaler, seq_scaler
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
# def predict(model, file_path, env_scaler, seq_scaler, static_dim, seq_dim, sequence_length):
#     data = load_data(file_path)
#     data_with_dummy_label = data.copy()
#     data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         data_with_dummy_label,
#         env_scaler, seq_scaler
#     )
#
#     if static_env_test.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Current dimension: {static_env_test.shape[1]}")
#
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, sequence_length, seq_dim // sequence_length)
#
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_env_test, dtype=torch.float32)
#     )
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in test_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             logits, _ = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     return np.array(risk_probabilities)
#
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     print(f"🚀 Starting training of DPFIN and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     pos_train_count = int(len(pos_data) * 0.8)
#     neg_train_count = int(len(neg_data) * 0.8)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     static_env_train, rainfall_seq_train, y_train_processed, env_scaler, seq_scaler = enhanced_preprocess_data(
#         train_data)
#
#     sequence_length = 10  # 根据实际数据设置序列长度
#     feature_per_step = 1
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, sequence_length, feature_per_step)
#
#     labels_train = y_train
#
#     static_env_test, rainfall_seq_test, y_test_processed, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, seq_scaler
#     )
#
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, sequence_length, feature_per_step)
#     labels_test = y_test_processed
#
#     train_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_train, dtype=torch.float32),
#         torch.tensor(static_env_train, dtype=torch.float32),
#         torch.tensor(labels_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_env_test, dtype=torch.float32),
#         torch.tensor(labels_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim = rainfall_seq_train.shape[1]
#
#     # 模型初始化
#     model = DPFIN(
#         static_dim=static_dim,
#         dynamic_dim=1,
#         d_model=96,
#         nhead=4,
#         sequence_length=sequence_length
#     ).to(device)
#
#     if verbose:
#         print(f"Number of parameters in DPFIN: {sum(p.numel() for p in model.parameters()):,}")
#
#     # 优化器和损失函数
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#
#     # 训练过程
#     best_f1 = 0
#     best_metrics = {}
#     patience = 10
#     patience_counter = 0
#
#     for epoch in range(150):
#         # 训练阶段
#         model.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#
#             optimizer.zero_grad()
#             logits, _ = model(seq_batch, static_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#
#             total_loss += loss.item()
#
#         # 测试阶段
#         if epoch % 5 == 0 or not verbose:
#             model.eval()
#             y_true = []
#             y_pred = []
#             y_prob = []
#             with torch.no_grad():
#                 for seq_batch, static_batch, targets in test_loader:
#                     seq_batch = seq_batch.to(device)
#                     static_batch = static_batch.to(device)
#                     targets = targets.to(device)
#
#                     logits, _ = model(seq_batch, static_batch)
#                     probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                     predicted = torch.argmax(logits, dim=1).cpu().numpy()
#                     y_true.extend(targets.cpu().numpy())
#                     y_pred.extend(predicted)
#                     y_prob.extend(probabilities[:, 1])
#
#             # 计算指标
#             f1 = f1_score(y_true, y_pred)
#             auc = roc_auc_score(y_true, y_prob)
#             precision = precision_score(y_true, y_pred)
#             recall = recall_score(y_true, y_pred)
#             accuracy = accuracy_score(y_true, y_pred)
#             current_metrics = {
#                 'f1': f1,
#                 'auc': auc,
#                 'precision': precision,
#                 'recall': recall,
#                 'accuracy': accuracy
#             }
#
#             # 打印报告
#             if verbose and epoch % 5 == 0:
#                 _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#             # 保存最佳模型
#             if f1 > best_f1:
#                 best_f1 = f1
#                 best_metrics = current_metrics.copy()
#                 patience_counter = 0
#                 torch.save(model.state_dict(), f'dpfin_best_{random_seed}.pth')
#                 if verbose:
#                     print(f"★ New best model (Epoch {epoch}): F1={best_f1:.4f}, AUC={auc:.4f}")
#             else:
#                 patience_counter += 1
#
#             # 打印摘要
#             if verbose and epoch % 15 == 0:
#                 print(f"Epoch {epoch}: Loss={total_loss / len(train_loader):.4f}, F1={f1:.4f}, AUC={auc:.4f}")
#
#         # 学习率调度
#         scheduler.step()
#
#         # 早停
#         if patience_counter >= patience:
#             if verbose:
#                 print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#
#     # 保存缩放器
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#
#     return best_metrics
#
# if __name__ == "__main__":
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#
#     model = DPFIN(
#         static_dim=static_dim,
#         dynamic_dim=1,
#         d_model=96,
#         nhead=4,
#         sequence_length=10
#     ).to(device)
#     model.load_state_dict(torch.load('dpfin_best_42.pth', map_location=device))
#
#     predictions = predict(
#         model,
#         '20240122_prediction_samples.csv',
#         env_scaler, seq_scaler,
#         static_dim, seq_dim,
#         sequence_length=10
#     )
#
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('TTT_similarities_end.csv', index=False)
#     t2 = time.time()
#     print(f'Prediction process time: {t2 - t1:.2f} seconds')
"综合考虑样本集和预测样本的特征，调整归一化时的缩放范围，让模型更稳定"
# import pandas as pd
# import time
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score
# from sklearn.preprocessing import MinMaxScaler
# import numpy as np
# import math
# import warnings
# import pickle
# import os
#
# warnings.filterwarnings('ignore')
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
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#
#     print(
#         f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
# class DPFIN(nn.Module):
#     def __init__(self, static_dim=23, dynamic_dim=10, d_model=64, nhead=4, sequence_length=10):
#         super(DPFIN, self).__init__()
#         self.d_model = d_model
#         self.dynamic_dim = dynamic_dim
#         self.sequence_length = sequence_length
#
#         # 静态路径：Transformer编码器
#         self.static_proj = nn.Linear(static_dim, d_model)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=d_model * 4,
#             dropout=0.1,
#             activation='gelu',
#             batch_first=True,
#             norm_first=True
#         )
#         self.static_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
#
#         # 动态路径：1D-CNN
#         self.dynamic_cnn = nn.Sequential(
#             nn.Conv1d(dynamic_dim, 32, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm1d(32),
#             nn.ReLU(),
#             nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm1d(64),
#             nn.ReLU(),
#             nn.Conv1d(64, d_model, kernel_size=3, stride=1, padding=1),
#         )
#
#         # 交叉注意力
#         self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
#
#         # 外积交互层
#         self.outer_prod_dim = d_model * d_model
#         self.outer_prod_proj = nn.Sequential(
#             nn.Linear(self.outer_prod_dim, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.2)
#         )
#
#         # 动态门控单元
#         self.gate = nn.Sequential(
#             nn.Linear(d_model * 3, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Linear(d_model, d_model),
#             nn.Sigmoid()
#         )
#
#         # 最终分类器
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model * 2, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(d_model, 2)
#         )
#
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, dynamic_sequence, static_features):
#         # 静态路径
#         s = self.static_proj(static_features)  # (B, static_dim) -> (B, d_model)
#         s = s.unsqueeze(1)  # (B, 1, d_model)
#         s_feat = self.static_encoder(s).squeeze(1)  # (B, d_model)
#
#         # 动态路径
#         d = dynamic_sequence  # (B, seq_len, dynamic_dim)
#         d = d.permute(0, 2, 1)  # (B, dynamic_dim, seq_len)
#         d = self.dynamic_cnn(d).permute(0, 2, 1)  # (B, seq_len, d_model)
#         d_feat = torch.mean(d, dim=1)  # (B, d_model)
#         d_seq = d  # 保留序列信息用于交叉注意力
#
#         # 交叉注意力
#         cross_attn_out, _ = self.cross_attn(
#             query=s_feat.unsqueeze(1),
#             key=d_seq,
#             value=d_seq
#         )
#         cross_attn_out = cross_attn_out.squeeze(1)  # (B, d_model)
#
#         # 外积交互
#         outer_prod = torch.einsum('bi,bj->bij', s_feat, d_feat)  # (B, d_model, d_model)
#         outer_flat = outer_prod.view(outer_prod.size(0), -1)  # (B, d_model*d_model)
#         outer_proj = self.outer_prod_proj(outer_flat)  # (B, d_model)
#
#         # 动态门控单元
#         gate_input = torch.cat([s_feat, cross_attn_out, outer_proj], dim=1)  # (B, 3*d_model)
#         gate_weights = self.gate(gate_input)  # (B, d_model)
#
#         # 融合特征
#         fused = gate_weights * s_feat + (1 - gate_weights) * cross_attn_out
#
#         # 最终特征
#         final_feat = torch.cat([fused, outer_proj], dim=1)
#
#         # 分类
#         logits = self.classifier(final_feat)
#
#         return logits, {
#             'static_features': s_feat,
#             'dynamic_features': d_feat,
#             'cross_attn_features': cross_attn_out,
#             'outer_product_features': outer_proj,
#             'fused_features': fused
#         }
#
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=23):
#         super(PositionalEncoding, self).__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len).unsqueeze(1).float()
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         return x + self.pe[:, :x.size(1)]
#
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 23].values  # 23列特征（19列环境特征 + 4列降雨二阶特征）
#     rainfall_seq_features = data.iloc[:, 4 + 23:4 + 23 + 10].values  # 10列降雨数值特征
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         # 合并所有数据（正负样本和预测样本）来拟合缩放器
#         if env_scaler is not None and hasattr(env_scaler, 'data_min_') and hasattr(env_scaler, 'data_max_'):
#             existing_min_env = env_scaler.data_min_
#             existing_max_env = env_scaler.data_max_
#             current_min_env = np.min(static_env_features, axis=0)
#             current_max_env = np.max(static_env_features, axis=0)
#             combined_min_env = np.minimum(existing_min_env, current_min_env)
#             combined_max_env = np.maximum(existing_max_env, current_max_env)
#             env_scaler.data_min_ = combined_min_env
#             env_scaler.data_max_ = combined_max_env
#         else:
#             env_scaler = MinMaxScaler()
#             env_scaler.fit(static_env_features)
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#         if seq_scaler is not None and hasattr(seq_scaler, 'data_min_') and hasattr(seq_scaler, 'data_max_'):
#             existing_min_seq = seq_scaler.data_min_
#             existing_max_seq = seq_scaler.data_max_
#             current_min_seq = np.min(rainfall_seq_features, axis=0)
#             current_max_seq = np.max(rainfall_seq_features, axis=0)
#             combined_min_seq = np.minimum(existing_min_seq, current_min_seq)
#             combined_max_seq = np.maximum(existing_max_seq, current_max_seq)
#             seq_scaler.data_min_ = combined_min_seq
#             seq_scaler.data_max_ = combined_max_seq
#         else:
#             seq_scaler = MinMaxScaler()
#             seq_scaler.fit(rainfall_seq_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#     else:
#         # 使用已有的缩放器进行转换
#         static_env_scaled = env_scaler.transform(static_env_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_seq_scaled, y, env_scaler, seq_scaler
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
# def predict(model, file_path, env_scaler, seq_scaler, static_dim, seq_dim, sequence_length):
#     data = load_data(file_path)
#     data_with_dummy_label = data.copy()
#     data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         data_with_dummy_label,
#         env_scaler=env_scaler,
#         seq_scaler=seq_scaler,
#         fit_to_data=False  # 使用训练时的缩放器
#     )
#
#     if static_env_test.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Current dimension: {static_env_test.shape[1]}")
#
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, sequence_length, seq_dim // sequence_length)
#
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_env_test, dtype=torch.float32)
#     )
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in test_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             logits, _ = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     return np.array(risk_probabilities)
#
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     print(f"🚀 Starting training of DPFIN and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#
#     # 加载正负样本
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     # 加载预测样本
#     prediction_file_path = '20240122_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#
#     # 合并正负样本和预测样本
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     # 对合并后的数据进行预处理，拟合缩放器
#     static_env_scaled, rainfall_seq_scaled, y_combined, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     # 分割数据集为训练集和测试集
#     pos_train_count = int(len(pos_data) * 0.8)
#     neg_train_count = int(len(neg_data) * 0.8)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     # 对训练集和测试集进行预处理，使用拟合好的缩放器
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, seq_scaler, fit_to_data=False)
#
#     sequence_length = 10  # 根据实际数据设置序列长度
#     feature_per_step = 1
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, sequence_length, feature_per_step)
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, sequence_length, feature_per_step)
#
#     train_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_train, dtype=torch.float32),
#         torch.tensor(static_env_train, dtype=torch.float32),
#         torch.tensor(y_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_env_test, dtype=torch.float32),
#         torch.tensor(y_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim = rainfall_seq_train.shape[1]
#
#     # 模型初始化
#     model = DPFIN(
#         static_dim=static_dim,
#         dynamic_dim=1,
#         d_model=96,
#         nhead=4,
#         sequence_length=sequence_length
#     ).to(device)
#
#     if verbose:
#         print(f"Number of parameters in DPFIN: {sum(p.numel() for p in model.parameters()):,}")
#
#     # 优化器和损失函数
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#
#     # 训练过程
#     best_f1 = 0
#     best_metrics = {}
#     patience = 10
#     patience_counter = 0
#
#     for epoch in range(150):
#         # 训练阶段
#         model.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#
#             optimizer.zero_grad()
#             logits, _ = model(seq_batch, static_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#
#             total_loss += loss.item()
#
#         # 测试阶段
#         if epoch % 5 == 0 or not verbose:
#             model.eval()
#             y_true = []
#             y_pred = []
#             y_prob = []
#             with torch.no_grad():
#                 for seq_batch, static_batch, targets in test_loader:
#                     seq_batch = seq_batch.to(device)
#                     static_batch = static_batch.to(device)
#                     targets = targets.to(device)
#
#                     logits, _ = model(seq_batch, static_batch)
#                     probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                     predicted = torch.argmax(logits, dim=1).cpu().numpy()
#                     y_true.extend(targets.cpu().numpy())
#                     y_pred.extend(predicted)
#                     y_prob.extend(probabilities[:, 1])
#
#             # 计算指标
#             f1 = f1_score(y_true, y_pred)
#             auc = roc_auc_score(y_true, y_prob)
#             precision = precision_score(y_true, y_pred)
#             recall = recall_score(y_true, y_pred)
#             accuracy = accuracy_score(y_true, y_pred)
#             current_metrics = {
#                 'f1': f1,
#                 'auc': auc,
#                 'precision': precision,
#                 'recall': recall,
#                 'accuracy': accuracy
#             }
#
#             # 打印报告
#             if verbose and epoch % 5 == 0:
#                 _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#             # 保存最佳模型
#             if f1 > best_f1:
#                 best_f1 = f1
#                 best_metrics = current_metrics.copy()
#                 patience_counter = 0
#                 torch.save(model.state_dict(), f'dpfin_best_{random_seed}.pth')
#                 if verbose:
#                     print(f"★ New best model (Epoch {epoch}): F1={best_f1:.4f}, AUC={auc:.4f}")
#             else:
#                 patience_counter += 1
#
#             # 打印摘要
#             if verbose and epoch % 15 == 0:
#                 print(f"Epoch {epoch}: Loss={total_loss / len(train_loader):.4f}, F1={f1:.4f}, AUC={auc:.4f}")
#
#         # 学习率调度
#         scheduler.step()
#
#         # 早停
#         if patience_counter >= patience:
#             if verbose:
#                 print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#
#     # 保存缩放器
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#
#     return best_metrics
#
# if __name__ == "__main__":
#     t1 = time.time()
#     # 训练模型并保存缩放器
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     # 加载训练好的缩放器
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#
#     # 假设预测样本文件路径
#     prediction_file_path = '20240122_prediction_samples.csv'
#
#     # 加载预测样本并预处理（使用训练时的缩放器）
#     prediction_data = load_data(prediction_file_path)
#     prediction_data_with_dummy_label = prediction_data.copy()
#     prediction_data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data_with_dummy_label,
#         env_scaler=env_scaler,
#         seq_scaler=seq_scaler,
#         fit_to_data=False  # 使用训练时的缩放器
#     )
#
#     # 检查特征维度是否匹配
#     if static_env_pred.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Prediction dimension: {static_env_pred.shape[1]}")
#
#     # Reshape降雨序列特征
#     sequence_length = 10
#     feature_per_step = 1
#     rainfall_sequences_pred = rainfall_seq_pred.reshape(-1, sequence_length, feature_per_step)
#
#     # 创建预测数据集和数据加载器
#     pred_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_pred, dtype=torch.float32),
#         torch.tensor(static_env_pred, dtype=torch.float32)
#     )
#     pred_loader = DataLoader(pred_dataset, batch_size=16, shuffle=False)
#
#     # 初始化模型并加载训练好的参数
#     model = DPFIN(
#         static_dim=static_dim,
#         dynamic_dim=1,
#         d_model=96,
#         nhead=4,
#         sequence_length=sequence_length
#     ).to(device)
#     model.load_state_dict(torch.load('dpfin_best_42.pth', map_location=device))
#
#     # 进行预测
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in pred_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             logits, _ = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     # 保存预测结果
#     predictions = np.array(risk_probabilities)
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('TTT_similarities_end.csv', index=False)
#
#     t2 = time.time()
#     print(f'Prediction process time: {t2 - t1:.2f} seconds')
"去除外积交互和动和态门控单元,简化模型结构"
# import pandas as pd
# import time
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score
# from sklearn.preprocessing import MinMaxScaler
# import numpy as np
# import math
# import warnings
# import pickle
# import os
#
# warnings.filterwarnings('ignore')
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
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#
#     print(
#         f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
# class SimplifiedDPFIN(nn.Module):
#     def __init__(self, static_dim=23, dynamic_dim=10, d_model=64, nhead=4, sequence_length=10):
#         super(SimplifiedDPFIN, self).__init__()
#         self.d_model = d_model
#         self.dynamic_dim = dynamic_dim
#         self.sequence_length = sequence_length
#
#         # 静态路径：Transformer编码器
#         self.static_proj = nn.Linear(static_dim, d_model)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model,
#             nhead=nhead,
#             dim_feedforward=d_model * 4,
#             dropout=0.1,
#             activation='gelu',
#             batch_first=True,
#             norm_first=True
#         )
#         self.static_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
#
#         # 动态路径：1D-CNN
#         self.dynamic_cnn = nn.Sequential(
#             nn.Conv1d(dynamic_dim, 32, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm1d(32),
#             nn.ReLU(),
#             nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1),
#             nn.BatchNorm1d(64),
#             nn.ReLU(),
#             nn.Conv1d(64, d_model, kernel_size=3, stride=1, padding=1),
#         )
#
#         # 交叉注意力
#         self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
#
#         # 最终分类器
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model * 2, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(d_model, 2)
#         )
#
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, dynamic_sequence, static_features):
#         # 静态路径
#         s = self.static_proj(static_features)  # (B, static_dim) -> (B, d_model)
#         s = s.unsqueeze(1)  # (B, 1, d_model)
#         s_feat = self.static_encoder(s).squeeze(1)  # (B, d_model)
#
#         # 动态路径
#         d = dynamic_sequence  # (B, seq_len, dynamic_dim)
#         d = d.permute(0, 2, 1)  # (B, dynamic_dim, seq_len)
#         d = self.dynamic_cnn(d).permute(0, 2, 1)  # (B, seq_len, d_model)
#         d_seq = d  # 保留序列信息用于交叉注意力
#
#         # 交叉注意力
#         cross_attn_out, _ = self.cross_attn(
#             query=s_feat.unsqueeze(1),
#             key=d_seq,
#             value=d_seq
#         )
#         cross_attn_out = cross_attn_out.squeeze(1)  # (B, d_model)
#
#         # 特征融合：直接拼接静态特征和交叉注意力输出
#         fused = torch.cat([s_feat, cross_attn_out], dim=1)
#
#         # 分类
#         logits = self.classifier(fused)
#
#         return logits
#
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=23):
#         super(PositionalEncoding, self).__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len).unsqueeze(1).float()
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         pe = pe.unsqueeze(0)
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         return x + self.pe[:, :x.size(1)]
#
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 23].values  # 23列特征（19列环境特征 + 4列降雨二阶特征）
#     rainfall_seq_features = data.iloc[:, 4 + 23:4 + 23 + 10].values  # 10列降雨数值特征
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         # 合并所有数据（正负样本和预测样本）来拟合缩放器
#         if env_scaler is not None and hasattr(env_scaler, 'data_min_') and hasattr(env_scaler, 'data_max_'):
#             existing_min_env = env_scaler.data_min_
#             existing_max_env = env_scaler.data_max_
#             current_min_env = np.min(static_env_features, axis=0)
#             current_max_env = np.max(static_env_features, axis=0)
#             combined_min_env = np.minimum(existing_min_env, current_min_env)
#             combined_max_env = np.maximum(existing_max_env, current_max_env)
#             env_scaler.data_min_ = combined_min_env
#             env_scaler.data_max_ = combined_max_env
#         else:
#             env_scaler = MinMaxScaler()
#             env_scaler.fit(static_env_features)
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#         if seq_scaler is not None and hasattr(seq_scaler, 'data_min_') and hasattr(seq_scaler, 'data_max_'):
#             existing_min_seq = seq_scaler.data_min_
#             existing_max_seq = seq_scaler.data_max_
#             current_min_seq = np.min(rainfall_seq_features, axis=0)
#             current_max_seq = np.max(rainfall_seq_features, axis=0)
#             combined_min_seq = np.minimum(existing_min_seq, current_min_seq)
#             combined_max_seq = np.maximum(existing_max_seq, current_max_seq)
#             seq_scaler.data_min_ = combined_min_seq
#             seq_scaler.data_max_ = combined_max_seq
#         else:
#             seq_scaler = MinMaxScaler()
#             seq_scaler.fit(rainfall_seq_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#     else:
#         # 使用已有的缩放器进行转换
#         static_env_scaled = env_scaler.transform(static_env_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_seq_scaled, y, env_scaler, seq_scaler
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
# def predict(model, file_path, env_scaler, seq_scaler, static_dim, seq_dim, sequence_length):
#     data = load_data(file_path)
#     data_with_dummy_label = data.copy()
#     data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         data_with_dummy_label,
#         env_scaler=env_scaler,
#         seq_scaler=seq_scaler,
#         fit_to_data=False  # 使用训练时的缩放器
#     )
#
#     if static_env_test.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Current dimension: {static_env_test.shape[1]}")
#
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, sequence_length, seq_dim // sequence_length)
#
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_env_test, dtype=torch.float32)
#     )
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in test_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             logits = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     return np.array(risk_probabilities)
#
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     print(f"🚀 Starting training of Simplified DPFIN and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#
#     # 加载正负样本
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     # 加载预测样本
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#
#     # 合并正负样本和预测样本
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     # 对合并后的数据进行预处理，拟合缩放器
#     static_env_scaled, rainfall_seq_scaled, y_combined, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     # 分割数据集为训练集和测试集
#     pos_train_count = int(len(pos_data) * 0.7)
#     neg_train_count = int(len(neg_data) * 0.7)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     # 对训练集和测试集进行预处理，使用拟合好的缩放器
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, seq_scaler, fit_to_data=False)
#
#     sequence_length = 10  # 根据实际数据设置序列长度
#     feature_per_step = 1
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, sequence_length, feature_per_step)
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, sequence_length, feature_per_step)
#
#     train_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_train, dtype=torch.float32),
#         torch.tensor(static_env_train, dtype=torch.float32),
#         torch.tensor(y_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_env_test, dtype=torch.float32),
#         torch.tensor(y_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim = rainfall_seq_train.shape[1]
#
#     # 模型初始化
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=1,
#         d_model=96,
#         nhead=4,
#         sequence_length=sequence_length
#     ).to(device)
#
#     if verbose:
#         print(f"Number of parameters in Simplified DPFIN: {sum(p.numel() for p in model.parameters()):,}")
#
#     # 优化器和损失函数
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#
#     # 训练过程
#     best_f1 = 0
#     best_metrics = {}
#     patience = 10
#     patience_counter = 0
#
#     for epoch in range(150):
#         # 训练阶段
#         model.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#
#             optimizer.zero_grad()
#             logits = model(seq_batch, static_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#
#             total_loss += loss.item()
#
#         # 测试阶段
#         if epoch % 5 == 0 or not verbose:
#             model.eval()
#             y_true = []
#             y_pred = []
#             y_prob = []
#             with torch.no_grad():
#                 for seq_batch, static_batch, targets in test_loader:
#                     seq_batch = seq_batch.to(device)
#                     static_batch = static_batch.to(device)
#                     targets = targets.to(device)
#
#                     logits = model(seq_batch, static_batch)
#                     probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                     # 根据0.6的阈值划分类别
#                     predicted = (probabilities[:, 1] >= 0.6).astype(int)  # 这里修改了阈值
#                     y_true.extend(targets.cpu().numpy())
#                     y_pred.extend(predicted)
#                     y_prob.extend(probabilities[:, 1])
#
#             # 计算指标
#             f1 = f1_score(y_true, y_pred)
#             auc = roc_auc_score(y_true, y_prob)
#             precision = precision_score(y_true, y_pred)
#             recall = recall_score(y_true, y_pred)
#             accuracy = accuracy_score(y_true, y_pred)
#             current_metrics = {
#                 'f1': f1,
#                 'auc': auc,
#                 'precision': precision,
#                 'recall': recall,
#                 'accuracy': accuracy
#             }
#
#             # 打印报告
#             if verbose and epoch % 5 == 0:
#                 _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#             # 保存最佳模型
#             if f1 > best_f1:
#                 best_f1 = f1
#                 best_metrics = current_metrics.copy()
#                 patience_counter = 0
#                 torch.save(model.state_dict(), f'simplified_dpfin_best_{random_seed}.pth')
#                 if verbose:
#                     print(f"★ New best model (Epoch {epoch}): F1={best_f1:.4f}, AUC={auc:.4f}")
#             else:
#                 patience_counter += 1
#
#             # 打印摘要
#             if verbose and epoch % 15 == 0:
#                 print(f"Epoch {epoch}: Loss={total_loss / len(train_loader):.4f}, F1={f1:.4f}, AUC={auc:.4f}")
#
#         # 学习率调度
#         scheduler.step()
#
#         # 早停
#         if patience_counter >= patience:
#             if verbose:
#                 print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#
#     # 保存缩放器
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#
#     return best_metrics
#
# if __name__ == "__main__":
#     t1 = time.time()
#     # 训练模型并保存缩放器
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     # 加载训练好的缩放器
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#
#     # 假设预测样本文件路径
#     prediction_file_path = '20240526_prediction_samples.csv'
#     # prediction_file_path = '20240122_prediction_samples.csv'
#
#     # 加载预测样本并预处理（使用训练时的缩放器）
#     prediction_data = load_data(prediction_file_path)
#     prediction_data_with_dummy_label = prediction_data.copy()
#     prediction_data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data_with_dummy_label,
#         env_scaler=env_scaler,
#         seq_scaler=seq_scaler,
#         fit_to_data=False  # 使用训练时的缩放器
#     )
#
#     # 检查特征维度是否匹配
#     if static_env_pred.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Prediction dimension: {static_env_pred.shape[1]}")
#
#     # Reshape降雨序列特征
#     sequence_length = 10
#     feature_per_step = 1
#     rainfall_sequences_pred = rainfall_seq_pred.reshape(-1, sequence_length, feature_per_step)
#
#     # 创建预测数据集和数据加载器
#     pred_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_pred, dtype=torch.float32),
#         torch.tensor(static_env_pred, dtype=torch.float32)
#     )
#     pred_loader = DataLoader(pred_dataset, batch_size=16, shuffle=False)
#
#     # 初始化模型并加载训练好的参数
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=1,
#         d_model=96,
#         nhead=4,
#         sequence_length=sequence_length
#     ).to(device)
#     model.load_state_dict(torch.load('simplified_dpfin_best_42.pth', map_location=device))
#
#     # 进行预测
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in pred_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             logits = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     # 保存预测结果
#     predictions = np.array(risk_probabilities)
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('TTT_similarities_end.csv', index=False)
#
#     t2 = time.time()
#     print(f'Prediction process time: {t2 - t1:.2f} seconds')
"改为transformer+LSTM,23+10列"    "测试0"
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler  # 导入 MinMaxScaler
#
# warnings.filterwarnings('ignore')
#
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
#
# def load_data(file_path):
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#
#     print(f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {FN / (TP + FN):.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {FP / (FP + TN):.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
#
# class SimplifiedDPFIN(nn.Module):
#     def __init__(self, static_dim=23, dynamic_dim=10, d_model=64, nhead=4):
#         super(SimplifiedDPFIN, self).__init__()
#         self.d_model = d_model
#         self.dynamic_dim = dynamic_dim
#
#         # 静态路径：Transformer
#         self.static_proj = nn.Linear(static_dim, d_model)
#         self.transformer = nn.TransformerEncoder(
#             nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2048, dropout=0.1, batch_first=True),
#             num_layers=2
#         )
#
#         # 动态路径：LSTM
#         self.lstm = nn.LSTM(input_size=dynamic_dim, hidden_size=d_model, num_layers=2, batch_first=True, bidirectional=True)
#         self.lstm_proj = nn.Linear(d_model * 2, d_model)
#
#         # 交叉注意力
#         self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
#
#         # 最终分类器
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model * 2, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(d_model, 2)
#         )
#
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, dynamic_sequence, static_features):
#         # 静态路径 (Transformer)
#         s = self.static_proj(static_features)  # (B, static_dim) -> (B, d_model)
#         s = self.transformer(s.unsqueeze(1)).squeeze(1)  # (B, d_model)
#
#         # 动态路径 (LSTM)
#         d_seq, _ = self.lstm(dynamic_sequence)
#         d_seq = self.lstm_proj(d_seq[:, -1, :])  # 使用最后一个时间步的隐藏状态
#
#         # 交叉注意力
#         cross_attn_out, _ = self.cross_attn(
#             query=s.unsqueeze(1),
#             key=d_seq.unsqueeze(1),
#             value=d_seq.unsqueeze(1)
#         )
#         cross_attn_out = cross_attn_out.squeeze(1)
#
#         # 特征融合
#         fused = torch.cat([s, cross_attn_out], dim=1)
#
#         # 分类
#         logits = self.classifier(fused)
#
#         return logits
#
#
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 23].values  # 23列特征
#     rainfall_seq_features = data.iloc[:, 4 + 23:4 + 23 + 10].values  # 10列降雨数值特征
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         if env_scaler is not None and hasattr(env_scaler, 'data_min_') and hasattr(env_scaler, 'data_max_'):
#             existing_min_env = env_scaler.data_min_
#             existing_max_env = env_scaler.data_max_
#             current_min_env = np.min(static_env_features, axis=0)
#             current_max_env = np.max(static_env_features, axis=0)
#             combined_min_env = np.minimum(existing_min_env, current_min_env)
#             combined_max_env = np.maximum(existing_max_env, current_max_env)
#             env_scaler.data_min_ = combined_min_env
#             env_scaler.data_max_ = combined_max_env
#         else:
#             env_scaler = MinMaxScaler()
#             env_scaler.fit(static_env_features)
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#         if seq_scaler is not None and hasattr(seq_scaler, 'data_min_') and hasattr(seq_scaler, 'data_max_'):
#             existing_min_seq = seq_scaler.data_min_
#             existing_max_seq = seq_scaler.data_max_
#             current_min_seq = np.min(rainfall_seq_features, axis=0)
#             current_max_seq = np.max(rainfall_seq_features, axis=0)
#             combined_min_seq = np.minimum(existing_min_seq, current_min_seq)
#             combined_max_seq = np.maximum(existing_max_seq, current_max_seq)
#             seq_scaler.data_min_ = combined_min_seq
#             seq_scaler.data_max_ = combined_max_seq
#         else:
#             seq_scaler = MinMaxScaler()
#             seq_scaler.fit(rainfall_seq_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_seq_scaled, y, env_scaler, seq_scaler
#
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
#
#
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     print(f"🚀 Starting training of Modified DPFIN and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     static_env_scaled, rainfall_seq_scaled, y_combined, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train_count = int(len(pos_data) * 0.7)
#     neg_train_count = int(len(neg_data) * 0.7)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, seq_scaler, fit_to_data=False)
#
#     sequence_length = 10
#     feature_per_step = 1
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, sequence_length, feature_per_step)
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, sequence_length, feature_per_step)
#
#     train_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_train, dtype=torch.float32),
#         torch.tensor(static_env_train, dtype=torch.float32),
#         torch.tensor(y_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_env_test, dtype=torch.float32),
#         torch.tensor(y_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim = rainfall_seq_train.shape[1]
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=1,
#         d_model=96,
#         nhead=4,
#     ).to(device)
#
#     if verbose:
#         print(f"Number of parameters in Modified DPFIN: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#
#     best_f1 = 0
#     best_metrics = {}
#     patience = 10
#     patience_counter = 0
#
#     for epoch in range(150):
#         model.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#
#             optimizer.zero_grad()
#             logits = model(seq_batch, static_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#
#             total_loss += loss.item()
#
#         if epoch % 5 == 0 or not verbose:
#             model.eval()
#             y_true = []
#             y_pred = []
#             y_prob = []
#             with torch.no_grad():
#                 for seq_batch, static_batch, targets in test_loader:
#                     seq_batch = seq_batch.to(device)
#                     static_batch = static_batch.to(device)
#                     targets = targets.to(device)
#
#                     logits = model(seq_batch, static_batch)
#                     probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                     predicted = (probabilities[:, 1] >= 0.6).astype(int)
#                     y_true.extend(targets.cpu().numpy())
#                     y_pred.extend(predicted)
#                     y_prob.extend(probabilities[:, 1])
#
#             f1 = f1_score(y_true, y_pred)
#             auc = roc_auc_score(y_true, y_prob)
#             precision = precision_score(y_true, y_pred)
#             recall = recall_score(y_true, y_pred)
#             accuracy = accuracy_score(y_true, y_pred)
#             current_metrics = {
#                 'f1': f1,
#                 'auc': auc,
#                 'precision': precision,
#                 'recall': recall,
#                 'accuracy': accuracy
#             }
#
#             if verbose and epoch % 5 == 0:
#                 _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#             if f1 > best_f1:
#                 best_f1 = f1
#                 best_metrics = current_metrics.copy()
#                 patience_counter = 0
#                 torch.save(model.state_dict(), f'modified_dpfin_best_{random_seed}.pth')
#                 if verbose:
#                     print(f"★ New best model (Epoch {epoch}): F1={best_f1:.4f}, AUC={auc:.4f}")
#             else:
#                 patience_counter += 1
#
#             if verbose and epoch % 15 == 0:
#                 print(f"Epoch {epoch}: Loss={total_loss / len(train_loader):.4f}, F1={f1:.4f}, AUC={auc:.4f}")
#
#         scheduler.step()
#
#         if patience_counter >= patience:
#             if verbose:
#                 print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#
#     return best_metrics
#
#
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # 设置环境变量以捕获CUDA错误
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#
#     prediction_data = load_data(prediction_file_path)
#     prediction_data_with_dummy_label = prediction_data.copy()
#     prediction_data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data_with_dummy_label,
#         env_scaler=env_scaler,
#         seq_scaler=seq_scaler,
#         fit_to_data=False
#     )
#
#     if static_env_pred.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Prediction dimension: {static_env_pred.shape[1]}")
#
#     sequence_length = 10
#     feature_per_step = 1
#     rainfall_sequences_pred = rainfall_seq_pred.reshape(-1, sequence_length, feature_per_step)
#
#     pred_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_pred, dtype=torch.float32),
#         torch.tensor(static_env_pred, dtype=torch.float32)
#     )
#     pred_loader = DataLoader(pred_dataset, batch_size=16, shuffle=False)
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=1,
#         d_model=96,
#         nhead=4,
#     ).to(device)
#     model.load_state_dict(torch.load('modified_dpfin_best_42.pth', map_location=device))
#
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in pred_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#
#             logits = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     predictions = np.array(risk_probabilities)
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('modified_similarities_end0.csv', index=False)
#
#     t2 = time.time()
#     print(f'Prediction process time: {t2 - t1:.2f} seconds')

"改进基模型为LSTM+MLP+注意力的多任务学习"   "测试2"
# ------------------------------------------------------------
#  危险性评价：动态 4 列 → Bi-LSTM，静态 19 列 → MLP
# ------------------------------------------------------------
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler
#
# warnings.filterwarnings('ignore')
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
# # ---------------- 工具函数 ----------------
# def load_data(file_path):
#     return pd.read_csv(file_path, encoding='gbk')
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     df = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
#     FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
#     TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
#     FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()
#
#     precision = TP / (TP + FP) if (TP + FP) else 0
#     recall = TP / (TP + FN) if (TP + FN) else 0
#     f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
#     accuracy = (TP + TN) / len(df)
#     miss_rate = FN / (TP + FN) if (TP + FN) else 0
#     false_alarm = FP / (FP + TN) if (FP + TN) else 0
#
#     print(f"\n[类别分布] 正样本: {(df['label'] == 1).sum()}, 负样本: {(df['label'] == 0).sum()}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率: {accuracy:.2%}  精确率: {precision:.2%}  召回率: {recall:.2%}  F1: {f1:.2%}")
#     print(f"漏报率: {miss_rate:.2%}  误报率: {false_alarm:.2%}")
#     return dict(accuracy=accuracy, precision=precision, recall=recall, f1=f1,
#                 miss_rate=miss_rate, false_alarm=false_alarm)
#
# # ---------------- 模型：Bi-LSTM + MLP ----------------
# class SimplifiedDPFIN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=4, hidden=96  ):
#         super().__init__()
#         # 静态 19 列 → MLP
#         self.static_mlp = nn.Sequential(
#             nn.Linear(static_dim, 128),
#             nn.ReLU(),
#             nn.Dropout(0.2),
#             nn.Linear(128, hidden)
#         )
#
#         # 动态 4 列 → Bi-LSTM
#         self.lstm = nn.LSTM(input_size=dynamic_dim,
#                             hidden_size=hidden,
#                             num_layers=2,
#                             batch_first=True,
#                             bidirectional=True)
#         self.lstm_proj = nn.Linear(hidden * 2, hidden)
#
#         # 交叉注意力
#         self.cross_attn = nn.MultiheadAttention(hidden, num_heads=4,
#                                                 dropout=0.1, batch_first=True)
#
#         # 可学习融合权重
#         self.fusion_w = nn.Parameter(torch.tensor([0.5, 0.5]))
#
#         # 分类器
#         self.classifier = nn.Sequential(
#             nn.Linear(hidden * 2, hidden),
#             nn.LayerNorm(hidden),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(hidden, 2)
#         )
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             nn.init.xavier_uniform_(module.weight)
#             if module.bias is not None:
#                 nn.init.zeros_(module.bias)
#
#     def forward(self, dynamic_seq, static_feat):
#         # 静态 MLP
#         s = self.static_mlp(static_feat)                     # (B, hidden)
#
#         # 动态 Bi-LSTM
#         lstm_out, _ = self.lstm(dynamic_seq)                 # (B, T, 2*hidden)
#         d = self.lstm_proj(lstm_out[:, -1, :])               # (B, hidden)
#
#         # 交叉注意力
#         cross, _ = self.cross_attn(query=s.unsqueeze(1),
#                                    key=d.unsqueeze(1),
#                                    value=d.unsqueeze(1))
#         cross = cross.squeeze(1)                             # (B, hidden)
#
#         # 融合
#         w = torch.softmax(self.fusion_w, dim=0)
#         fused = torch.cat([w[0] * s, w[1] * cross], dim=1)   # (B, 2*hidden)
#
#         return self.classifier(fused)
#
# # ---------------- 数据预处理（与原脚本完全一致） ----------------
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#     static_env = data.iloc[:, 4:4 + 19].values          # 19 列静态
#     rainfall   = data.iloc[:, 4 + 23:4 + 23 + 4].values # 4 列动态
#
#     static_env = np.nan_to_num(static_env, nan=0.0)
#     rainfall   = np.nan_to_num(rainfall,   nan=0.0)
#
#     if fit_to_data:
#         env_scaler = env_scaler or MinMaxScaler()
#         env_scaler.fit(static_env)
#         seq_scaler = seq_scaler or MinMaxScaler()
#         seq_scaler.fit(rainfall)
#
#     static_env = env_scaler.transform(static_env)
#     rainfall   = seq_scaler.transform(rainfall)
#     return static_env.astype(np.float32), rainfall.astype(np.float32), y, env_scaler, seq_scaler
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     with open(f'scalers_{random_seed}.pkl', 'wb') as f:
#         pickle.dump(dict(env_scaler=env_scaler,
#                          seq_scaler=seq_scaler,
#                          static_dim=static_dim,
#                          seq_dim=seq_dim), f)
#
# def load_scalers(random_seed=42):
#     with open(f'scalers_{random_seed}.pkl', 'rb') as f:
#         d = pickle.load(f)
#     return d['env_scaler'], d['seq_scaler'], d['static_dim'], d['seq_dim']
#
# # ---------------- 训练 & 预测（与原脚本完全一致） ----------------
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     static_env_scaled, rainfall_seq_scaled, _, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train = int(len(pos_data) * 0.7)
#     neg_train = int(len(neg_data) * 0.7)
#     train_df = pd.concat([pos_data.iloc[:pos_train], neg_data.iloc[:neg_train]], ignore_index=True)
#     test_df  = pd.concat([pos_data.iloc[pos_train:], neg_data.iloc[neg_train:]], ignore_index=True)
#     y_train = np.concatenate([np.ones(pos_train), np.zeros(neg_train)])
#     y_test  = np.concatenate([np.ones(len(pos_data) - pos_train),
#                               np.zeros(len(neg_data) - neg_train)])
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_df, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test,  rainfall_seq_test,  _, _, _ = enhanced_preprocess_data(
#         test_df,  env_scaler, seq_scaler, fit_to_data=False)
#
#     rainfall_train = rainfall_seq_train.reshape(-1, 1, 4)
#     rainfall_test  = rainfall_seq_test.reshape(-1, 1, 4)
#
#     train_loader = DataLoader(
#         TensorDataset(torch.tensor(rainfall_train, dtype=torch.float32),
#                       torch.tensor(static_env_train, dtype=torch.float32),
#                       torch.tensor(y_train, dtype=torch.long)),
#         batch_size=16, shuffle=True)
#     test_loader = DataLoader(
#         TensorDataset(torch.tensor(rainfall_test, dtype=torch.float32),
#                       torch.tensor(static_env_test,  dtype=torch.float32),
#                       torch.tensor(y_test,  dtype=torch.long)),
#         batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim    = 4
#
#     model = SimplifiedDPFIN(static_dim=static_dim,
#                             dynamic_dim=seq_dim,
#                             hidden=96).to(device)
#     if verbose:
#         print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=2e-3, epochs=120,
#         steps_per_epoch=len(train_loader), pct_start=0.3)
#
#     best_f1 = 0.0
#     patience_cnt = 0
#     best_metrics = None        # 用于缓存真正最佳模型的指标
#
#     for epoch in range(200):
#         # ---------- 训练 ----------
#         model.train()
#         for seq, static, y in train_loader:
#             seq, static, y = seq.to(device), static.to(device), y.to(device)
#             optimizer.zero_grad()
#             loss = criterion(model(seq, static), y)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()
#         scheduler.step()
#
#         # ---------- 评估 ----------
#         model.eval()
#         y_true, y_pred, y_prob = [], [], []
#         with torch.no_grad():
#             for seq, static, y in test_loader:
#                 seq, static = seq.to(device), static.to(device)
#                 logits = model(seq, static)
#                 probs = torch.softmax(logits, dim=1).cpu().numpy()
#                 preds = (probs[:, 1] >= 0.6).astype(int)
#                 y_true.extend(y.numpy())
#                 y_pred.extend(preds)
#                 y_prob.extend(probs[:, 1])
#
#         cur_metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#         # ---------- 打印当前指标 ----------
#         print(f"\n【Epoch {epoch:03d} 当前指标】 "
#               f"F1={cur_metrics['f1']:.4f}  "
#               f"Precision={cur_metrics['precision']:.4f}  "
#               f"Recall={cur_metrics['recall']:.4f}  "
#               f"Accuracy={cur_metrics['accuracy']:.4f}")
#
#         # ---------- 早停 & 保存 ----------
#         if cur_metrics['f1'] > best_f1:
#             best_f1 = cur_metrics['f1']
#             patience_cnt = 0
#             torch.save(model.state_dict(), f'modified_dpfin_best_{random_seed}.pth')
#             best_metrics = cur_metrics        # 缓存最佳指标
#         else:
#             patience_cnt += 1
#
#         if patience_cnt >= 20:
#             print("Early stop.")
#             break
#
#     # ---------- 训练结束后一次性打印最佳模型指标 ----------
#     if best_metrics is not None:
#         print("\n===== 最佳模型评估指标 =====")
#         print(f"F1 Score: {best_metrics['f1']:.4f}")
#         print(f"Precision: {best_metrics['precision']:.4f}")
#         print(f"Recall: {best_metrics['recall']:.4f}")
#         print(f"Accuracy: {best_metrics['accuracy']:.4f}")
#         print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
#         print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#     return best_f1
#
# # ---------------- 主入口 ----------------
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
#     t1 = time.time()
#     _ = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#     pred_df = load_data('20240526_prediction_samples.csv')
#     pred_df.insert(0, 'dummy_label', 0)
#
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         pred_df, env_scaler=env_scaler, seq_scaler=seq_scaler, fit_to_data=False)
#
#     rainfall_pred = rainfall_seq_pred.reshape(-1, 1, 4)
#     pred_loader = DataLoader(
#         TensorDataset(torch.tensor(rainfall_pred, dtype=torch.float32),
#                       torch.tensor(static_env_pred, dtype=torch.float32)),
#         batch_size=16, shuffle=False)
#
#     model = SimplifiedDPFIN(static_dim=static_dim,
#                             dynamic_dim=4,
#                             hidden=96).to(device)
#     model.load_state_dict(torch.load('modified_dpfin_best_42.pth', map_location=device))
#     model.eval()
#
#     risk_probs = []
#     with torch.no_grad():
#         for seq, static in pred_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits = model(seq, static)
#             risk_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
#
#     pd.DataFrame(np.array(risk_probs), columns=['similarity']).to_csv(
#         'modified_similarities_end.csv', index=False)
#     print(f"Prediction done in {time.time() - t1:.2f}s")
"分为二阶段学习，一阶段易发性+降雨特征构成二阶段"    "测试3"
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler
#
# warnings.filterwarnings('ignore')
#
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
# def load_data(file_path):
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#     miss_rate = FN / (TP + FN) if (TP + FN) > 0 else 0
#     false_alarm = FP / (FP + TN) if (FP + TN) > 0 else 0
#
#     print(f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {miss_rate:.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {false_alarm:.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
#     return {
#         'accuracy': accuracy,
#         'precision': precision,
#         'recall': recall,
#         'f1': f1,
#         'miss_rate': miss_rate,
#         'false_alarm': false_alarm
#     }
#
# # Stage 1: Static Feature Extraction
# class StaticFeatureExtractor(nn.Module):
#     def __init__(self, static_dim=19, hidden_dim=64):
#         super(StaticFeatureExtractor, self).__init__()
#         self.static_dim = static_dim
#         self.static_mlp = nn.Sequential(
#             nn.Linear(static_dim, 128),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(128, hidden_dim)
#         )
#
#     def forward(self, static_features):
#         return self.static_mlp(static_features)
#
# # Stage 2: Dynamic Feature Fusion and Final Prediction
# class DynamicFeatureFusion(nn.Module):
#     def __init__(self, static_hidden_dim=64, dynamic_dim=4, hidden_dim=64):
#         super(DynamicFeatureFusion, self).__init__()
#         self.dynamic_dim = dynamic_dim
#         self.static_hidden_dim = static_hidden_dim
#
#         self.dynamic_mlp = nn.Sequential(
#             nn.Linear(dynamic_dim, 128),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(128, hidden_dim)
#         )
#
#         self.fusion_mlp = nn.Sequential(
#             nn.Linear(hidden_dim + static_hidden_dim, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(hidden_dim, 2)
#         )
#
#     def forward(self, dynamic_sequence, static_features):
#         X2 = self.dynamic_mlp(dynamic_sequence)
#         fused = torch.cat([static_features, X2], dim=1)
#         output = self.fusion_mlp(fused)
#         return output
#
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 19].values
#     rainfall_seq_features = data.iloc[:, 4 + 19:4 + 23].values
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         if env_scaler is not None and hasattr(env_scaler, 'data_min_') and hasattr(env_scaler, 'data_max_'):
#             existing_min_env = env_scaler.data_min_
#             existing_max_env = env_scaler.data_max_
#             current_min_env = np.min(static_env_features, axis=0)
#             current_max_env = np.max(static_env_features, axis=0)
#             combined_min_env = np.minimum(existing_min_env, current_min_env)
#             combined_max_env = np.maximum(existing_max_env, current_max_env)
#             env_scaler.data_min_ = combined_min_env
#             env_scaler.data_max_ = combined_max_env
#         else:
#             env_scaler = MinMaxScaler()
#             env_scaler.fit(static_env_features)
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#         if seq_scaler is not None and hasattr(seq_scaler, 'data_min_') and hasattr(seq_scaler, 'data_max_'):
#             existing_min_seq = seq_scaler.data_min_
#             existing_max_seq = seq_scaler.data_max_
#             current_min_seq = np.min(rainfall_seq_features, axis=0)
#             current_max_seq = np.max(rainfall_seq_features, axis=0)
#             combined_min_seq = np.minimum(existing_min_seq, current_min_seq)
#             combined_max_seq = np.maximum(existing_max_seq, current_max_seq)
#             seq_scaler.data_min_ = combined_min_seq
#             seq_scaler.data_max_ = combined_max_seq
#         else:
#             seq_scaler = MinMaxScaler()
#             seq_scaler.fit(rainfall_seq_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_seq_scaled, y, env_scaler, seq_scaler
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
# def train_two_stage_model(random_seed=42, verbose=True):
#     print(f"Starting training of Two-Stage Model and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#     static_env_scaled, rainfall_seq_scaled, y_combined, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train_count = int(len(pos_data) * 0.7)
#     neg_train_count = int(len(neg_data) * 0.7)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, seq_scaler, fit_to_data=False)
#
#     min_samples_train = min(rainfall_seq_train.shape[0], static_env_train.shape[0], len(y_train))
#     min_samples_test = min(rainfall_seq_test.shape[0], static_env_test.shape[0], len(y_test))
#
#     rainfall_seq_train = rainfall_seq_train[:min_samples_train]
#     static_env_train = static_env_train[:min_samples_train]
#     y_train = y_train[:min_samples_train]
#
#     rainfall_seq_test = rainfall_seq_test[:min_samples_test]
#     static_env_test = static_env_test[:min_samples_test]
#     y_test = y_test[:min_samples_test]
#
#     rainfall_seq_train_tensor = torch.tensor(rainfall_seq_train, dtype=torch.float32)
#     rainfall_seq_test_tensor = torch.tensor(rainfall_seq_test, dtype=torch.float32)
#
#     if len(rainfall_seq_train_tensor.shape) == 2:
#         rainfall_seq_train_tensor = rainfall_seq_train_tensor.unsqueeze(1)
#     if len(rainfall_seq_test_tensor.shape) == 2:
#         rainfall_seq_test_tensor = rainfall_seq_test_tensor.unsqueeze(1)
#
#     train_dataset = TensorDataset(
#         rainfall_seq_train_tensor,
#         torch.tensor(static_env_train, dtype=torch.float32),
#         torch.tensor(y_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         rainfall_seq_test_tensor,
#         torch.tensor(static_env_test, dtype=torch.float32),
#         torch.tensor(y_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim = rainfall_seq_train.shape[1] if len(rainfall_seq_train.shape) > 1 else 1
#
#     # Stage 1: Train the static feature extractor
#     static_extractor = StaticFeatureExtractor(static_dim=static_dim).to(device)
#     optimizer_stage1 = optim.AdamW(static_extractor.parameters(), lr=0.001, weight_decay=0.02)
#     criterion_stage1 = nn.MSELoss()
#
#     for epoch in range(10):
#         static_extractor.train()
#         total_loss = 0
#         for _, static_batch, _ in train_loader:
#             static_batch = static_batch.to(device)
#
#             optimizer_stage1.zero_grad()
#             embeddings = static_extractor(static_batch)
#             loss = criterion_stage1(embeddings, embeddings.detach())  # Dummy self-reconstruction loss
#             loss.backward()
#             optimizer_stage1.step()
#
#             total_loss += loss.item()
#
#         if verbose:
#             print(f"Stage 1 - Epoch {epoch}, Loss: {total_loss / len(train_loader):.4f}")
#
#     # Save Stage 1 model
#     torch.save(static_extractor.state_dict(), f'static_extractor_{random_seed}.pth')
#
#     # Stage 2: Train the dynamic feature fusion module
#     dynamic_fusion = DynamicFeatureFusion(static_hidden_dim=64, dynamic_dim=seq_dim).to(device)
#
#     optimizer_stage2 = optim.AdamW(dynamic_fusion.parameters(), lr=0.001, weight_decay=0.02)
#     criterion_stage2 = nn.CrossEntropyLoss()
#
#     best_f1 = 0
#     best_metrics = {}
#     patience = 20
#     patience_counter = 0
#
#     for epoch in range(200):
#         dynamic_fusion.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#
#             optimizer_stage2.zero_grad()
#
#             # Get static features from the pre-trained extractor
#             with torch.no_grad():
#                 static_features = static_extractor(static_batch)
#
#             # Fuse dynamic and static features
#             logits = dynamic_fusion(seq_batch.squeeze(1), static_features)
#             loss = criterion_stage2(logits, targets)
#             loss.backward()
#             optimizer_stage2.step()
#
#             total_loss += loss.item()
#
#         dynamic_fusion.eval()
#         y_true = []
#         y_pred = []
#         y_prob = []
#         with torch.no_grad():
#             for seq_batch, static_batch, targets in test_loader:
#                 seq_batch = seq_batch.to(device)
#                 static_batch = static_batch.to(device)
#                 targets = targets.to(device)
#
#                 static_features = static_extractor(static_batch)
#                 logits = dynamic_fusion(seq_batch.squeeze(1), static_features)
#                 probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                 predicted = (probabilities[:, 1] >= 0.6).astype(int)
#                 y_true.extend(targets.cpu().numpy())
#                 y_pred.extend(predicted)
#                 y_prob.extend(probabilities[:, 1])
#
#         print(f"\n===== Epoch {epoch} 当前指标水平 =====")
#         report_metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#         if report_metrics['f1'] > best_f1:
#             best_f1 = report_metrics['f1']
#             best_metrics = report_metrics.copy()
#             patience_counter = 0
#             torch.save(dynamic_fusion.state_dict(), f'dynamic_fusion_best_{random_seed}.pth')
#             print(f"New best model (Epoch {epoch}): F1={best_f1:.4f}")
#         else:
#             patience_counter += 1
#
#         if patience_counter >= patience:
#             print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#
#     print("\n===== 最佳模型评估指标 =====")
#     print(f"F1 Score: {best_metrics['f1']:.4f}")
#     print(f"Precision: {best_metrics['precision']:.4f}")
#     print(f"Recall: {best_metrics['recall']:.4f}")
#     print(f"Accuracy: {best_metrics['accuracy']:.4f}")
#     print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
#     print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#     return best_metrics
#
# def predict_with_two_stage_model(random_seed=42):
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(random_seed)
#     prediction_file_path = '20240526_prediction_samples.csv'
#
#     prediction_data = load_data(prediction_file_path)
#     prediction_data_with_dummy_label = prediction_data.copy()
#     prediction_data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data_with_dummy_label,
#         env_scaler=env_scaler,
#         seq_scaler=seq_scaler,
#         fit_to_data=False
#     )
#
#     if static_env_pred.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Prediction dimension: {static_env_pred.shape[1]}")
#
#     rainfall_seq_pred_tensor = torch.tensor(rainfall_seq_pred, dtype=torch.float32)
#     if len(rainfall_seq_pred_tensor.shape) == 2:
#         rainfall_seq_pred_tensor = rainfall_seq_pred_tensor.unsqueeze(1)
#
#     pred_dataset = TensorDataset(
#         rainfall_seq_pred_tensor,
#         torch.tensor(static_env_pred, dtype=torch.float32)
#     )
#     pred_loader = DataLoader(pred_dataset, batch_size=16, shuffle=False)
#
#     # Load Stage 1 and Stage 2 models
#     static_extractor = StaticFeatureExtractor(static_dim=static_dim).to(device)
#     static_extractor.load_state_dict(torch.load(f'static_extractor_{random_seed}.pth', map_location=device))
#
#     dynamic_fusion = DynamicFeatureFusion(static_hidden_dim=64, dynamic_dim=seq_dim).to(device)
#     dynamic_fusion.load_state_dict(torch.load(f'dynamic_fusion_best_{random_seed}.pth', map_location=device))
#
#     dynamic_fusion.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in pred_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#
#             # Get static features
#             static_features = static_extractor(static_batch)
#
#             # Fuse and predict
#             logits = dynamic_fusion(seq_batch.squeeze(1), static_features)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     predictions = np.array(risk_probabilities)
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('modified_similarities_end2.csv', index=False)
#     print("Predictions saved to modified_similarities_end2.csv")
#
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
#     t1 = time.time()
#     train_result = train_two_stage_model(random_seed=42, verbose=True)
#     predict_with_two_stage_model(random_seed=42)
#     t2 = time.time()
#     print(f'整个过程耗时: {t2 - t1:.2f} seconds')
"改为transformer+transformer,直接用4列降雨二阶量构建第二分支，平衡分支输出与权重,权重和为1,hazard" "测试4"
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler  # 导入 MinMaxScaler
#
# warnings.filterwarnings('ignore')
#
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
#
# def load_data(file_path):
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#     miss_rate = FN / (TP + FN) if (TP + FN) > 0 else 0
#     false_alarm = FP / (FP + TN) if (FP + TN) > 0 else 0
#
#     print(
#         f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {miss_rate:.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {false_alarm:.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
#     return {
#         'accuracy': accuracy,
#         'precision': precision,
#         'recall': recall,
#         'f1': f1,
#         'miss_rate': miss_rate,
#         'false_alarm': false_alarm
#     }
#
#
# class SimplifiedDPFIN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=4, d_model=64, nhead=4, transformer_layers=2):
#         super(SimplifiedDPFIN, self).__init__()
#         self.d_model = d_model
#         self.dynamic_dim = dynamic_dim
#
#         # 静态路径：Transformer
#         self.static_proj = nn.Linear(static_dim, d_model)
#         self.transformer_encoder = nn.TransformerEncoder(
#             nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2048, dropout=0.1,
#                                        batch_first=True),
#             num_layers=2
#         )
#
#         # 动态路径：Transformer
#         self.dynamic_proj = nn.Linear(dynamic_dim, d_model)
#         self.transformer_decoder = nn.TransformerEncoder(
#             nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2048, dropout=0.1,
#                                        batch_first=True),
#             num_layers=transformer_layers
#         )
#
#         # 交叉注意力
#         self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
#
#         # 特征融合权重（新增）
#         self.fusion_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
#
#         # 最终分类器
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model * 2, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(d_model, 2)
#         )
#
#         self.apply(self._init_weights)
#         self.sigmoid = nn.Sigmoid()
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, dynamic_sequence, static_features):
#         # 静态路径 (Transformer)
#         s = self.static_proj(static_features)  # (B, static_dim) -> (B, d_model)
#         s = self.transformer_encoder(s.unsqueeze(1)).squeeze(1)  # (B, d_model)
#         s = self.sigmoid(s)  # 静态路径输出范围限制在0~1之间
#
#         # 动态路径 (Transformer)
#         d_seq = self.dynamic_proj(dynamic_sequence)
#         d_seq = self.transformer_decoder(d_seq)
#         d_seq = d_seq[:, -1, :]  # 取最后一个时间步的输出
#         d_seq = self.sigmoid(d_seq)  # 动态路径输出范围限制在0~1之间
#
#         # 交叉注意力
#         cross_attn_out, _ = self.cross_attn(
#             query=s.unsqueeze(1),
#             key=d_seq.unsqueeze(1),
#             value=d_seq.unsqueeze(1)
#         )
#         cross_attn_out = cross_attn_out.squeeze(1)
#
#         # 特征融合（使用softmax归一化权重，权重和为1）
#         weights = torch.softmax(self.fusion_weights, dim=0)
#         fused = torch.cat([weights[0] * s, weights[1] * cross_attn_out], dim=1)
#
#         # 分类
#         logits = self.classifier(fused)
#
#         return logits
#
#
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#
#     # 静态特征从4开始，共19列
#     static_env_features = data.iloc[:, 4:4 + 19].values
#
#     # 动态特征从4 + 19开始，共4列（二阶降雨特征）
#     rainfall_seq_features = data.iloc[:, 4 + 19:4 + 19 + 4].values
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         if env_scaler is not None and hasattr(env_scaler, 'data_min_') and hasattr(env_scaler, 'data_max_'):
#             existing_min_env = env_scaler.data_min_
#             existing_max_env = env_scaler.data_max_
#             current_min_env = np.min(static_env_features, axis=0)
#             current_max_env = np.max(static_env_features, axis=0)
#             combined_min_env = np.minimum(existing_min_env, current_min_env)
#             combined_max_env = np.maximum(existing_max_env, current_max_env)
#             env_scaler.data_min_ = combined_min_env
#             env_scaler.data_max_ = combined_max_env
#         else:
#             env_scaler = MinMaxScaler()
#             env_scaler.fit(static_env_features)
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#         if seq_scaler is not None and hasattr(seq_scaler, 'data_min_') and hasattr(seq_scaler, 'data_max_'):
#             existing_min_seq = seq_scaler.data_min_
#             existing_max_seq = seq_scaler.data_max_
#             current_min_seq = np.min(rainfall_seq_features, axis=0)
#             current_max_seq = np.max(rainfall_seq_features, axis=0)
#             combined_min_seq = np.minimum(existing_min_seq, current_min_seq)
#             combined_max_seq = np.maximum(existing_max_seq, current_max_seq)
#             seq_scaler.data_min_ = combined_min_seq
#             seq_scaler.data_max_ = combined_max_seq
#         else:
#             seq_scaler = MinMaxScaler()
#             seq_scaler.fit(rainfall_seq_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_seq_scaled, y, env_scaler, seq_scaler
#
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
#
#
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     print(f"Starting training of Modified DPFIN and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     static_env_scaled, rainfall_seq_scaled, y_combined, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train_count = int(len(pos_data) * 0.7)
#     neg_train_count = int(len(neg_data) * 0.7)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, seq_scaler, fit_to_data=False)
#
#     # 确保所有张量的样本数量一致
#     min_samples_train = min(rainfall_seq_train.shape[0], static_env_train.shape[0], len(y_train))
#     min_samples_test = min(rainfall_seq_test.shape[0], static_env_test.shape[0], len(y_test))
#
#     rainfall_seq_train = rainfall_seq_train[:min_samples_train]
#     static_env_train = static_env_train[:min_samples_train]
#     y_train = y_train[:min_samples_train]
#
#     rainfall_seq_test = rainfall_seq_test[:min_samples_test]
#     static_env_test = static_env_test[:min_samples_test]
#     y_test = y_test[:min_samples_test]
#
#     # 将动态特征数据转换为张量
#     rainfall_seq_train_tensor = torch.tensor(rainfall_seq_train, dtype=torch.float32)
#     rainfall_seq_test_tensor = torch.tensor(rainfall_seq_test, dtype=torch.float32)
#
#     # 确保动态特征数据的形状为 [batch_size, sequence_length, feature_dim]
#     if len(rainfall_seq_train_tensor.shape) == 2:
#         rainfall_seq_train_tensor = rainfall_seq_train_tensor.unsqueeze(1)  # 添加 sequence_length 维度
#     if len(rainfall_seq_test_tensor.shape) == 2:
#         rainfall_seq_test_tensor = rainfall_seq_test_tensor.unsqueeze(1)  # 添加 sequence_length 维度
#
#     train_dataset = TensorDataset(
#         rainfall_seq_train_tensor,
#         torch.tensor(static_env_train, dtype=torch.float32),
#         torch.tensor(y_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         rainfall_seq_test_tensor,
#         torch.tensor(static_env_test, dtype=torch.float32),
#         torch.tensor(y_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim = rainfall_seq_train.shape[1] if len(rainfall_seq_train.shape) > 1 else 1
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=seq_dim,  # 动态特征维度
#         d_model=96,
#         nhead=4,
#     ).to(device)
#
#     if verbose:
#         print(f"Number of parameters in Modified DPFIN: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#
#     best_f1 = 0
#     best_metrics = {}
#     best_fusion_weights = None  # 用于保存最佳模型的融合权重
#     patience = 10
#     patience_counter = 0
#
#     for epoch in range(150):
#         model.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#
#             optimizer.zero_grad()
#             logits = model(seq_batch, static_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#
#             total_loss += loss.item()
#
#         model.eval()
#         y_true = []
#         y_pred = []
#         y_prob = []
#         with torch.no_grad():
#             for seq_batch, static_batch, targets in test_loader:
#                 seq_batch = seq_batch.to(device)
#                 static_batch = static_batch.to(device)
#                 targets = targets.to(device)
#
#                 logits = model(seq_batch, static_batch)
#                 probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                 predicted = (probabilities[:, 1] >= 0.6).astype(int)
#                 y_true.extend(targets.cpu().numpy())
#                 y_pred.extend(predicted)
#                 y_prob.extend(probabilities[:, 1])
#
#         # 使用自定义的_generate_pi_transformer_report计算指标
#         print(f"\n===== Epoch {epoch} 当前指标水平 =====")
#         report_metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#         # 打印当前的融合权重
#         weights = torch.softmax(model.fusion_weights, dim=0)
#         print(f"Feature Fusion Weights - w1 (Static Transformer): {weights[0].item():.4f}, w2 (Dynamic Transformer): {weights[1].item():.4f}")
#
#         # 如果当前F1高于最佳F1，则保存模型和融合权重
#         if report_metrics['f1'] > best_f1:
#             best_f1 = report_metrics['f1']
#             best_metrics = report_metrics.copy()
#             best_fusion_weights = {'w1': weights[0].item(), 'w2': weights[1].item()}  # 保存当前融合权重
#             patience_counter = 0
#             torch.save(model.state_dict(), f'modified_dpfin_best_{random_seed}.pth')
#             print(f"New best model (Epoch {epoch}): F1={best_f1:.4f}")
#         else:
#             patience_counter += 1
#
#         if patience_counter >= patience:
#             print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#
#         scheduler.step()
#
#     print("\n===== 最佳模型评估指标 =====")
#     print(f"F1 Score: {best_metrics['f1']:.4f}")
#     print(f"Precision: {best_metrics['precision']:.4f}")
#     print(f"Recall: {best_metrics['recall']:.4f}")
#     print(f"Accuracy: {best_metrics['accuracy']:.4f}")
#     print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
#     print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
#
#     # 打印最佳模型的融合权重
#     if best_fusion_weights:
#         print(f"\n===== 最佳模型特征融合权重 =====")
#         print(f"w1 (Static Transformer): {best_fusion_weights['w1']:.4f}")
#         print(f"w2 (Dynamic Transformer): {best_fusion_weights['w2']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#
#     # 将最佳融合权重保存到文件
#     if best_fusion_weights:
#         fusion_weights_path = f'fusion_weights_{random_seed}.pkl'
#         with open(fusion_weights_path, 'wb') as f:
#             pickle.dump(best_fusion_weights, f)
#         print(f"融合权重保存到 {fusion_weights_path}")
#
#     return best_metrics
#
#
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # 设置环境变量以捕获CUDA错误
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#
#     prediction_data = load_data(prediction_file_path)
#     prediction_data_with_dummy_label = prediction_data.copy()
#     prediction_data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data_with_dummy_label,
#         env_scaler=env_scaler,
#         seq_scaler=seq_scaler,
#         fit_to_data=False
#     )
#
#     if static_env_pred.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Prediction dimension: {static_env_pred.shape[1]}")
#
#     # 将动态特征数据转换为张量
#     rainfall_seq_pred_tensor = torch.tensor(rainfall_seq_pred, dtype=torch.float32)
#
#     # 确保动态特征数据的形状为 [batch_size, sequence_length, feature_dim]
#     if len(rainfall_seq_pred_tensor.shape) == 2:
#         rainfall_seq_pred_tensor = rainfall_seq_pred_tensor.unsqueeze(1)  # 添加 sequence_length 维度
#
#     pred_dataset = TensorDataset(
#         rainfall_seq_pred_tensor,
#         torch.tensor(static_env_pred, dtype=torch.float32)
#     )
#     pred_loader = DataLoader(pred_dataset, batch_size=16, shuffle=False)
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=seq_dim,  # 动态特征维度
#         d_model=96,
#         nhead=4,
#     ).to(device)
#     model.load_state_dict(torch.load('modified_dpfin_best_42.pth', map_location=device))
#
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in pred_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#
#             logits = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     predictions = np.array(risk_probabilities)
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('modified_similarities_end.csv', index=False)
#
#     t2 = time.time()
#     print(f'Prediction process time: {t2 - t1:.2f} seconds')
"改为transformer+transformer,根据样本数据调整输入特征尺寸为10，平衡分支输出与权重,权重和为1,hazard1""测试5"
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler  # 导入 MinMaxScaler
#
# warnings.filterwarnings('ignore')
#
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
#
# def load_data(file_path):
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#     miss_rate = FN / (TP + FN) if (TP + FN) > 0 else 0
#     false_alarm = FP / (FP + TN) if (FP + TN) > 0 else 0
#
#     print(
#         f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {miss_rate:.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {false_alarm:.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
#     return {
#         'accuracy': accuracy,
#         'precision': precision,
#         'recall': recall,
#         'f1': f1,
#         'miss_rate': miss_rate,
#         'false_alarm': false_alarm
#     }
#
#
# class SimplifiedDPFIN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=10, d_model=64, nhead=4, transformer_layers=2):
#         super(SimplifiedDPFIN, self).__init__()
#         self.d_model = d_model
#         self.dynamic_dim = dynamic_dim
#
#         # 静态路径：Transformer
#         self.static_proj = nn.Linear(static_dim, d_model)
#         self.transformer_encoder = nn.TransformerEncoder(
#             nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2048, dropout=0.1,
#                                        batch_first=True),
#             num_layers=2
#         )
#
#         # 动态路径：Transformer
#         self.dynamic_proj = nn.Linear(dynamic_dim, d_model)
#         self.transformer_decoder = nn.TransformerEncoder(
#             nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2048, dropout=0.1,
#                                        batch_first=True),
#             num_layers=transformer_layers
#         )
#
#         # 交叉注意力
#         self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
#
#         # 特征融合权重（新增）
#         self.fusion_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
#
#         # 最终分类器
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model * 2, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(d_model, 2)
#         )
#
#         self.apply(self._init_weights)
#         self.sigmoid = nn.Sigmoid()
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, dynamic_sequence, static_features):
#         # 静态路径 (Transformer)
#         s = self.static_proj(static_features)  # (B, static_dim) -> (B, d_model)
#         s = self.transformer_encoder(s.unsqueeze(1)).squeeze(1)  # (B, d_model)
#         s = self.sigmoid(s)  # 静态路径输出范围限制在0~1之间
#
#         # 动态路径 (Transformer)
#         d_seq = self.dynamic_proj(dynamic_sequence)
#         d_seq = self.transformer_decoder(d_seq)
#         d_seq = d_seq[:, -1, :]  # 取最后一个时间步的输出
#         d_seq = self.sigmoid(d_seq)  # 动态路径输出范围限制在0~1之间
#
#         # 交叉注意力
#         cross_attn_out, _ = self.cross_attn(
#             query=s.unsqueeze(1),
#             key=d_seq.unsqueeze(1),
#             value=d_seq.unsqueeze(1)
#         )
#         cross_attn_out = cross_attn_out.squeeze(1)
#
#         # 特征融合（使用softmax归一化权重，权重和为1）
#         weights = torch.softmax(self.fusion_weights, dim=0)
#         fused = torch.cat([weights[0] * s, weights[1] * cross_attn_out], dim=1)
#
#         # 分类
#         logits = self.classifier(fused)
#
#         return logits
#
#
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#
#     # 静态特征从4开始，共19列
#     static_env_features = data.iloc[:, 4:4 + 19].values
#
#     # 动态特征从4 + 23开始，共10列（原始降雨特征）
#     rainfall_seq_features = data.iloc[:, 4 + 23:4 + 23 + 10].values
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         if env_scaler is not None and hasattr(env_scaler, 'data_min_') and hasattr(env_scaler, 'data_max_'):
#             existing_min_env = env_scaler.data_min_
#             existing_max_env = env_scaler.data_max_
#             current_min_env = np.min(static_env_features, axis=0)
#             current_max_env = np.max(static_env_features, axis=0)
#             combined_min_env = np.minimum(existing_min_env, current_min_env)
#             combined_max_env = np.maximum(existing_max_env, current_max_env)
#             env_scaler.data_min_ = combined_min_env
#             env_scaler.data_max_ = combined_max_env
#         else:
#             env_scaler = MinMaxScaler()
#             env_scaler.fit(static_env_features)
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#         if seq_scaler is not None and hasattr(seq_scaler, 'data_min_') and hasattr(seq_scaler, 'data_max_'):
#             existing_min_seq = seq_scaler.data_min_
#             existing_max_seq = seq_scaler.data_max_
#             current_min_seq = np.min(rainfall_seq_features, axis=0)
#             current_max_seq = np.max(rainfall_seq_features, axis=0)
#             combined_min_seq = np.minimum(existing_min_seq, current_min_seq)
#             combined_max_seq = np.maximum(existing_max_seq, current_max_seq)
#             seq_scaler.data_min_ = combined_min_seq
#             seq_scaler.data_max_ = combined_max_seq
#         else:
#             seq_scaler = MinMaxScaler()
#             seq_scaler.fit(rainfall_seq_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_seq_scaled, y, env_scaler, seq_scaler
#
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
#
#
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     print(f"Starting training of Modified DPFIN and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     static_env_scaled, rainfall_seq_scaled, y_combined, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train_count = int(len(pos_data) * 0.7)
#     neg_train_count = int(len(neg_data) * 0.7)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, seq_scaler, fit_to_data=False)
#
#     # 确保所有张量的样本数量一致
#     min_samples_train = min(rainfall_seq_train.shape[0], static_env_train.shape[0], len(y_train))
#     min_samples_test = min(rainfall_seq_test.shape[0], static_env_test.shape[0], len(y_test))
#
#     rainfall_seq_train = rainfall_seq_train[:min_samples_train]
#     static_env_train = static_env_train[:min_samples_train]
#     y_train = y_train[:min_samples_train]
#
#     rainfall_seq_test = rainfall_seq_test[:min_samples_test]
#     static_env_test = static_env_test[:min_samples_test]
#     y_test = y_test[:min_samples_test]
#
#     # 将动态特征数据转换为张量
#     rainfall_seq_train_tensor = torch.tensor(rainfall_seq_train, dtype=torch.float32)
#     rainfall_seq_test_tensor = torch.tensor(rainfall_seq_test, dtype=torch.float32)
#
#     # 确保动态特征数据的形状为 [batch_size, sequence_length, feature_dim]
#     if len(rainfall_seq_train_tensor.shape) == 2:
#         rainfall_seq_train_tensor = rainfall_seq_train_tensor.unsqueeze(1)  # 添加 sequence_length 维度
#     if len(rainfall_seq_test_tensor.shape) == 2:
#         rainfall_seq_test_tensor = rainfall_seq_test_tensor.unsqueeze(1)  # 添加 sequence_length 维度
#
#     train_dataset = TensorDataset(
#         rainfall_seq_train_tensor,
#         torch.tensor(static_env_train, dtype=torch.float32),
#         torch.tensor(y_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         rainfall_seq_test_tensor,
#         torch.tensor(static_env_test, dtype=torch.float32),
#         torch.tensor(y_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim = rainfall_seq_train.shape[1] if len(rainfall_seq_train.shape) > 1 else 1
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=seq_dim,  # 动态特征维度
#         d_model=96,
#         nhead=4,
#     ).to(device)
#
#     if verbose:
#         print(f"Number of parameters in Modified DPFIN: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#
#     best_f1 = 0
#     best_metrics = {}
#     best_fusion_weights = None  # 用于保存最佳模型的融合权重
#     patience = 10
#     patience_counter = 0
#
#     for epoch in range(150):
#         model.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#
#             optimizer.zero_grad()
#             logits = model(seq_batch, static_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#
#             total_loss += loss.item()
#
#         model.eval()
#         y_true = []
#         y_pred = []
#         y_prob = []
#         with torch.no_grad():
#             for seq_batch, static_batch, targets in test_loader:
#                 seq_batch = seq_batch.to(device)
#                 static_batch = static_batch.to(device)
#                 targets = targets.to(device)
#
#                 logits = model(seq_batch, static_batch)
#                 probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                 predicted = (probabilities[:, 1] >= 0.6).astype(int)
#                 y_true.extend(targets.cpu().numpy())
#                 y_pred.extend(predicted)
#                 y_prob.extend(probabilities[:, 1])
#
#         # 使用自定义的_generate_pi_transformer_report计算指标
#         print(f"\n===== Epoch {epoch} 当前指标水平 =====")
#         report_metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#         # 打印当前的融合权重
#         weights = torch.softmax(model.fusion_weights, dim=0)
#         print(f"Feature Fusion Weights - w1 (Static Transformer): {weights[0].item():.4f}, w2 (Dynamic Transformer): {weights[1].item():.4f}")
#
#         # 如果当前F1高于最佳F1，则保存模型和融合权重
#         if report_metrics['f1'] > best_f1:
#             best_f1 = report_metrics['f1']
#             best_metrics = report_metrics.copy()
#             best_fusion_weights = {'w1': weights[0].item(), 'w2': weights[1].item()}  # 保存当前融合权重
#             patience_counter = 0
#             torch.save(model.state_dict(), f'modified_dpfin_best_{random_seed}.pth')
#             print(f"New best model (Epoch {epoch}): F1={best_f1:.4f}")
#         else:
#             patience_counter += 1
#
#         if patience_counter >= patience:
#             print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#
#         scheduler.step()
#
#     print("\n===== 最佳模型评估指标 =====")
#     print(f"F1 Score: {best_metrics['f1']:.4f}")
#     print(f"Precision: {best_metrics['precision']:.4f}")
#     print(f"Recall: {best_metrics['recall']:.4f}")
#     print(f"Accuracy: {best_metrics['accuracy']:.4f}")
#     print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
#     print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
#
#     # 打印最佳模型的融合权重
#     if best_fusion_weights:
#         print(f"\n===== 最佳模型特征融合权重 =====")
#         print(f"w1 (Static Transformer): {best_fusion_weights['w1']:.4f}")
#         print(f"w2 (Dynamic Transformer): {best_fusion_weights['w2']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#
#     # 将最佳融合权重保存到文件
#     if best_fusion_weights:
#         fusion_weights_path = f'fusion_weights_{random_seed}.pkl'
#         with open(fusion_weights_path, 'wb') as f:
#             pickle.dump(best_fusion_weights, f)
#         print(f"融合权重保存到 {fusion_weights_path}")
#
#     return best_metrics
#
#
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # 设置环境变量以捕获CUDA错误
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#
#     prediction_data = load_data(prediction_file_path)
#     prediction_data_with_dummy_label = prediction_data.copy()
#     prediction_data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data_with_dummy_label,
#         env_scaler=env_scaler,
#         seq_scaler=seq_scaler,
#         fit_to_data=False
#     )
#
#     if static_env_pred.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Prediction dimension: {static_env_pred.shape[1]}")
#
#     # 将动态特征数据转换为张量
#     rainfall_seq_pred_tensor = torch.tensor(rainfall_seq_pred, dtype=torch.float32)
#
#     # 确保动态特征数据的形状为 [batch_size, sequence_length, feature_dim]
#     if len(rainfall_seq_pred_tensor.shape) == 2:
#         rainfall_seq_pred_tensor = rainfall_seq_pred_tensor.unsqueeze(1)  # 添加 sequence_length 维度
#
#     pred_dataset = TensorDataset(
#         rainfall_seq_pred_tensor,
#         torch.tensor(static_env_pred, dtype=torch.float32)
#     )
#     pred_loader = DataLoader(pred_dataset, batch_size=16, shuffle=False)
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=seq_dim,  # 动态特征维度
#         d_model=96,
#         nhead=4,
#     ).to(device)
#     model.load_state_dict(torch.load('modified_dpfin_best_42.pth', map_location=device))
#
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in pred_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#
#             logits = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     predictions = np.array(risk_probabilities)
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('modified_similarities_end2.csv', index=False)
#
#     t2 = time.time()
#     print(f'Prediction process time: {t2 - t1:.2f} seconds')
"两个MLP分支，多任务学习"  "测试6"
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler
#
# warnings.filterwarnings('ignore')
#
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
# def load_data(file_path):
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#     miss_rate = FN / (TP + FN) if (TP + FN) > 0 else 0
#     false_alarm = FP / (FP + TN) if (FP + TN) > 0 else 0
#
#     print(f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {miss_rate:.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {false_alarm:.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
#     return {
#         'accuracy': accuracy,
#         'precision': precision,
#         'recall': recall,
#         'f1': f1,
#         'miss_rate': miss_rate,
#         'false_alarm': false_alarm
#     }
#
# class SimplifiedDPFIN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=4, hidden_dim=64):
#         super(SimplifiedDPFIN, self).__init__()
#         self.static_dim = static_dim
#         self.dynamic_dim = dynamic_dim
#
#         self.static_mlp = nn.Sequential(
#             nn.Linear(static_dim, 128),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(128, hidden_dim)
#         )
#
#         self.dynamic_mlp = nn.Sequential(
#             nn.Linear(dynamic_dim, 128),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(128, hidden_dim)
#         )
#
#         self.fusion_mlp = nn.Sequential(
#             nn.Linear(hidden_dim * 2, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(hidden_dim, 2)
#         )
#
#     def forward(self, dynamic_sequence, static_features):
#         X1 = self.static_mlp(static_features)
#         dynamic_pooled = torch.mean(dynamic_sequence, dim=1)
#         X2 = self.dynamic_mlp(dynamic_pooled)
#         fused = torch.cat([X1, X2], dim=1)
#         output = self.fusion_mlp(fused)
#         return output
#
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#     static_env_features = data.iloc[:, 4:4 + 19].values
#     rainfall_seq_features = data.iloc[:, 4 + 19:4 + 23].values
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         if env_scaler is not None and hasattr(env_scaler, 'data_min_') and hasattr(env_scaler, 'data_max_'):
#             existing_min_env = env_scaler.data_min_
#             existing_max_env = env_scaler.data_max_
#             current_min_env = np.min(static_env_features, axis=0)
#             current_max_env = np.max(static_env_features, axis=0)
#             combined_min_env = np.minimum(existing_min_env, current_min_env)
#             combined_max_env = np.maximum(existing_max_env, current_max_env)
#             env_scaler.data_min_ = combined_min_env
#             env_scaler.data_max_ = combined_max_env
#         else:
#             env_scaler = MinMaxScaler()
#             env_scaler.fit(static_env_features)
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#         if seq_scaler is not None and hasattr(seq_scaler, 'data_min_') and hasattr(seq_scaler, 'data_max_'):
#             existing_min_seq = seq_scaler.data_min_
#             existing_max_seq = seq_scaler.data_max_
#             current_min_seq = np.min(rainfall_seq_features, axis=0)
#             current_max_seq = np.max(rainfall_seq_features, axis=0)
#             combined_min_seq = np.minimum(existing_min_seq, current_min_seq)
#             combined_max_seq = np.maximum(existing_max_seq, current_max_seq)
#             seq_scaler.data_min_ = combined_min_seq
#             seq_scaler.data_max_ = combined_max_seq
#         else:
#             seq_scaler = MinMaxScaler()
#             seq_scaler.fit(rainfall_seq_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_seq_scaled, y, env_scaler, seq_scaler
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     print(f"Starting training of Modified DPFIN and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#     static_env_scaled, rainfall_seq_scaled, y_combined, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train_count = int(len(pos_data) * 0.7)
#     neg_train_count = int(len(neg_data) * 0.7)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, seq_scaler, fit_to_data=False)
#
#     min_samples_train = min(rainfall_seq_train.shape[0], static_env_train.shape[0], len(y_train))
#     min_samples_test = min(rainfall_seq_test.shape[0], static_env_test.shape[0], len(y_test))
#
#     rainfall_seq_train = rainfall_seq_train[:min_samples_train]
#     static_env_train = static_env_train[:min_samples_train]
#     y_train = y_train[:min_samples_train]
#
#     rainfall_seq_test = rainfall_seq_test[:min_samples_test]
#     static_env_test = static_env_test[:min_samples_test]
#     y_test = y_test[:min_samples_test]
#
#     rainfall_seq_train_tensor = torch.tensor(rainfall_seq_train, dtype=torch.float32)
#     rainfall_seq_test_tensor = torch.tensor(rainfall_seq_test, dtype=torch.float32)
#
#     if len(rainfall_seq_train_tensor.shape) == 2:
#         rainfall_seq_train_tensor = rainfall_seq_train_tensor.unsqueeze(1)
#     if len(rainfall_seq_test_tensor.shape) == 2:
#         rainfall_seq_test_tensor = rainfall_seq_test_tensor.unsqueeze(1)
#
#     train_dataset = TensorDataset(
#         rainfall_seq_train_tensor,
#         torch.tensor(static_env_train, dtype=torch.float32),
#         torch.tensor(y_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         rainfall_seq_test_tensor,
#         torch.tensor(static_env_test, dtype=torch.float32),
#         torch.tensor(y_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim = rainfall_seq_train.shape[1] if len(rainfall_seq_train.shape) > 1 else 1
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=seq_dim
#     ).to(device)
#
#     if verbose:
#         print(f"Number of parameters in Modified DPFIN: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#
#     best_f1 = 0
#     best_metrics = {}
#     patience = 20
#     patience_counter = 0
#
#     for epoch in range(200):
#         model.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#
#             optimizer.zero_grad()
#             logits = model(seq_batch, static_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#
#             total_loss += loss.item()
#
#         model.eval()
#         y_true = []
#         y_pred = []
#         y_prob = []
#         with torch.no_grad():
#             for seq_batch, static_batch, targets in test_loader:
#                 seq_batch = seq_batch.to(device)
#                 static_batch = static_batch.to(device)
#                 targets = targets.to(device)
#
#                 logits = model(seq_batch, static_batch)
#                 probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                 predicted = (probabilities[:, 1] >= 0.6).astype(int)
#                 y_true.extend(targets.cpu().numpy())
#                 y_pred.extend(predicted)
#                 y_prob.extend(probabilities[:, 1])
#
#         print(f"\n===== Epoch {epoch} 当前指标水平 =====")
#         report_metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#         if report_metrics['f1'] > best_f1:
#             best_f1 = report_metrics['f1']
#             best_metrics = report_metrics.copy()
#             patience_counter = 0
#             torch.save(model.state_dict(), f'modified_dpfin_best_{random_seed}.pth')
#             print(f"New best model (Epoch {epoch}): F1={best_f1:.4f}")
#         else:
#             patience_counter += 1
#
#         if patience_counter >= patience:
#             print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#
#         scheduler.step()
#
#     print("\n===== 最佳模型评估指标 =====")
#     print(f"F1 Score: {best_metrics['f1']:.4f}")
#     print(f"Precision: {best_metrics['precision']:.4f}")
#     print(f"Recall: {best_metrics['recall']:.4f}")
#     print(f"Accuracy: {best_metrics['accuracy']:.4f}")
#     print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
#     print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#     return best_metrics
#
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#     prediction_file_path = '20240526_prediction_samples.csv'
#
#     prediction_data = load_data(prediction_file_path)
#     prediction_data_with_dummy_label = prediction_data.copy()
#     prediction_data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data_with_dummy_label,
#         env_scaler=env_scaler,
#         seq_scaler=seq_scaler,
#         fit_to_data=False
#     )
#
#     if static_env_pred.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Prediction dimension: {static_env_pred.shape[1]}")
#
#     rainfall_seq_pred_tensor = torch.tensor(rainfall_seq_pred, dtype=torch.float32)
#     if len(rainfall_seq_pred_tensor.shape) == 2:
#         rainfall_seq_pred_tensor = rainfall_seq_pred_tensor.unsqueeze(1)
#
#     pred_dataset = TensorDataset(
#         rainfall_seq_pred_tensor,
#         torch.tensor(static_env_pred, dtype=torch.float32)
#     )
#     pred_loader = DataLoader(pred_dataset, batch_size=16, shuffle=False)
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=seq_dim
#     ).to(device)
#     model.load_state_dict(torch.load('modified_dpfin_best_42.pth', map_location=device))
#
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in pred_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#
#             logits = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     predictions = np.array(risk_probabilities)
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('modified_similarities_end6.csv', index=False)
#
#     t2 = time.time()
#     print(f'Prediction process time: {t2 - t1:.2f} seconds')
"构建LSTM+Transformer 特征交互版本,直接用10列降雨构建第二分支"  "测试7"
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler  # 导入 MinMaxScaler
#
# warnings.filterwarnings('ignore')
#
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
# def load_data(file_path):
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#     miss_rate = FN / (TP + FN) if (TP + FN) > 0 else 0
#     false_alarm = FP / (FP + TN) if (FP + TN) > 0 else 0
#
#     print(
#         f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {miss_rate:.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {false_alarm:.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
#     return {
#         'accuracy': accuracy,
#         'precision': precision,
#         'recall': recall,
#         'f1': f1,
#         'miss_rate': miss_rate,
#         'false_alarm': false_alarm
#     }
#
# class SimplifiedDPFIN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=10, d_model=64, nhead=4, transformer_layers=2):
#         super(SimplifiedDPFIN, self).__init__()
#         self.d_model = d_model
#         self.dynamic_dim = dynamic_dim
#
#         # 静态路径：Transformer
#         self.static_proj = nn.Linear(static_dim, d_model)
#         self.transformer_encoder = nn.TransformerEncoder(
#             nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2048, dropout=0.1,
#                                        batch_first=True),
#             num_layers=2
#         )
#
#         # 动态路径：双向LSTM
#         self.dynamic_proj = nn.Linear(dynamic_dim, d_model)
#         self.bidirectional_lstm = nn.LSTM(
#             input_size=d_model,
#             hidden_size=d_model,
#             num_layers=2,
#             batch_first=True,
#             bidirectional=True
#         )
#
#         # 将双向LSTM的输出维度从2*d_model转换为d_model
#         self.lstm_output_proj = nn.Linear(2 * d_model, d_model)
#
#         # 交叉注意力
#         self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
#
#         # 特征融合权重（新增）
#         self.fusion_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
#
#         # 最终分类器
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model * 2, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(d_model, 2)
#         )
#
#         self.apply(self._init_weights)
#         self.sigmoid = nn.Sigmoid()
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, dynamic_sequence, static_features):
#         # 静态路径 (Transformer)
#         s = self.static_proj(static_features)  # (B, static_dim) -> (B, d_model)
#         s = self.transformer_encoder(s.unsqueeze(1)).squeeze(1)  # (B, d_model)
#         s = self.sigmoid(s)  # 静态路径输出范围限制在0~1之间
#
#         # 动态路径 (双向LSTM)
#         d_seq = self.dynamic_proj(dynamic_sequence)  # 将动态特征映射到d_model维度
#         # d_seq形状: (B, seq_len, d_model)
#
#         # 通过双向LSTM
#         lstm_out, _ = self.bidirectional_lstm(d_seq)
#         # lstm_out形状: (B, seq_len, 2*d_model) （因为是双向）
#
#         # 取最后一个时间步的输出，并投影回d_model维度
#         d_seq = self.lstm_output_proj(lstm_out[:, -1, :])  # (B, d_model)
#         d_seq = self.sigmoid(d_seq)  # 动态路径输出范围限制在0~1之间
#
#         # 交叉注意力
#         cross_attn_out, _ = self.cross_attn(
#             query=s.unsqueeze(1),
#             key=d_seq.unsqueeze(1),
#             value=d_seq.unsqueeze(1)
#         )
#         cross_attn_out = cross_attn_out.squeeze(1)
#
#         # 特征融合（使用softmax归一化权重，权重和为1）
#         weights = torch.softmax(self.fusion_weights, dim=0)
#         fused = torch.cat([weights[0] * s, weights[1] * cross_attn_out], dim=1)
#
#         # 分类
#         logits = self.classifier(fused)
#
#         return logits
#
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#
#     # 静态特征从4开始，共19列
#     static_env_features = data.iloc[:, 4:4 + 19].values
#
#     # 动态特征从4 + 23开始，共10列（原始降雨特征）
#     rainfall_seq_features = data.iloc[:, 4 + 23:4 + 23 + 10].values
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         if env_scaler is not None and hasattr(env_scaler, 'data_min_') and hasattr(env_scaler, 'data_max_'):
#             existing_min_env = env_scaler.data_min_
#             existing_max_env = env_scaler.data_max_
#             current_min_env = np.min(static_env_features, axis=0)
#             current_max_env = np.max(static_env_features, axis=0)
#             combined_min_env = np.minimum(existing_min_env, current_min_env)
#             combined_max_env = np.maximum(existing_max_env, current_max_env)
#             env_scaler.data_min_ = combined_min_env
#             env_scaler.data_max_ = combined_max_env
#         else:
#             env_scaler = MinMaxScaler()
#             env_scaler.fit(static_env_features)
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#         if seq_scaler is not None and hasattr(seq_scaler, 'data_min_') and hasattr(seq_scaler, 'data_max_'):
#             existing_min_seq = seq_scaler.data_min_
#             existing_max_seq = seq_scaler.data_max_
#             current_min_seq = np.min(rainfall_seq_features, axis=0)
#             current_max_seq = np.max(rainfall_seq_features, axis=0)
#             combined_min_seq = np.minimum(existing_min_seq, current_min_seq)
#             combined_max_seq = np.maximum(existing_max_seq, current_max_seq)
#             seq_scaler.data_min_ = combined_min_seq
#             seq_scaler.data_max_ = combined_max_seq
#         else:
#             seq_scaler = MinMaxScaler()
#             seq_scaler.fit(rainfall_seq_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_seq_scaled, y, env_scaler, seq_scaler
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     print(f"Starting training of Modified DPFIN and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     static_env_scaled, rainfall_seq_scaled, y_combined, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train_count = int(len(pos_data) * 0.7)
#     neg_train_count = int(len(neg_data) * 0.7)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, seq_scaler, fit_to_data=False)
#
#     # 确保所有张量的样本数量一致
#     min_samples_train = min(rainfall_seq_train.shape[0], static_env_train.shape[0], len(y_train))
#     min_samples_test = min(rainfall_seq_test.shape[0], static_env_test.shape[0], len(y_test))
#
#     rainfall_seq_train = rainfall_seq_train[:min_samples_train]
#     static_env_train = static_env_train[:min_samples_train]
#     y_train = y_train[:min_samples_train]
#
#     rainfall_seq_test = rainfall_seq_test[:min_samples_test]
#     static_env_test = static_env_test[:min_samples_test]
#     y_test = y_test[:min_samples_test]
#
#     # 将动态特征数据转换为张量
#     rainfall_seq_train_tensor = torch.tensor(rainfall_seq_train, dtype=torch.float32)
#     rainfall_seq_test_tensor = torch.tensor(rainfall_seq_test, dtype=torch.float32)
#
#     # 确保动态特征数据的形状为 [batch_size, sequence_length, feature_dim]
#     if len(rainfall_seq_train_tensor.shape) == 2:
#         rainfall_seq_train_tensor = rainfall_seq_train_tensor.unsqueeze(1)  # 添加 sequence_length 维度
#     if len(rainfall_seq_test_tensor.shape) == 2:
#         rainfall_seq_test_tensor = rainfall_seq_test_tensor.unsqueeze(1)  # 添加 sequence_length 维度
#
#     train_dataset = TensorDataset(
#         rainfall_seq_train_tensor,
#         torch.tensor(static_env_train, dtype=torch.float32),
#         torch.tensor(y_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         rainfall_seq_test_tensor,
#         torch.tensor(static_env_test, dtype=torch.float32),
#         torch.tensor(y_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim = rainfall_seq_train.shape[1] if len(rainfall_seq_train.shape) > 1 else 1
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=seq_dim,  # 动态特征维度
#         d_model=96,
#         nhead=4,
#     ).to(device)
#
#     if verbose:
#         print(f"Number of parameters in Modified DPFIN: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#
#     best_f1 = 0
#     best_metrics = {}
#     best_fusion_weights = None  # 用于保存最佳模型的融合权重
#     patience = 10
#     patience_counter = 0
#
#     for epoch in range(150):
#         model.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#
#             optimizer.zero_grad()
#             logits = model(seq_batch, static_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#
#             total_loss += loss.item()
#
#         model.eval()
#         y_true = []
#         y_pred = []
#         y_prob = []
#         with torch.no_grad():
#             for seq_batch, static_batch, targets in test_loader:
#                 seq_batch = seq_batch.to(device)
#                 static_batch = static_batch.to(device)
#                 targets = targets.to(device)
#
#                 logits = model(seq_batch, static_batch)
#                 probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                 predicted = (probabilities[:, 1] >= 0.6).astype(int)
#                 y_true.extend(targets.cpu().numpy())
#                 y_pred.extend(predicted)
#                 y_prob.extend(probabilities[:, 1])
#
#         # 使用自定义的_generate_pi_transformer_report计算指标
#         print(f"\n===== Epoch {epoch} 当前指标水平 =====")
#         report_metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#         # 打印当前的融合权重
#         weights = torch.softmax(model.fusion_weights, dim=0)
#         print(f"Feature Fusion Weights - w1 (Static Transformer): {weights[0].item():.4f}, w2 (Dynamic Transformer): {weights[1].item():.4f}")
#
#         # 如果当前F1高于最佳F1，则保存模型和融合权重
#         if report_metrics['f1'] > best_f1:
#             best_f1 = report_metrics['f1']
#             best_metrics = report_metrics.copy()
#             best_fusion_weights = {'w1': weights[0].item(), 'w2': weights[1].item()}  # 保存当前融合权重
#             patience_counter = 0
#             torch.save(model.state_dict(), f'modified_dpfin_best_{random_seed}.pth')
#             print(f"New best model (Epoch {epoch}): F1={best_f1:.4f}")
#         else:
#             patience_counter += 1
#
#         if patience_counter >= patience:
#             print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#
#         scheduler.step()
#
#     print("\n===== 最佳模型评估指标 =====")
#     print(f"F1 Score: {best_metrics['f1']:.4f}")
#     print(f"Precision: {best_metrics['precision']:.4f}")
#     print(f"Recall: {best_metrics['recall']:.4f}")
#     print(f"Accuracy: {best_metrics['accuracy']:.4f}")
#     print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
#     print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
#
#     # 打印最佳模型的融合权重
#     if best_fusion_weights:
#         print(f"\n===== 最佳模型特征融合权重 =====")
#         print(f"w1 (Static Transformer): {best_fusion_weights['w1']:.4f}")
#         print(f"w2 (Dynamic Transformer): {best_fusion_weights['w2']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#
#     # 将最佳融合权重保存到文件
#     if best_fusion_weights:
#         fusion_weights_path = f'fusion_weights_{random_seed}.pkl'
#         with open(fusion_weights_path, 'wb') as f:
#             pickle.dump(best_fusion_weights, f)
#         print(f"融合权重保存到 {fusion_weights_path}")
#
#     return best_metrics
#
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # 设置环境变量以捕获CUDA错误
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#
#     prediction_data = load_data(prediction_file_path)
#     prediction_data_with_dummy_label = prediction_data.copy()
#     prediction_data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data_with_dummy_label,
#         env_scaler=env_scaler,
#         seq_scaler=seq_scaler,
#         fit_to_data=False
#     )
#
#     if static_env_pred.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Prediction dimension: {static_env_pred.shape[1]}")
#
#     # 将动态特征数据转换为张量
#     rainfall_seq_pred_tensor = torch.tensor(rainfall_seq_pred, dtype=torch.float32)
#
#     # 确保动态特征数据的形状为 [batch_size, sequence_length, feature_dim]
#     if len(rainfall_seq_pred_tensor.shape) == 2:
#         rainfall_seq_pred_tensor = rainfall_seq_pred_tensor.unsqueeze(1)  # 添加 sequence_length 维度
#
#     pred_dataset = TensorDataset(
#         rainfall_seq_pred_tensor,
#         torch.tensor(static_env_pred, dtype=torch.float32)
#     )
#     pred_loader = DataLoader(pred_dataset, batch_size=16, shuffle=False)
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=seq_dim,  # 动态特征维度
#         d_model=96,
#         nhead=4,
#     ).to(device)
#     model.load_state_dict(torch.load('modified_dpfin_best_42.pth', map_location=device))
#
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in pred_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#
#             logits = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     predictions = np.array(risk_probabilities)
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('modified_similarities_end7.csv', index=False)
#
#     t2 = time.time()
#     print(f'Prediction process time: {t2 - t1:.2f} seconds')
"平衡双分支结果,权重和为1,19+10列,hazard2"   "测试8"
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler  # 导入 MinMaxScaler
#
# warnings.filterwarnings('ignore')
#
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
#
# def load_data(file_path):
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#     miss_rate = FN / (TP + FN) if (TP + FN) > 0 else 0
#     false_alarm = FP / (FP + TN) if (FP + TN) > 0 else 0
#
#     print(
#         f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {miss_rate:.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {false_alarm:.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
#     return {
#         'accuracy': accuracy,
#         'precision': precision,
#         'recall': recall,
#         'f1': f1,
#         'miss_rate': miss_rate,
#         'false_alarm': false_alarm
#     }
#
#
# class SimplifiedDPFIN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=10, d_model=64, nhead=4):
#         super(SimplifiedDPFIN, self).__init__()
#         self.d_model = d_model
#         self.dynamic_dim = dynamic_dim
#
#         # 静态路径：Transformer
#         self.static_proj = nn.Linear(static_dim, d_model)
#         self.transformer = nn.TransformerEncoder(
#             nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2048, dropout=0.1,
#                                        batch_first=True),
#             num_layers=2
#         )
#
#         # 动态路径：LSTM
#         self.lstm = nn.LSTM(input_size=dynamic_dim, hidden_size=d_model, num_layers=2, batch_first=True,
#                             bidirectional=True)
#         self.lstm_proj = nn.Linear(d_model * 2, d_model)
#
#         # 交叉注意力
#         self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
#
#         # 特征融合权重（新增）
#         self.fusion_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
#
#         # 最终分类器
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model * 2, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(d_model, 2)
#         )
#
#         self.apply(self._init_weights)
#         self.sigmoid = nn.Sigmoid()
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, dynamic_sequence, static_features):
#         # 静态路径 (Transformer)
#         s = self.static_proj(static_features)  # (B, static_dim) -> (B, d_model)
#         s = self.transformer(s.unsqueeze(1)).squeeze(1)  # (B, d_model)
#         s = self.sigmoid(s)  # 静态路径输出范围限制在0~1之间
#
#         # 动态路径 (LSTM)
#         d_seq, _ = self.lstm(dynamic_sequence)
#         d_seq = self.lstm_proj(d_seq[:, -1, :])  # 使用最后一个时间步的隐藏状态
#         d_seq = self.sigmoid(d_seq)  # 动态路径输出范围限制在0~1之间
#
#         # 交叉注意力
#         cross_attn_out, _ = self.cross_attn(
#             query=s.unsqueeze(1),
#             key=d_seq.unsqueeze(1),
#             value=d_seq.unsqueeze(1)
#         )
#         cross_attn_out = cross_attn_out.squeeze(1)
#
#         # 特征融合（使用softmax归一化权重）
#         weights = torch.softmax(self.fusion_weights, dim=0)
#         fused = torch.cat([weights[0] * s, weights[1] * cross_attn_out], dim=1)
#
#         # 分类
#         logits = self.classifier(fused)
#
#         return logits
#
#
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#
#     # 特征列数的修改点：
#     # 静态特征从4+23开始改为4+19（去掉了4列二阶降雨特征）
#     static_env_features = data.iloc[:, 4:4 + 19].values  # 静态特征改为19列
#
#     # 动态特征从4+23开始
#     rainfall_seq_features = data.iloc[:, 4 + 23:4 + 23 + 10].values  # 动态特征改为10列
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         if env_scaler is not None and hasattr(env_scaler, 'data_min_') and hasattr(env_scaler, 'data_max_'):
#             existing_min_env = env_scaler.data_min_
#             existing_max_env = env_scaler.data_max_
#             current_min_env = np.min(static_env_features, axis=0)
#             current_max_env = np.max(static_env_features, axis=0)
#             combined_min_env = np.minimum(existing_min_env, current_min_env)
#             combined_max_env = np.maximum(existing_max_env, current_max_env)
#             env_scaler.data_min_ = combined_min_env
#             env_scaler.data_max_ = combined_max_env
#         else:
#             env_scaler = MinMaxScaler()
#             env_scaler.fit(static_env_features)
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#         if seq_scaler is not None and hasattr(seq_scaler, 'data_min_') and hasattr(seq_scaler, 'data_max_'):
#             existing_min_seq = seq_scaler.data_min_
#             existing_max_seq = seq_scaler.data_max_
#             current_min_seq = np.min(rainfall_seq_features, axis=0)
#             current_max_seq = np.max(rainfall_seq_features, axis=0)
#             combined_min_seq = np.minimum(existing_min_seq, current_min_seq)
#             combined_max_seq = np.maximum(existing_max_seq, current_max_seq)
#             seq_scaler.data_min_ = combined_min_seq
#             seq_scaler.data_max_ = combined_max_seq
#         else:
#             seq_scaler = MinMaxScaler()
#             seq_scaler.fit(rainfall_seq_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_seq_scaled, y, env_scaler, seq_scaler
#
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
#
#
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     print(f"🚀 Starting training of Modified DPFIN and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     static_env_scaled, rainfall_seq_scaled, y_combined, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train_count = int(len(pos_data) * 0.7)
#     neg_train_count = int(len(neg_data) * 0.7)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, seq_scaler, fit_to_data=False)
#
#     sequence_length = 1
#     feature_per_step = 10
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, sequence_length, feature_per_step)
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, sequence_length, feature_per_step)
#
#     train_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_train, dtype=torch.float32),
#         torch.tensor(static_env_train, dtype=torch.float32),
#         torch.tensor(y_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_env_test, dtype=torch.float32),
#         torch.tensor(y_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim = rainfall_seq_train.shape[1]
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=10,
#         d_model=96,
#         nhead=4,
#     ).to(device)
#
#     if verbose:
#         print(f"Number of parameters in Modified DPFIN: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#
#     best_f1 = 0
#     best_metrics = {}
#     best_fusion_weights = None  # 用于保存最佳模型的融合权重
#     patience = 10
#     patience_counter = 0
#
#     for epoch in range(150):
#         model.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#
#             optimizer.zero_grad()
#             logits = model(seq_batch, static_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#
#             total_loss += loss.item()
#
#         model.eval()
#         y_true = []
#         y_pred = []
#         y_prob = []
#         with torch.no_grad():
#             for seq_batch, static_batch, targets in test_loader:
#                 seq_batch = seq_batch.to(device)
#                 static_batch = static_batch.to(device)
#                 targets = targets.to(device)
#
#                 logits = model(seq_batch, static_batch)
#                 probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                 predicted = (probabilities[:, 1] >= 0.6).astype(int)
#                 y_true.extend(targets.cpu().numpy())
#                 y_pred.extend(predicted)
#                 y_prob.extend(probabilities[:, 1])
#
#         # 使用自定义的_generate_pi_transformer_report计算指标
#         print(f"\n===== Epoch {epoch} 当前指标水平 =====")
#         report_metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#         # 打印当前的融合权重
#         weights = torch.softmax(model.fusion_weights, dim=0)
#         print(f"Feature Fusion Weights - w1 (Transformer): {weights[0].item():.4f}, w2 (LSTM): {weights[1].item():.4f}")
#
#         # 如果当前F1高于最佳F1，则保存模型和融合权重
#         if report_metrics['f1'] > best_f1:
#             best_f1 = report_metrics['f1']
#             best_metrics = report_metrics.copy()
#             best_fusion_weights = {'w1': weights[0].item(), 'w2': weights[1].item()}  # 保存当前融合权重
#             patience_counter = 0
#             torch.save(model.state_dict(), f'modified_dpfin_best_{random_seed}.pth')
#             print(f"★ New best model (Epoch {epoch}): F1={best_f1:.4f}")
#         else:
#             patience_counter += 1
#
#         if patience_counter >= patience:
#             print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#
#         scheduler.step()
#
#     print("\n===== 最佳模型评估指标 =====")
#     print(f"F1 Score: {best_metrics['f1']:.4f}")
#     print(f"Precision: {best_metrics['precision']:.4f}")
#     print(f"Recall: {best_metrics['recall']:.4f}")
#     print(f"Accuracy: {best_metrics['accuracy']:.4f}")
#     print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
#     print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
#
#     # 打印最佳模型的融合权重
#     if best_fusion_weights:
#         print(f"\n===== 最佳模型特征融合权重 =====")
#         print(f"w1 (Transformer): {best_fusion_weights['w1']:.4f}")
#         print(f"w2 (LSTM): {best_fusion_weights['w2']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#
#     # 将最佳融合权重保存到文件
#     if best_fusion_weights:
#         fusion_weights_path = f'fusion_weights_{random_seed}.pkl'
#         with open(fusion_weights_path, 'wb') as f:
#             pickle.dump(best_fusion_weights, f)
#         print(f"融合权重保存到 {fusion_weights_path}")
#
#     return best_metrics
#
#
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # 设置环境变量以捕获CUDA错误
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#
#     prediction_data = load_data(prediction_file_path)
#     prediction_data_with_dummy_label = prediction_data.copy()
#     prediction_data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data_with_dummy_label,
#         env_scaler=env_scaler,
#         seq_scaler=seq_scaler,
#         fit_to_data=False
#     )
#
#     if static_env_pred.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Prediction dimension: {static_env_pred.shape[1]}")
#
#     sequence_length = 1  # 修改为15
#     feature_per_step = 10
#     rainfall_sequences_pred = rainfall_seq_pred.reshape(-1, sequence_length, feature_per_step)
#
#     pred_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_pred, dtype=torch.float32),
#         torch.tensor(static_env_pred, dtype=torch.float32)
#     )
#     pred_loader = DataLoader(pred_dataset, batch_size=16, shuffle=False)
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=10,  # 修改为15
#         d_model=96,
#         nhead=4,
#     ).to(device)
#     model.load_state_dict(torch.load('modified_dpfin_best_42.pth', map_location=device))
#
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in pred_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#
#             logits = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     predictions = np.array(risk_probabilities)
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('modified_similarities_end8.csv', index=False)
#
#     t2 = time.time()
#     print(f'Prediction process time: {t2 - t1:.2f} seconds')
"根据样本数据调整输入特征尺寸，19+10列"   "测试9"
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler  # 导入 MinMaxScaler
#
# warnings.filterwarnings('ignore')
#
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")
#
#
# def load_data(file_path):
#     data = pd.read_csv(file_path, encoding='gbk')
#     return data
#
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     test_data = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 1)].shape[0]
#     FP = test_data[(test_data['pred'] == 1) & (test_data['label'] == 0)].shape[0]
#     TN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 0)].shape[0]
#     FN = test_data[(test_data['pred'] == 0) & (test_data['label'] == 1)].shape[0]
#
#     precision = TP / (TP + FP) if (TP + FP) > 0 else 0
#     recall = TP / (TP + FN) if (TP + FN) > 0 else 0
#     f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
#     accuracy = (TP + TN) / len(test_data)
#     miss_rate = FN / (TP + FN) if (TP + FN) > 0 else 0
#     false_alarm = FP / (FP + TN) if (FP + TN) > 0 else 0
#
#     print(
#         f"\n[类别分布] 正样本: {len(test_data[test_data['label'] == 1])}, 负样本: {len(test_data[test_data['label'] == 0])}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率 (Accuracy): {accuracy:.2%}")
#     print(f"精确率 (Precision): {precision:.2%}")
#     print(f"召回率 (Recall): {recall:.2%}")
#     print(f"F1 Score: {f1:.2%}")
#     print(f"漏报率 (Miss Rate): {miss_rate:.2%}" if (TP + FN) > 0 else "漏报率: 0.00%")
#     print(f"误报率 (False Alarm): {false_alarm:.2%}" if (FP + TN) > 0 else "误报率: 0.00%")
#
#     return {
#         'accuracy': accuracy,
#         'precision': precision,
#         'recall': recall,
#         'f1': f1,
#         'miss_rate': miss_rate,
#         'false_alarm': false_alarm
#     }
#
#
# class SimplifiedDPFIN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=10, d_model=64, nhead=4):
#         super(SimplifiedDPFIN, self).__init__()
#         self.d_model = d_model
#         self.dynamic_dim = dynamic_dim
#
#         # 静态路径：Transformer
#         self.static_proj = nn.Linear(static_dim, d_model)
#         self.transformer = nn.TransformerEncoder(
#             nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2048, dropout=0.1,
#                                        batch_first=True),
#             num_layers=2
#         )
#
#         # 动态路径：LSTM
#         self.lstm = nn.LSTM(input_size=dynamic_dim, hidden_size=d_model, num_layers=2, batch_first=True,
#                             bidirectional=True)
#         self.lstm_proj = nn.Linear(d_model * 2, d_model)
#
#         # 交叉注意力
#         self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
#
#         # 最终分类器
#         self.classifier = nn.Sequential(
#             nn.Linear(d_model * 2, d_model),
#             nn.LayerNorm(d_model),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(d_model, 2)
#         )
#
#         self.apply(self._init_weights)
#
#     def _init_weights(self, module):
#         if isinstance(module, nn.Linear):
#             torch.nn.init.xavier_uniform_(module.weight, gain=0.8)
#             if module.bias is not None:
#                 torch.nn.init.zeros_(module.bias)
#
#     def forward(self, dynamic_sequence, static_features):
#         # 静态路径 (Transformer)
#         s = self.static_proj(static_features)  # (B, static_dim) -> (B, d_model)
#         s = self.transformer(s.unsqueeze(1)).squeeze(1)  # (B, d_model)
#
#         # 动态路径 (LSTM)
#         d_seq, _ = self.lstm(dynamic_sequence)
#         d_seq = self.lstm_proj(d_seq[:, -1, :])  # 使用最后一个时间步的隐藏状态
#
#         # 交叉注意力
#         cross_attn_out, _ = self.cross_attn(
#             query=s.unsqueeze(1),
#             key=d_seq.unsqueeze(1),
#             value=d_seq.unsqueeze(1)
#         )
#         cross_attn_out = cross_attn_out.squeeze(1)
#
#         # 特征融合
#         fused = torch.cat([s, cross_attn_out], dim=1)
#
#         # 分类
#         logits = self.classifier(fused)
#
#         return logits
#
#
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#
#     # 特征列数的修改点：
#     # 静态特征从4+23开始改为4+19（去掉了4列二阶降雨特征）
#     static_env_features = data.iloc[:, 4:4 + 19].values  # 静态特征改为19列
#
#     # 动态特征从4+23开始改为4+23+15（从10列增加了5列）
#     rainfall_seq_features = data.iloc[:, 4 + 23:4 + 23 + 10].values  # 动态特征改为15列
#
#     static_env_features = np.nan_to_num(static_env_features, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_features = np.nan_to_num(rainfall_seq_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         if env_scaler is not None and hasattr(env_scaler, 'data_min_') and hasattr(env_scaler, 'data_max_'):
#             existing_min_env = env_scaler.data_min_
#             existing_max_env = env_scaler.data_max_
#             current_min_env = np.min(static_env_features, axis=0)
#             current_max_env = np.max(static_env_features, axis=0)
#             combined_min_env = np.minimum(existing_min_env, current_min_env)
#             combined_max_env = np.maximum(existing_max_env, current_max_env)
#             env_scaler.data_min_ = combined_min_env
#             env_scaler.data_max_ = combined_max_env
#         else:
#             env_scaler = MinMaxScaler()
#             env_scaler.fit(static_env_features)
#         static_env_scaled = env_scaler.transform(static_env_features)
#
#         if seq_scaler is not None and hasattr(seq_scaler, 'data_min_') and hasattr(seq_scaler, 'data_max_'):
#             existing_min_seq = seq_scaler.data_min_
#             existing_max_seq = seq_scaler.data_max_
#             current_min_seq = np.min(rainfall_seq_features, axis=0)
#             current_max_seq = np.max(rainfall_seq_features, axis=0)
#             combined_min_seq = np.minimum(existing_min_seq, current_min_seq)
#             combined_max_seq = np.maximum(existing_max_seq, current_max_seq)
#             seq_scaler.data_min_ = combined_min_seq
#             seq_scaler.data_max_ = combined_max_seq
#         else:
#             seq_scaler = MinMaxScaler()
#             seq_scaler.fit(rainfall_seq_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#     else:
#         static_env_scaled = env_scaler.transform(static_env_features)
#         rainfall_seq_scaled = seq_scaler.transform(rainfall_seq_features)
#
#     static_env_scaled = np.nan_to_num(static_env_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq_scaled = np.nan_to_num(rainfall_seq_scaled, nan=0.0, posinf=0.0, neginf=0.0)
#
#     return static_env_scaled, rainfall_seq_scaled, y, env_scaler, seq_scaler
#
#
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     scalers = {
#         'env_scaler': env_scaler,
#         'seq_scaler': seq_scaler,
#         'static_dim': static_dim,
#         'seq_dim': seq_dim
#     }
#     scaler_path = f'scalers_{random_seed}.pkl'
#     with open(scaler_path, 'wb') as f:
#         pickle.dump(scalers, f)
#     print(f"Scalers and feature dimensions saved to {scaler_path}")
#
#
# def load_scalers(random_seed=42):
#     scaler_path = f'scalers_{random_seed}.pkl'
#     if not os.path.exists(scaler_path):
#         raise FileNotFoundError(f"Scaler file {scaler_path} not found. Please train the model first.")
#     with open(scaler_path, 'rb') as f:
#         scalers = pickle.load(f)
#     print(f"Scalers and feature dimensions loaded from {scaler_path}")
#     return scalers['env_scaler'], scalers['seq_scaler'], scalers['static_dim'], scalers['seq_dim']
#
#
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     print(f"🚀 Starting training of Modified DPFIN and saving all necessary components... (Seed: {random_seed})")
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     y_labels = np.concatenate([np.ones(len(pos_data)), np.zeros(len(neg_data))])
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     static_env_scaled, rainfall_seq_scaled, y_combined, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train_count = int(len(pos_data) * 0.7)
#     neg_train_count = int(len(neg_data) * 0.7)
#     train_data_pos = pos_data.iloc[:pos_train_count].reset_index(drop=True)
#     test_data_pos = pos_data.iloc[pos_train_count:].reset_index(drop=True)
#     train_data_neg = neg_data.iloc[:neg_train_count].reset_index(drop=True)
#     test_data_neg = neg_data.iloc[neg_train_count:].reset_index(drop=True)
#     train_data = pd.concat([train_data_pos, train_data_neg], ignore_index=True)
#     test_data = pd.concat([test_data_pos, test_data_neg], ignore_index=True)
#     y_train = np.concatenate([np.ones(len(train_data_pos)), np.zeros(len(train_data_neg))])
#     y_test = np.concatenate([np.ones(len(test_data_pos)), np.zeros(len(test_data_neg))])
#
#     if verbose:
#         print(f"Training set: {len(train_data)} samples")
#         print(f"Test set: {len(test_data)} samples")
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test, rainfall_seq_test, _, _, _ = enhanced_preprocess_data(
#         test_data, env_scaler, seq_scaler, fit_to_data=False)
#
#     sequence_length = 1
#     feature_per_step = 10
#     rainfall_sequences_train = rainfall_seq_train.reshape(-1, sequence_length, feature_per_step)
#     rainfall_sequences_test = rainfall_seq_test.reshape(-1, sequence_length, feature_per_step)
#
#     train_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_train, dtype=torch.float32),
#         torch.tensor(static_env_train, dtype=torch.float32),
#         torch.tensor(y_train, dtype=torch.long)
#     )
#     test_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_test, dtype=torch.float32),
#         torch.tensor(static_env_test, dtype=torch.float32),
#         torch.tensor(y_test, dtype=torch.long)
#     )
#     train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
#     test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim = rainfall_seq_train.shape[1]
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=10,
#         d_model=96,
#         nhead=4,
#     ).to(device)
#
#     if verbose:
#         print(f"Number of parameters in Modified DPFIN: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=0.002, epochs=120,
#         steps_per_epoch=len(train_loader),
#         pct_start=0.3
#     )
#
#     best_f1 = 0
#     best_metrics = {}
#     patience = 10
#     patience_counter = 0
#
#     for epoch in range(150):
#         model.train()
#         total_loss = 0
#         for seq_batch, static_batch, targets in train_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#             targets = targets.to(device)
#
#             optimizer.zero_grad()
#             logits = model(seq_batch, static_batch)
#             loss = criterion(logits, targets)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()
#
#             total_loss += loss.item()
#
#         model.eval()
#         y_true = []
#         y_pred = []
#         y_prob = []
#         with torch.no_grad():
#             for seq_batch, static_batch, targets in test_loader:
#                 seq_batch = seq_batch.to(device)
#                 static_batch = static_batch.to(device)
#                 targets = targets.to(device)
#
#                 logits = model(seq_batch, static_batch)
#                 probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#                 predicted = (probabilities[:, 1] >= 0.6).astype(int)
#                 y_true.extend(targets.cpu().numpy())
#                 y_pred.extend(predicted)
#                 y_prob.extend(probabilities[:, 1])
#
#         # 使用自定义的_generate_pi_transformer_report计算指标
#         print(f"\n===== Epoch {epoch} 当前指标水平 =====")
#         report_metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#         # 如果当前F1高于最佳F1，则保存模型
#         if report_metrics['f1'] > best_f1:
#             best_f1 = report_metrics['f1']
#             best_metrics = report_metrics.copy()
#             patience_counter = 0
#             torch.save(model.state_dict(), f'modified_dpfin_best_{random_seed}.pth')
#             print(f"★ New best model (Epoch {epoch}): F1={best_f1:.4f}")
#         else:
#             patience_counter += 1
#
#         if patience_counter >= patience:
#             print(f"\nEarly stopping triggered - Stopped training at epoch {epoch}")
#             break
#
#         scheduler.step()
#
#     print("\n===== 最佳模型评估指标 =====")
#     print(f"F1 Score: {best_metrics['f1']:.4f}")
#     print(f"Precision: {best_metrics['precision']:.4f}")
#     print(f"Recall: {best_metrics['recall']:.4f}")
#     print(f"Accuracy: {best_metrics['accuracy']:.4f}")
#     print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
#     print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#
#     return best_metrics
#
#
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # 设置环境变量以捕获CUDA错误
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#
#     prediction_data = load_data(prediction_file_path)
#     prediction_data_with_dummy_label = prediction_data.copy()
#     prediction_data_with_dummy_label.insert(0, 'dummy_label', 0)
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data_with_dummy_label,
#         env_scaler=env_scaler,
#         seq_scaler=seq_scaler,
#         fit_to_data=False
#     )
#
#     if static_env_pred.shape[1] != static_dim:
#         raise ValueError(
#             f"Static feature dimension mismatch! Training dimension: {static_dim}, Prediction dimension: {static_env_pred.shape[1]}")
#
#     sequence_length = 1  # 修改为15
#     feature_per_step = 10
#     rainfall_sequences_pred = rainfall_seq_pred.reshape(-1, sequence_length, feature_per_step)
#
#     pred_dataset = TensorDataset(
#         torch.tensor(rainfall_sequences_pred, dtype=torch.float32),
#         torch.tensor(static_env_pred, dtype=torch.float32)
#     )
#     pred_loader = DataLoader(pred_dataset, batch_size=16, shuffle=False)
#
#     model = SimplifiedDPFIN(
#         static_dim=static_dim,
#         dynamic_dim=10,  # 修改为15
#         d_model=96,
#         nhead=4,
#     ).to(device)
#     model.load_state_dict(torch.load('modified_dpfin_best_42.pth', map_location=device))
#
#     model.eval()
#     risk_probabilities = []
#     with torch.no_grad():
#         for seq_batch, static_batch in pred_loader:
#             seq_batch = seq_batch.to(device)
#             static_batch = static_batch.to(device)
#
#             logits = model(seq_batch, static_batch)
#             probabilities = torch.softmax(logits, dim=1).cpu().numpy()
#             risk_probabilities.extend(probabilities[:, 1])
#
#     predictions = np.array(risk_probabilities)
#     pd.DataFrame(predictions, columns=['similarity']).to_csv('modified_similarities_end.csv', index=False)
#
#     t2 = time.time()
#     print(f'Prediction process time: {t2 - t1:.2f} seconds')
"改进基模型为transformer+MLP+注意力的多任务学习"   "测试1"
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler
#
# warnings.filterwarnings('ignore')
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
# # ---------------- 工具函数 ----------------
# def load_data(file_path):
#     return pd.read_csv(file_path, encoding='gbk')
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     df = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
#     FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
#     TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
#     FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()
#
#     precision = TP / (TP + FP) if TP + FP else 0
#     recall = TP / (TP + FN) if TP + FN else 0
#     f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
#     accuracy = (TP + TN) / len(df)
#     miss_rate = FN / (TP + FN) if TP + FN else 0
#     false_alarm = FP / (FP + TN) if FP + TN else 0
#
#     print(f"\n[类别分布] 正样本: {(df['label'] == 1).sum()}, 负样本: {(df['label'] == 0).sum()}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率: {accuracy:.2%}  精确率: {precision:.2%}  召回率: {recall:.2%}  F1: {f1:.2%}")
#     print(f"漏报率: {miss_rate:.2%}  误报率: {false_alarm:.2%}")
#     return dict(accuracy=accuracy, precision=precision, recall=recall, f1=f1,
#                 miss_rate=miss_rate, false_alarm=false_alarm)
#
# # ---------------- Transformer ----------------
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, max_len=5000):
#         super().__init__()
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len).float().unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() *
#                              (-np.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         self.register_buffer('pe', pe.unsqueeze(0))
#
#     def forward(self, x):
#         return x + self.pe[:, :x.size(1)]
#
# class TransformerEncoder(nn.Module):
#     def __init__(self, input_dim=4, d_model=64, nhead=4, num_layers=2):
#         super().__init__()
#         self.embed = nn.Linear(input_dim, d_model)
#         self.pos_enc = PositionalEncoding(d_model)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=d_model, nhead=nhead, dim_feedforward=128,
#             dropout=0.1, batch_first=True)
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
#         self.pool = nn.AdaptiveAvgPool1d(1)
#
#     def forward(self, x):
#         if x.dim() == 2:
#             x = x.unsqueeze(1)           # (B,1,F)
#         x = self.embed(x)                # (B,T,d_model)
#         x = self.pos_enc(x)
#         x = self.transformer(x)          # (B,T,d_model)
#         x = x.permute(0, 2, 1)           # (B,d_model,T)
#         x = self.pool(x).squeeze(-1)     # (B,d_model)
#         return x
#
# # ---------------- Attention Fusion ----------------
# class AttentionFusion(nn.Module):
#     def __init__(self, feat_dim):
#         super().__init__()
#         self.att = nn.Sequential(
#             nn.Linear(feat_dim * 2, 64),
#             nn.Tanh(),
#             nn.Linear(64, 2),
#             nn.Softmax(dim=1)
#         )
#
#     def forward(self, static_feat, dynamic_feat):
#         combined = torch.cat([static_feat, dynamic_feat], dim=1)
#         w = self.att(combined)           # (B,2)
#         fused = w[:, 0:1] * static_feat + w[:, 1:2] * dynamic_feat
#         return fused
#
# # ---------------- 改进模型 ----------------
# class ImprovedDPFIN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=4, hidden_dim=64):
#         super().__init__()
#         self.static_mlp = nn.Sequential(
#             nn.Linear(static_dim, 128),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(128, hidden_dim)
#         )
#         self.dynamic_transformer = TransformerEncoder(
#             input_dim=dynamic_dim, d_model=hidden_dim)
#         self.attention_fusion = AttentionFusion(hidden_dim)
#         self.classifier = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(hidden_dim, 2)
#         )
#
#     def forward(self, dynamic_sequence, static_features):
#         static_feat = self.static_mlp(static_features)
#         dynamic_feat = self.dynamic_transformer(dynamic_sequence)
#         fused = self.attention_fusion(static_feat, dynamic_feat)
#         return self.classifier(fused)
#
# # ---------------- 数据预处理 ----------------
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#     static_env = data.iloc[:, 4:4 + 19].values
#     rainfall_seq = data.iloc[:, 4 + 19:4 + 23].values
#
#     static_env = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         env_scaler = env_scaler or MinMaxScaler()
#         env_scaler.fit(static_env)
#         seq_scaler = seq_scaler or MinMaxScaler()
#         seq_scaler.fit(rainfall_seq)
#
#     static_env = env_scaler.transform(static_env)
#     rainfall_seq = seq_scaler.transform(rainfall_seq)
#     return static_env.astype(np.float32), rainfall_seq.astype(np.float32), y, env_scaler, seq_scaler
#
# # ---------------- 保存 / 加载 ----------------
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     with open(f'scalers_{random_seed}.pkl', 'wb') as f:
#         pickle.dump(dict(env_scaler=env_scaler,
#                          seq_scaler=seq_scaler,
#                          static_dim=static_dim,
#                          seq_dim=seq_dim), f)
#
# def load_scalers(random_seed=42):
#     with open(f'scalers_{random_seed}.pkl', 'rb') as f:
#         d = pickle.load(f)
#     return d['env_scaler'], d['seq_scaler'], d['static_dim'], d['seq_dim']
#
# # ---------------- 训练 ----------------
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     static_env_scaled, rainfall_seq_scaled, _, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train = int(len(pos_data) * 0.7)
#     neg_train = int(len(neg_data) * 0.7)
#     train_data = pd.concat([pos_data.iloc[:pos_train], neg_data.iloc[:neg_train]], ignore_index=True)
#     test_data  = pd.concat([pos_data.iloc[pos_train:], neg_data.iloc[neg_train:]], ignore_index=True)
#     y_train = np.concatenate([np.ones(pos_train), np.zeros(neg_train)])
#     y_test  = np.concatenate([np.ones(len(pos_data) - pos_train),
#                               np.zeros(len(neg_data) - neg_train)])
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test,  rainfall_seq_test,  _, _, _ = enhanced_preprocess_data(
#         test_data,  env_scaler, seq_scaler, fit_to_data=False)
#
#     # 对齐样本数
#     n_train = min(len(rainfall_seq_train), len(static_env_train), len(y_train))
#     n_test  = min(len(rainfall_seq_test),  len(static_env_test),  len(y_test))
#     rainfall_seq_train = rainfall_seq_train[:n_train]
#     static_env_train   = static_env_train[:n_train]
#     y_train            = y_train[:n_train]
#     rainfall_seq_test  = rainfall_seq_test[:n_test]
#     static_env_test    = static_env_test[:n_test]
#     y_test             = y_test[:n_test]
#
#     # 转 tensor，并统一 3-D (B,T,F)
#     rainfall_seq_train = torch.tensor(rainfall_seq_train, dtype=torch.float32)
#     rainfall_seq_test  = torch.tensor(rainfall_seq_test,  dtype=torch.float32)
#     if rainfall_seq_train.dim() == 2:
#         rainfall_seq_train = rainfall_seq_train.unsqueeze(1)
#     if rainfall_seq_test.dim() == 2:
#         rainfall_seq_test = rainfall_seq_test.unsqueeze(1)
#
#     train_loader = DataLoader(
#         TensorDataset(rainfall_seq_train,
#                       torch.tensor(static_env_train, dtype=torch.float32),
#                       torch.tensor(y_train, dtype=torch.long)),
#         batch_size=16, shuffle=True)
#     test_loader = DataLoader(
#         TensorDataset(rainfall_seq_test,
#                       torch.tensor(static_env_test, dtype=torch.float32),
#                       torch.tensor(y_test, dtype=torch.long)),
#         batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim    = rainfall_seq_train.shape[2]
#
#     model = ImprovedDPFIN(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     if verbose:
#         print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=2e-3, epochs=120,
#         steps_per_epoch=len(train_loader), pct_start=0.3)
#
#     best_f1 = 0
#     patience_cnt = 0
#     for epoch in range(200):
#         model.train()
#         for seq, static, y in train_loader:
#             seq, static, y = seq.to(device), static.to(device), y.to(device)
#             optimizer.zero_grad()
#             loss = criterion(model(seq, static), y)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()
#         scheduler.step()
#
#         model.eval()
#         y_true, y_pred, y_prob = [], [], []
#         with torch.no_grad():
#             for seq, static, y in test_loader:
#                 seq, static = seq.to(device), static.to(device)
#                 logits = model(seq, static)
#                 probs = torch.softmax(logits, dim=1).cpu().numpy()
#                 preds = (probs[:, 1] >= 0.6).astype(int)
#                 y_true.extend(y.numpy())
#                 y_pred.extend(preds)
#                 y_prob.extend(probs[:, 1])
#
#         metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#         if metrics['f1'] > best_f1:
#             best_f1 = metrics['f1']
#             patience_cnt = 0
#             torch.save(model.state_dict(), f'improved_dpfin_best_{random_seed}.pth')
#         else:
#             patience_cnt += 1
#         if patience_cnt >= 20:
#             print("Early stop.")
#             break
#
#     # ---------------- 重新用最佳模型在测试集上跑一次，打印统一格式 ----------------
#     model.load_state_dict(torch.load(f'improved_dpfin_best_{random_seed}.pth',
#                                      map_location=device))
#     model.eval()
#     y_true_final, y_pred_final, y_prob_final = [], [], []
#     with torch.no_grad():
#         for seq, static, y in test_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits = model(seq, static)
#             probs = torch.softmax(logits, dim=1).cpu().numpy()
#             preds = (probs[:, 1] >= 0.6).astype(int)
#             y_true_final.extend(y.numpy())
#             y_pred_final.extend(preds)
#             y_prob_final.extend(probs[:, 1])
#
#     best_metrics = _generate_pi_transformer_report(y_true_final, y_pred_final, y_prob_final)
#
#     # 计算混淆矩阵
#     df = pd.DataFrame({'label': y_true_final, 'pred': y_pred_final, 'prob': y_prob_final})
#     TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
#     FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
#     TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
#     FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()
#
#     # 统一打印
#     print("\n===== 优化后指标 =====")
#     print(f"优化后混淆矩阵 - TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("\n混合PI-Transformer训练完成!")
#     print(f"最终准确率分数: {best_metrics['accuracy']:.4f}")
#     print(f"最终精确率分数: {best_metrics['precision']:.4f}")
#     print(f"最终召回率分数: {best_metrics['recall']:.4f}")
#     print(f"最终F1分数: {best_metrics['f1']:.4f}")
#     print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
#     print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
#
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#     return best_metrics
#
# # ---------------- 主流程 ----------------
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#     prediction_data = load_data('20240526_prediction_samples.csv')
#     prediction_data.insert(0, 'dummy_label', 0)
#
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data, env_scaler=env_scaler, seq_scaler=seq_scaler, fit_to_data=False)
#
#     rainfall_seq_pred = torch.tensor(rainfall_seq_pred, dtype=torch.float32)
#     if rainfall_seq_pred.dim() == 2:
#         rainfall_seq_pred = rainfall_seq_pred.unsqueeze(1)
#
#     pred_loader = DataLoader(
#         TensorDataset(rainfall_seq_pred,
#                       torch.tensor(static_env_pred, dtype=torch.float32)),
#         batch_size=16, shuffle=False)
#
#     model = ImprovedDPFIN(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     model.load_state_dict(torch.load('improved_dpfin_best_42.pth', map_location=device))
#     model.eval()
#
#     risk_probs = []
#     with torch.no_grad():
#         for seq, static in pred_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits = model(seq, static)
#             risk_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
#
#     pd.DataFrame(np.array(risk_probs), columns=['similarity']).to_csv(
#         'improved_similarities_end2.csv', index=False)
#     print(f"0526 prediction done in {time.time() - t1:.2f}s")
"测试1改为GRU+MLP，19+4"  "测试10"
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler
#
# warnings.filterwarnings('ignore')
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
# # ---------------- 工具函数 ----------------
# def load_data(file_path):
#     return pd.read_csv(file_path, encoding='gbk')
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     df = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
#     FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
#     TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
#     FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()
#
#     precision = TP / (TP + FP) if TP + FP else 0
#     recall = TP / (TP + FN) if TP + FN else 0
#     f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
#     accuracy = (TP + TN) / len(df)
#     miss_rate = FN / (TP + FN) if TP + FN else 0
#     false_alarm = FP / (FP + TN) if FP + TN else 0
#
#     print(f"\n[类别分布] 正样本: {(df['label'] == 1).sum()}, 负样本: {(df['label'] == 0).sum()}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率: {accuracy:.2%}  精确率: {precision:.2%}  召回率: {recall:.2%}  F1: {f1:.2%}")
#     print(f"漏报率: {miss_rate:.2%}  误报率: {false_alarm:.2%}")
#     return dict(accuracy=accuracy, precision=precision, recall=recall, f1=f1,
#                 miss_rate=miss_rate, false_alarm=false_alarm)
#
# # ---------------- 动态分支：GRU 编码器（替换 Transformer） ----------------
# class GRUEncoder(nn.Module):
#     """
#     将原来的 TransformerEncoder 改为 GRU：
#     - 线性嵌入: input_dim -> d_model
#     - 双向 GRU: hidden_size=d_model, num_layers=2, dropout=0.1, batch_first=True, bidirectional=True
#     - 时间维自适应平均池化 -> (B, 2*d_model)
#     - 线性映射回 d_model，保持与静态分支维度一致，方便注意力融合
#     """
#     def __init__(self, input_dim=4, d_model=64, num_layers=2, dropout=0.1, bidirectional=True):
#         super().__init__()
#         self.embed = nn.Linear(input_dim, d_model)
#         self.gru = nn.GRU(
#             input_size=d_model,
#             hidden_size=d_model,
#             num_layers=num_layers,
#             dropout=dropout if num_layers > 1 else 0.0,
#             batch_first=True,
#             bidirectional=bidirectional
#         )
#         self.pool = nn.AdaptiveAvgPool1d(1)
#         out_dim = d_model * (2 if bidirectional else 1)
#         self.proj = nn.Linear(out_dim, d_model)
#
#     def forward(self, x):
#         # x: (B,T,F) 或 (B,F) -> 统一为 (B,T,F)
#         if x.dim() == 2:
#             x = x.unsqueeze(1)  # (B,1,F)
#         x = self.embed(x)       # (B,T,d_model)
#         y, _ = self.gru(x)      # (B,T, 2*d_model) if bidirectional else (B,T,d_model)
#         y = y.permute(0, 2, 1)  # (B, C, T)
#         y = self.pool(y).squeeze(-1)  # (B, C)
#         y = self.proj(y)        # (B, d_model)
#         return y
#
# # ---------------- Attention Fusion ----------------
# class AttentionFusion(nn.Module):
#     def __init__(self, feat_dim):
#         super().__init__()
#         self.att = nn.Sequential(
#             nn.Linear(feat_dim * 2, 64),
#             nn.Tanh(),
#             nn.Linear(64, 2),
#             nn.Softmax(dim=1)
#         )
#
#     def forward(self, static_feat, dynamic_feat):
#         combined = torch.cat([static_feat, dynamic_feat], dim=1)  # (B, 2*D)
#         w = self.att(combined)                                    # (B, 2)
#         fused = w[:, 0:1] * static_feat + w[:, 1:2] * dynamic_feat
#         return fused
#
# # ---------------- 改进模型（动态分支改为 GRU，其它保持不变） ----------------
# class ImprovedDPFIN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=4, hidden_dim=64):
#         super().__init__()
#         # 静态分支 MLP：不变
#         self.static_mlp = nn.Sequential(
#             nn.Linear(static_dim, 128),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(128, hidden_dim)
#         )
#         # 动态分支：Transformer -> GRU
#         self.dynamic_encoder = GRUEncoder(
#             input_dim=dynamic_dim,
#             d_model=hidden_dim,
#             num_layers=2,
#             dropout=0.1,
#             bidirectional=True
#         )
#         # 双分支注意力融合：不变
#         self.attention_fusion = AttentionFusion(hidden_dim)
#         # 分类头：不变
#         self.classifier = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(hidden_dim, 2)
#         )
#
#     def forward(self, dynamic_sequence, static_features):
#         static_feat = self.static_mlp(static_features)           # (B, D)
#         dynamic_feat = self.dynamic_encoder(dynamic_sequence)    # (B, D)
#         fused = self.attention_fusion(static_feat, dynamic_feat) # (B, D)
#         return self.classifier(fused)                            # (B, 2)
#
# # ---------------- 数据预处理 ----------------
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#     static_env = data.iloc[:, 4:4 + 19].values
#     rainfall_seq = data.iloc[:, 4 + 19:4 + 23].values
#
#     static_env = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         env_scaler = env_scaler or MinMaxScaler()
#         env_scaler.fit(static_env)
#         seq_scaler = seq_scaler or MinMaxScaler()
#         seq_scaler.fit(rainfall_seq)
#
#     static_env = env_scaler.transform(static_env)
#     rainfall_seq = seq_scaler.transform(rainfall_seq)
#     return static_env.astype(np.float32), rainfall_seq.astype(np.float32), y, env_scaler, seq_scaler
#
# # ---------------- 保存 / 加载 ----------------
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     with open(f'scalers_{random_seed}.pkl', 'wb') as f:
#         pickle.dump(dict(env_scaler=env_scaler,
#                          seq_scaler=seq_scaler,
#                          static_dim=static_dim,
#                          seq_dim=seq_dim), f)
#
# def load_scalers(random_seed=42):
#     with open(f'scalers_{random_seed}.pkl', 'rb') as f:
#         d = pickle.load(f)
#     return d['env_scaler'], d['seq_scaler'], d['static_dim'], d['seq_dim']
#
# # ---------------- 训练 ----------------
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     static_env_scaled, rainfall_seq_scaled, _, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train = int(len(pos_data) * 0.7)
#     neg_train = int(len(neg_data) * 0.7)
#     train_data = pd.concat([pos_data.iloc[:pos_train], neg_data.iloc[:neg_train]], ignore_index=True)
#     test_data  = pd.concat([pos_data.iloc[pos_train:], neg_data.iloc[neg_train:]], ignore_index=True)
#     y_train = np.concatenate([np.ones(pos_train), np.zeros(neg_train)])
#     y_test  = np.concatenate([np.ones(len(pos_data) - pos_train),
#                               np.zeros(len(neg_data) - neg_train)])
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test,  rainfall_seq_test,  _, _, _ = enhanced_preprocess_data(
#         test_data,  env_scaler, seq_scaler, fit_to_data=False)
#
#     # 对齐样本数
#     n_train = min(len(rainfall_seq_train), len(static_env_train), len(y_train))
#     n_test  = min(len(rainfall_seq_test),  len(static_env_test),  len(y_test))
#     rainfall_seq_train = rainfall_seq_train[:n_train]
#     static_env_train   = static_env_train[:n_train]
#     y_train            = y_train[:n_train]
#     rainfall_seq_test  = rainfall_seq_test[:n_test]
#     static_env_test    = static_env_test[:n_test]
#     y_test             = y_test[:n_test]
#
#     # 转 tensor，并统一 3-D (B,T,F)
#     rainfall_seq_train = torch.tensor(rainfall_seq_train, dtype=torch.float32)
#     rainfall_seq_test  = torch.tensor(rainfall_seq_test,  dtype=torch.float32)
#     if rainfall_seq_train.dim() == 2:
#         rainfall_seq_train = rainfall_seq_train.unsqueeze(1)
#     if rainfall_seq_test.dim() == 2:
#         rainfall_seq_test = rainfall_seq_test.unsqueeze(1)
#
#     train_loader = DataLoader(
#         TensorDataset(rainfall_seq_train,
#                       torch.tensor(static_env_train, dtype=torch.float32),
#                       torch.tensor(y_train, dtype=torch.long)),
#         batch_size=16, shuffle=True)
#     test_loader = DataLoader(
#         TensorDataset(rainfall_seq_test,
#                       torch.tensor(static_env_test, dtype=torch.float32),
#                       torch.tensor(y_test, dtype=torch.long)),
#         batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim    = rainfall_seq_train.shape[2]
#
#     model = ImprovedDPFIN(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     if verbose:
#         print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=2e-3, epochs=120,
#         steps_per_epoch=len(train_loader), pct_start=0.3)
#
#     best_f1 = 0
#     patience_cnt = 0
#     for epoch in range(200):
#         model.train()
#         for seq, static, y in train_loader:
#             seq, static, y = seq.to(device), static.to(device), y.to(device)
#             optimizer.zero_grad()
#             loss = criterion(model(seq, static), y)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()
#         scheduler.step()
#
#         model.eval()
#         y_true, y_pred, y_prob = [], [], []
#         with torch.no_grad():
#             for seq, static, y in test_loader:
#                 seq, static = seq.to(device), static.to(device)
#                 logits = model(seq, static)
#                 probs = torch.softmax(logits, dim=1).cpu().numpy()
#                 preds = (probs[:, 1] >= 0.6).astype(int)
#                 y_true.extend(y.numpy())
#                 y_pred.extend(preds)
#                 y_prob.extend(probs[:, 1])
#
#         metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#         if metrics['f1'] > best_f1:
#             best_f1 = metrics['f1']
#             patience_cnt = 0
#             torch.save(model.state_dict(), f'improved_dpfin_best_{random_seed}.pth')
#         else:
#             patience_cnt += 1
#         if patience_cnt >= 20:
#             print("Early stop.")
#             break
#
#     # ---------------- 重新用最佳模型在测试集上跑一次，打印统一格式 ----------------
#     model.load_state_dict(torch.load(f'improved_dpfin_best_{random_seed}.pth',
#                                      map_location=device))
#     model.eval()
#     y_true_final, y_pred_final, y_prob_final = [], [], []
#     with torch.no_grad():
#         for seq, static, y in test_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits = model(seq, static)
#             probs = torch.softmax(logits, dim=1).cpu().numpy()
#             preds = (probs[:, 1] >= 0.6).astype(int)
#             y_true_final.extend(y.numpy())
#             y_pred_final.extend(preds)
#             y_prob_final.extend(probs[:, 1])
#
#     best_metrics = _generate_pi_transformer_report(y_true_final, y_pred_final, y_prob_final)
#
#     # 计算混淆矩阵
#     df = pd.DataFrame({'label': y_true_final, 'pred': y_pred_final, 'prob': y_prob_final})
#     TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
#     FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
#     TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
#     FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()
#
#     # 统一打印
#     print("\n===== 优化后指标 =====")
#     print(f"优化后混淆矩阵 - TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("\n混合GRU模型训练完成!")
#     print(f"最终准确率分数: {best_metrics['accuracy']:.4f}")
#     print(f"最终精确率分数: {best_metrics['precision']:.4f}")
#     print(f"最终召回率分数: {best_metrics['recall']:.4f}")
#     print(f"最终F1分数: {best_metrics['f1']:.4f}")
#     print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
#     print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#     return best_metrics
#
# # ---------------- 主流程 ----------------
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#     prediction_data = load_data('20240526_prediction_samples.csv')
#     prediction_data.insert(0, 'dummy_label', 0)
#
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data, env_scaler=env_scaler, seq_scaler=seq_scaler, fit_to_data=False)
#
#     rainfall_seq_pred = torch.tensor(rainfall_seq_pred, dtype=torch.float32)
#     if rainfall_seq_pred.dim() == 2:
#         rainfall_seq_pred = rainfall_seq_pred.unsqueeze(1)
#
#     pred_loader = DataLoader(
#         TensorDataset(rainfall_seq_pred,
#                       torch.tensor(static_env_pred, dtype=torch.float32)),
#         batch_size=16, shuffle=False)
#
#     model = ImprovedDPFIN(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     model.load_state_dict(torch.load('improved_dpfin_best_42.pth', map_location=device))
#     model.eval()
#
#     risk_probs = []
#     with torch.no_grad():
#         for seq, static in pred_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits = model(seq, static)
#             risk_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
#
#     pd.DataFrame(np.array(risk_probs), columns=['similarity']).to_csv(
#         'improved_similarities_end2.csv', index=False)
#     print(f"0526 prediction done in {time.time() - t1:.2f}s")
"FILM" "测试11"
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler
#
# warnings.filterwarnings('ignore')
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
# # ---------------- 工具函数 ----------------
# def load_data(file_path):
#     return pd.read_csv(file_path, encoding='gbk')
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     df = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
#     FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
#     TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
#     FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()
#
#     precision = TP / (TP + FP) if TP + FP else 0
#     recall = TP / (TP + FN) if TP + FN else 0
#     f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
#     accuracy = (TP + TN) / len(df)
#     miss_rate = FN / (TP + FN) if TP + FN else 0
#     false_alarm = FP / (FP + TN) if FP + TN else 0
#
#     print(f"\n[类别分布] 正样本: {(df['label'] == 1).sum()}, 负样本: {(df['label'] == 0).sum()}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率: {accuracy:.2%}  精确率: {precision:.2%}  召回率: {recall:.2%}  F1: {f1:.2%}")
#     print(f"漏报率: {miss_rate:.2%}  误报率: {false_alarm:.2%}")
#     return dict(accuracy=accuracy, precision=precision, recall=recall, f1=f1,
#                 miss_rate=miss_rate, false_alarm=false_alarm)
#
# # ---------------- 动态分支：GRU 编码器 ----------------
# class GRUEncoder(nn.Module):
#     """
#     GRU 编码器：embed -> BiGRU(num_layers=2) -> avgpool -> proj 回 d_model
#     """
#     def __init__(self, input_dim=4, d_model=64, num_layers=2, dropout=0.1, bidirectional=True):
#         super().__init__()
#         self.embed = nn.Linear(input_dim, d_model)
#         self.gru = nn.GRU(
#             input_size=d_model,
#             hidden_size=d_model,
#             num_layers=num_layers,
#             dropout=dropout if num_layers > 1 else 0.0,
#             batch_first=True,
#             bidirectional=bidirectional
#         )
#         self.pool = nn.AdaptiveAvgPool1d(1)
#         out_dim = d_model * (2 if bidirectional else 1)
#         self.proj = nn.Linear(out_dim, d_model)
#
#     def forward(self, x):
#         # x: (B,T,F) or (B,F)
#         if x.dim() == 2:
#             x = x.unsqueeze(1)  # (B,1,F)
#         x = self.embed(x)       # (B,T,d_model)
#         y, _ = self.gru(x)      # (B,T, 2*d_model) if bidirectional else (B,T,d_model)
#         y = y.permute(0, 2, 1)  # (B, C, T)
#         y = self.pool(y).squeeze(-1)  # (B, C)
#         y = self.proj(y)        # (B, d_model)
#         return y
#
# # ---------------- FiLM 模块 ----------------
# class FiLMModulation(nn.Module):
#     """
#     给定 cond (dynamic embedding)，生成 gamma, beta 用于调制 static_hidden:
#       out = gamma * static_hidden + beta
#     """
#     def __init__(self, cond_dim, target_dim):
#         super().__init__()
#         self.fc = nn.Linear(cond_dim, target_dim * 2)
#         # 初始化小一些（更稳定）
#         nn.init.zeros_(self.fc.bias)
#
#     def forward(self, static_h, cond):
#         # static_h: (B, target_dim)
#         # cond: (B, cond_dim)
#         gb = self.fc(cond)             # (B, 2*D)
#         gamma, beta = gb.chunk(2, dim=1)
#         return gamma * static_h + beta
#
# # ---------------- Attention Fusion（保留） ----------------
# class AttentionFusion(nn.Module):
#     def __init__(self, feat_dim):
#         super().__init__()
#         self.att = nn.Sequential(
#             nn.Linear(feat_dim * 2, 64),
#             nn.Tanh(),
#             nn.Linear(64, 2),
#             nn.Softmax(dim=1)
#         )
#
#     def forward(self, static_feat, dynamic_feat):
#         combined = torch.cat([static_feat, dynamic_feat], dim=1)  # (B, 2*D)
#         w = self.att(combined)                                    # (B, 2)
#         fused = w[:, 0:1] * static_feat + w[:, 1:2] * dynamic_feat
#         return fused
#
# # ---------------- 改进模型：FiLM 版本 ----------------
# class ImprovedDPFIN_FiLM(nn.Module):
#     """
#     静态分支拆分为 before -> FiLM -> after。
#     动态分支 GRU 编码后同时作为 FiLM 的 cond 和 AttentionFusion 的一支输入。
#     """
#     def __init__(self, static_dim=19, dynamic_dim=4, hidden_dim=64):
#         super().__init__()
#         # static: before part (产出 target_dim 大小的表示)
#         self.static_before = nn.Sequential(
#             nn.Linear(static_dim, 128),
#             nn.ReLU()
#         )
#         self.target_dim = 128  # 用于 FiLM 调制的通道数（中间维度）
#         # FiLM: dynamic -> (gamma,beta) for target_dim
#         self.film = FiLMModulation(cond_dim=hidden_dim, target_dim=self.target_dim)
#         # static: after part (把调制后映射到 hidden_dim)
#         self.static_after = nn.Sequential(
#             nn.Dropout(0.3),
#             nn.Linear(self.target_dim, hidden_dim)
#         )
#
#         # dynamic encoder (GRU)
#         self.dynamic_encoder = GRUEncoder(
#             input_dim=dynamic_dim,
#             d_model=hidden_dim,
#             num_layers=2,
#             dropout=0.1,
#             bidirectional=True
#         )
#         # Attention fusion (最终再融合一次静态/动态)
#         self.attention_fusion = AttentionFusion(hidden_dim)
#         # classifier
#         self.classifier = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(hidden_dim, 2)
#         )
#
#     def forward(self, dynamic_sequence, static_features):
#         # static_features: (B, static_dim)
#         static_h = self.static_before(static_features)    # (B, target_dim=128)
#         # dynamic feature (B, hidden_dim)
#         dynamic_feat = self.dynamic_encoder(dynamic_sequence)
#         # apply FiLM: dynamic_feat conditions static_h
#         static_mod = self.film(static_h, dynamic_feat)    # (B, target_dim)
#         static_feat = self.static_after(static_mod)       # (B, hidden_dim)
#         # final fusion and classification
#         fused = self.attention_fusion(static_feat, dynamic_feat)
#         return self.classifier(fused)
#
# # ---------------- 数据预处理 ----------------
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#     static_env = data.iloc[:, 4:4 + 19].values
#     rainfall_seq = data.iloc[:, 4 + 19:4 + 23].values
#
#     static_env = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         env_scaler = env_scaler or MinMaxScaler()
#         env_scaler.fit(static_env)
#         seq_scaler = seq_scaler or MinMaxScaler()
#         seq_scaler.fit(rainfall_seq)
#
#     static_env = env_scaler.transform(static_env)
#     rainfall_seq = seq_scaler.transform(rainfall_seq)
#     return static_env.astype(np.float32), rainfall_seq.astype(np.float32), y, env_scaler, seq_scaler
#
# # ---------------- 保存 / 加载 ----------------
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     with open(f'scalers_{random_seed}.pkl', 'wb') as f:
#         pickle.dump(dict(env_scaler=env_scaler,
#                          seq_scaler=seq_scaler,
#                          static_dim=static_dim,
#                          seq_dim=seq_dim), f)
#
# def load_scalers(random_seed=42):
#     with open(f'scalers_{random_seed}.pkl', 'rb') as f:
#         d = pickle.load(f)
#     return d['env_scaler'], d['seq_scaler'], d['static_dim'], d['seq_dim']
#
# # ---------------- 训练 ----------------
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     static_env_scaled, rainfall_seq_scaled, _, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train = int(len(pos_data) * 0.7)
#     neg_train = int(len(neg_data) * 0.7)
#     train_data = pd.concat([pos_data.iloc[:pos_train], neg_data.iloc[:neg_train]], ignore_index=True)
#     test_data  = pd.concat([pos_data.iloc[pos_train:], neg_data.iloc[neg_train:]], ignore_index=True)
#     y_train = np.concatenate([np.ones(pos_train), np.zeros(neg_train)])
#     y_test  = np.concatenate([np.ones(len(pos_data) - pos_train),
#                               np.zeros(len(neg_data) - neg_train)])
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test,  rainfall_seq_test,  _, _, _ = enhanced_preprocess_data(
#         test_data,  env_scaler, seq_scaler, fit_to_data=False)
#
#     # 对齐样本数
#     n_train = min(len(rainfall_seq_train), len(static_env_train), len(y_train))
#     n_test  = min(len(rainfall_seq_test),  len(static_env_test),  len(y_test))
#     rainfall_seq_train = rainfall_seq_train[:n_train]
#     static_env_train   = static_env_train[:n_train]
#     y_train            = y_train[:n_train]
#     rainfall_seq_test  = rainfall_seq_test[:n_test]
#     static_env_test    = static_env_test[:n_test]
#     y_test             = y_test[:n_test]
#
#     # 转 tensor，并统一 3-D (B,T,F)
#     rainfall_seq_train = torch.tensor(rainfall_seq_train, dtype=torch.float32)
#     rainfall_seq_test  = torch.tensor(rainfall_seq_test,  dtype=torch.float32)
#     if rainfall_seq_train.dim() == 2:
#         rainfall_seq_train = rainfall_seq_train.unsqueeze(1)
#     if rainfall_seq_test.dim() == 2:
#         rainfall_seq_test = rainfall_seq_test.unsqueeze(1)
#
#     train_loader = DataLoader(
#         TensorDataset(rainfall_seq_train,
#                       torch.tensor(static_env_train, dtype=torch.float32),
#                       torch.tensor(y_train, dtype=torch.long)),
#         batch_size=16, shuffle=True)
#     test_loader = DataLoader(
#         TensorDataset(rainfall_seq_test,
#                       torch.tensor(static_env_test, dtype=torch.float32),
#                       torch.tensor(y_test, dtype=torch.long)),
#         batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim    = rainfall_seq_train.shape[2]
#
#     model = ImprovedDPFIN_FiLM(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     if verbose:
#         print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=2e-3, epochs=120,
#         steps_per_epoch=len(train_loader), pct_start=0.3)
#
#     best_f1 = 0
#     patience_cnt = 0
#     for epoch in range(200):
#         model.train()
#         for seq, static, y in train_loader:
#             seq, static, y = seq.to(device), static.to(device), y.to(device)
#             optimizer.zero_grad()
#             loss = criterion(model(seq, static), y)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()
#         scheduler.step()
#
#         model.eval()
#         y_true, y_pred, y_prob = [], [], []
#         with torch.no_grad():
#             for seq, static, y in test_loader:
#                 seq, static = seq.to(device), static.to(device)
#                 logits = model(seq, static)
#                 probs = torch.softmax(logits, dim=1).cpu().numpy()
#                 preds = (probs[:, 1] >= 0.6).astype(int)
#                 y_true.extend(y.numpy())
#                 y_pred.extend(preds)
#                 y_prob.extend(probs[:, 1])
#
#         metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#         if metrics['f1'] > best_f1:
#             best_f1 = metrics['f1']
#             patience_cnt = 0
#             torch.save(model.state_dict(), f'improved_dpfin_best_{random_seed}.pth')
#         else:
#             patience_cnt += 1
#         if patience_cnt >= 20:
#             print("Early stop.")
#             break
#
#     # ---------------- 重新用最佳模型在测试集上跑一次，打印统一格式 ----------------
#     model.load_state_dict(torch.load(f'improved_dpfin_best_{random_seed}.pth',
#                                      map_location=device))
#     model.eval()
#     y_true_final, y_pred_final, y_prob_final = [], [], []
#     with torch.no_grad():
#         for seq, static, y in test_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits = model(seq, static)
#             probs = torch.softmax(logits, dim=1).cpu().numpy()
#             preds = (probs[:, 1] >= 0.6).astype(int)
#             y_true_final.extend(y.numpy())
#             y_pred_final.extend(preds)
#             y_prob_final.extend(probs[:, 1])
#
#     best_metrics = _generate_pi_transformer_report(y_true_final, y_pred_final, y_prob_final)
#
#     # 计算混淆矩阵
#     df = pd.DataFrame({'label': y_true_final, 'pred': y_pred_final, 'prob': y_prob_final})
#     TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
#     FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
#     TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
#     FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()
#
#     # 统一打印
#     print("\n===== 优化后指标 =====")
#     print(f"优化后混淆矩阵 - TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("\n混合FiLM-GRU模型训练完成!")
#     print(f"最终准确率分数: {best_metrics['accuracy']:.4f}")
#     print(f"最终精确率分数: {best_metrics['precision']:.4f}")
#     print(f"最终召回率分数: {best_metrics['recall']:.4f}")
#     print(f"最终F1分数: {best_metrics['f1']:.4f}")
#     print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
#     print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#     return best_metrics
#
# # ---------------- 主流程 ----------------
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#     prediction_data = load_data('20240526_prediction_samples.csv')
#     prediction_data.insert(0, 'dummy_label', 0)
#
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data, env_scaler=env_scaler, seq_scaler=seq_scaler, fit_to_data=False)
#
#     rainfall_seq_pred = torch.tensor(rainfall_seq_pred, dtype=torch.float32)
#     if rainfall_seq_pred.dim() == 2:
#         rainfall_seq_pred = rainfall_seq_pred.unsqueeze(1)
#
#     pred_loader = DataLoader(
#         TensorDataset(rainfall_seq_pred,
#                       torch.tensor(static_env_pred, dtype=torch.float32)),
#         batch_size=16, shuffle=False)
#
#     model = ImprovedDPFIN_FiLM(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     model.load_state_dict(torch.load('improved_dpfin_best_42.pth', map_location=device))
#     model.eval()
#
#     risk_probs = []
#     with torch.no_grad():
#         for seq, static in pred_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits = model(seq, static)
#             risk_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
#
#     pd.DataFrame(np.array(risk_probs), columns=['similarity']).to_csv(
#         'improved_similarities_end2.csv', index=False)
#     print(f"0526 prediction done in {time.time() - t1:.2f}s")
"FILM+交叉注意力"  "测试12"
# ----------------------------------------------------------
# 混合 FiLM-GRU 模型：将 AttentionFusion 替换为 Cross-Attention
# ----------------------------------------------------------
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# import pandas as pd
# import numpy as np
# import time
# import warnings
# import pickle
# import os
# from sklearn.preprocessing import MinMaxScaler
#
# warnings.filterwarnings('ignore')
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#
# # ---------------- 工具函数 ----------------
# def load_data(file_path):
#     return pd.read_csv(file_path, encoding='gbk')
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     df = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
#     FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
#     TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
#     FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()
#
#     precision = TP / (TP + FP) if TP + FP else 0
#     recall = TP / (TP + FN) if TP + FN else 0
#     f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
#     accuracy = (TP + TN) / len(df)
#     miss_rate = FN / (TP + FN) if TP + FN else 0
#     false_alarm = FP / (FP + TN) if FP + TN else 0
#
#     print(f"\n[类别分布] 正样本: {(df['label'] == 1).sum()}, 负样本: {(df['label'] == 0).sum()}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率: {accuracy:.2%}  精确率: {precision:.2%}  召回率: {recall:.2%}  F1: {f1:.2%}")
#     print(f"漏报率: {miss_rate:.2%}  误报率: {false_alarm:.2%}")
#     return dict(accuracy=accuracy, precision=precision, recall=recall, f1=f1,
#                 miss_rate=miss_rate, false_alarm=false_alarm)
#
# # ---------------- 动态分支：GRU 编码器 ----------------
# class GRUEncoder(nn.Module):
#     def __init__(self, input_dim=4, d_model=64, num_layers=2, dropout=0.1, bidirectional=True):
#         super().__init__()
#         self.embed = nn.Linear(input_dim, d_model)
#         self.gru = nn.GRU(
#             input_size=d_model,
#             hidden_size=d_model,
#             num_layers=num_layers,
#             dropout=dropout if num_layers > 1 else 0.0,
#             batch_first=True,
#             bidirectional=bidirectional
#         )
#         self.pool = nn.AdaptiveAvgPool1d(1)
#         out_dim = d_model * (2 if bidirectional else 1)
#         self.proj = nn.Linear(out_dim, d_model)
#
#     def forward(self, x):
#         if x.dim() == 2:
#             x = x.unsqueeze(1)
#         x = self.embed(x)
#         y, _ = self.gru(x)
#         y = y.permute(0, 2, 1)
#         y = self.pool(y).squeeze(-1)
#         y = self.proj(y)
#         return y
#
# # ---------------- FiLM 模块 ----------------
# class FiLMModulation(nn.Module):
#     def __init__(self, cond_dim, target_dim):
#         super().__init__()
#         self.fc = nn.Linear(cond_dim, target_dim * 2)
#         nn.init.zeros_(self.fc.bias)
#
#     def forward(self, static_h, cond):
#         gb = self.fc(cond)
#         gamma, beta = gb.chunk(2, dim=1)
#         return gamma * static_h + beta
#
# # ---------------- Cross-Attention 替换原 AttentionFusion ----------------
# class CrossAttention(nn.Module):
#     def __init__(self, feat_dim, num_heads=4):
#         super().__init__()
#         assert feat_dim % num_heads == 0
#         self.feat_dim = feat_dim
#         self.num_heads = num_heads
#         self.head_dim = feat_dim // num_heads
#
#         self.q_linear = nn.Linear(feat_dim, feat_dim)
#         self.k_linear = nn.Linear(feat_dim, feat_dim)
#         self.v_linear = nn.Linear(feat_dim, feat_dim)
#         self.out_linear = nn.Linear(feat_dim, feat_dim)
#
#         self.norm1 = nn.LayerNorm(feat_dim)
#         self.norm2 = nn.LayerNorm(feat_dim)
#         self.dropout = nn.Dropout(0.1)
#
#         self.ffn = nn.Sequential(
#             nn.Linear(feat_dim, feat_dim * 2),
#             nn.GELU(),
#             nn.Dropout(0.1),
#             nn.Linear(feat_dim * 2, feat_dim),
#             nn.Dropout(0.1)
#         )
#
#     def forward(self, static_feat, dynamic_feat):
#         # static_feat: (B, D)  -> K/V
#         # dynamic_feat: (B, D) -> Q
#         residual = dynamic_feat
#         B, D = static_feat.shape
#
#         Q = self.q_linear(dynamic_feat).view(B, self.num_heads, self.head_dim)
#         K = self.k_linear(static_feat).view(B, self.num_heads, self.head_dim)
#         V = self.v_linear(static_feat).view(B, self.num_heads, self.head_dim)
#
#         scores = torch.einsum("bhd,bhd->bh", Q, K) / (self.head_dim ** 0.5)
#         attn = torch.softmax(scores, dim=-1)
#         out = torch.einsum("bh,bhd->bhd", attn, V).reshape(B, D)
#         out = self.out_linear(out)
#
#         out = self.norm1(out + residual)
#         ffn_out = self.ffn(out)
#         return self.norm2(ffn_out + out)
#
# # ---------------- 改进模型：FiLM + Cross-Attention ----------------
# class ImprovedDPFIN_FiLM(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=4, hidden_dim=64):
#         super().__init__()
#         self.static_before = nn.Sequential(
#             nn.Linear(static_dim, 128),
#             nn.ReLU()
#         )
#         self.target_dim = 128
#         self.film = FiLMModulation(cond_dim=hidden_dim, target_dim=self.target_dim)
#         self.static_after = nn.Sequential(
#             nn.Dropout(0.3),
#             nn.Linear(self.target_dim, hidden_dim)
#         )
#         self.dynamic_encoder = GRUEncoder(
#             input_dim=dynamic_dim,
#             d_model=hidden_dim,
#             num_layers=2,
#             dropout=0.1,
#             bidirectional=True
#         )
#         # 唯一改动：CrossAttention 替换 AttentionFusion
#         self.attention_fusion = CrossAttention(hidden_dim)
#         self.classifier = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(0.3),
#             nn.Linear(hidden_dim, 2)
#         )
#
#     def forward(self, dynamic_sequence, static_features):
#         static_h = self.static_before(static_features)
#         dynamic_feat = self.dynamic_encoder(dynamic_sequence)
#         static_mod = self.film(static_h, dynamic_feat)
#         static_feat = self.static_after(static_mod)
#         fused = self.attention_fusion(static_feat, dynamic_feat)
#         return self.classifier(fused)
#
# # ---------------- 数据预处理 ----------------
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit_to_data=False):
#     y = data.iloc[:, 0].values
#     static_env = data.iloc[:, 4:4 + 19].values
#     rainfall_seq = data.iloc[:, 4 + 19:4 + 23].values
#
#     static_env = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit_to_data:
#         env_scaler = env_scaler or MinMaxScaler()
#         env_scaler.fit(static_env)
#         seq_scaler = seq_scaler or MinMaxScaler()
#         seq_scaler.fit(rainfall_seq)
#
#     static_env = env_scaler.transform(static_env)
#     rainfall_seq = seq_scaler.transform(rainfall_seq)
#     return static_env.astype(np.float32), rainfall_seq.astype(np.float32), y, env_scaler, seq_scaler
#
# # ---------------- 保存 / 加载 ----------------
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed=42):
#     with open(f'scalers_{random_seed}.pkl', 'wb') as f:
#         pickle.dump(dict(env_scaler=env_scaler,
#                          seq_scaler=seq_scaler,
#                          static_dim=static_dim,
#                          seq_dim=seq_dim), f)
#
# def load_scalers(random_seed=42):
#     with open(f'scalers_{random_seed}.pkl', 'rb') as f:
#         d = pickle.load(f)
#     return d['env_scaler'], d['seq_scaler'], d['static_dim'], d['seq_dim']
#
# # ---------------- 训练 ----------------
# def train_dpfin_with_save(random_seed=42, verbose=True):
#     torch.manual_seed(random_seed)
#     np.random.seed(random_seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(random_seed)
#
#     pos_data = load_data("危险性样本集正.csv")
#     neg_data = load_data("危险性样本集负1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#
#     prediction_file_path = '20240526_prediction_samples.csv'
#     prediction_data = load_data(prediction_file_path)
#     combined_data = pd.concat([all_data, prediction_data], ignore_index=True)
#
#     static_env_scaled, rainfall_seq_scaled, _, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined_data, fit_to_data=True)
#
#     pos_train = int(len(pos_data) * 0.7)
#     neg_train = int(len(neg_data) * 0.7)
#     train_data = pd.concat([pos_data.iloc[:pos_train], neg_data.iloc[:neg_train]], ignore_index=True)
#     test_data  = pd.concat([pos_data.iloc[pos_train:], neg_data.iloc[neg_train:]], ignore_index=True)
#     y_train = np.concatenate([np.ones(pos_train), np.zeros(neg_train)])
#     y_test  = np.concatenate([np.ones(len(pos_data) - pos_train),
#                               np.zeros(len(neg_data) - neg_train)])
#
#     static_env_train, rainfall_seq_train, _, _, _ = enhanced_preprocess_data(
#         train_data, env_scaler, seq_scaler, fit_to_data=False)
#     static_env_test,  rainfall_seq_test,  _, _, _ = enhanced_preprocess_data(
#         test_data,  env_scaler, seq_scaler, fit_to_data=False)
#
#     n_train = min(len(rainfall_seq_train), len(static_env_train), len(y_train))
#     n_test  = min(len(rainfall_seq_test),  len(static_env_test),  len(y_test))
#     rainfall_seq_train = rainfall_seq_train[:n_train]
#     static_env_train   = static_env_train[:n_train]
#     y_train            = y_train[:n_train]
#     rainfall_seq_test  = rainfall_seq_test[:n_test]
#     static_env_test    = static_env_test[:n_test]
#     y_test             = y_test[:n_test]
#
#     rainfall_seq_train = torch.tensor(rainfall_seq_train, dtype=torch.float32)
#     rainfall_seq_test  = torch.tensor(rainfall_seq_test,  dtype=torch.float32)
#     if rainfall_seq_train.dim() == 2:
#         rainfall_seq_train = rainfall_seq_train.unsqueeze(1)
#     if rainfall_seq_test.dim() == 2:
#         rainfall_seq_test = rainfall_seq_test.unsqueeze(1)
#
#     train_loader = DataLoader(
#         TensorDataset(rainfall_seq_train,
#                       torch.tensor(static_env_train, dtype=torch.float32),
#                       torch.tensor(y_train, dtype=torch.long)),
#         batch_size=16, shuffle=True)
#     test_loader = DataLoader(
#         TensorDataset(rainfall_seq_test,
#                       torch.tensor(static_env_test, dtype=torch.float32),
#                       torch.tensor(y_test, dtype=torch.long)),
#         batch_size=16, shuffle=False)
#
#     static_dim = static_env_train.shape[1]
#     seq_dim    = rainfall_seq_train.shape[2]
#
#     model = ImprovedDPFIN_FiLM(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     if verbose:
#         print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=2e-3, epochs=120,
#         steps_per_epoch=len(train_loader), pct_start=0.3)
#
#     best_f1 = 0
#     patience_cnt = 0
#     for epoch in range(200):
#         model.train()
#         for seq, static, y in train_loader:
#             seq, static, y = seq.to(device), static.to(device), y.to(device)
#             optimizer.zero_grad()
#             loss = criterion(model(seq, static), y)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()
#         scheduler.step()
#
#         model.eval()
#         y_true, y_pred, y_prob = [], [], []
#         with torch.no_grad():
#             for seq, static, y in test_loader:
#                 seq, static = seq.to(device), static.to(device)
#                 logits = model(seq, static)
#                 probs = torch.softmax(logits, dim=1).cpu().numpy()
#                 preds = (probs[:, 1] >= 0.6).astype(int)
#                 y_true.extend(y.numpy())
#                 y_pred.extend(preds)
#                 y_prob.extend(probs[:, 1])
#
#         metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#         if metrics['f1'] > best_f1:
#             best_f1 = metrics['f1']
#             patience_cnt = 0
#             torch.save(model.state_dict(), f'improved_dpfin_best_{random_seed}.pth')
#         else:
#             patience_cnt += 1
#         if patience_cnt >= 20:
#             print("Early stop.")
#             break
#
#     model.load_state_dict(torch.load(f'improved_dpfin_best_{random_seed}.pth', map_location=device))
#     model.eval()
#     y_true_final, y_pred_final, y_prob_final = [], [], []
#     with torch.no_grad():
#         for seq, static, y in test_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits = model(seq, static)
#             probs = torch.softmax(logits, dim=1).cpu().numpy()
#             preds = (probs[:, 1] >= 0.6).astype(int)
#             y_true_final.extend(y.numpy())
#             y_pred_final.extend(preds)
#             y_prob_final.extend(probs[:, 1])
#
#     best_metrics = _generate_pi_transformer_report(y_true_final, y_pred_final, y_prob_final)
#
#     df = pd.DataFrame({'label': y_true_final, 'pred': y_pred_final, 'prob': y_prob_final})
#     TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
#     FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
#     TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
#     FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()
#
#     print("\n===== 优化后指标 =====")
#     print(f"优化后混淆矩阵 - TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("\n混合FiLM-GRU模型训练完成!")
#     print(f"最终准确率分数: {best_metrics['accuracy']:.4f}")
#     print(f"最终精确率分数: {best_metrics['precision']:.4f}")
#     print(f"最终召回率分数: {best_metrics['recall']:.4f}")
#     print(f"最终F1分数: {best_metrics['f1']:.4f}")
#     print(f"漏报率 (Miss Rate): {best_metrics['miss_rate']:.4f}")
#     print(f"误报率 (False Alarm): {best_metrics['false_alarm']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, random_seed)
#     return best_metrics
#
# # ---------------- 主流程 ----------------
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
#     t1 = time.time()
#     train_result = train_dpfin_with_save(random_seed=42, verbose=True)
#
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(42)
#     prediction_data = load_data('20240526_prediction_samples.csv')
#     prediction_data.insert(0, 'dummy_label', 0)
#
#     static_env_pred, rainfall_seq_pred, _, _, _ = enhanced_preprocess_data(
#         prediction_data, env_scaler=env_scaler, seq_scaler=seq_scaler, fit_to_data=False)
#
#     rainfall_seq_pred = torch.tensor(rainfall_seq_pred, dtype=torch.float32)
#     if rainfall_seq_pred.dim() == 2:
#         rainfall_seq_pred = rainfall_seq_pred.unsqueeze(1)
#
#     pred_loader = DataLoader(
#         TensorDataset(rainfall_seq_pred,
#                       torch.tensor(static_env_pred, dtype=torch.float32)),
#         batch_size=16, shuffle=False)
#
#     model = ImprovedDPFIN_FiLM(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     model.load_state_dict(torch.load('improved_dpfin_best_42.pth', map_location=device))
#     model.eval()
#
#     risk_probs = []
#     with torch.no_grad():
#         for seq, static in pred_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits = model(seq, static)
#             risk_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
#
#     pd.DataFrame(np.array(risk_probs), columns=['similarity']).to_csv(
#         'improved_similarities_end2.csv', index=False)
#     print(f"0526 prediction done in {time.time() - t1:.2f}s")
"测试11基础上，静态特征 × 动态特征交互建模+思维链逻辑融合"  "测试13"
# =================  显式交互 + 思维链耦合 完整代码  =================
# import os
# import time
# import pickle
# import warnings
# import numpy as np
# import pandas as pd
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.preprocessing import MinMaxScaler
#
# warnings.filterwarnings('ignore')
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# torch.set_num_threads(1)
#
# # ---------------- 工具函数 ----------------
# def load_data(file_path):
#     return pd.read_csv(file_path, encoding='gbk')
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     df = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
#     FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
#     TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
#     FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()
#
#     precision = TP / (TP + FP) if TP + FP else 0
#     recall    = TP / (TP + FN) if TP + FN else 0
#     f1        = 2 * precision * recall / (precision + recall) if precision + recall else 0
#     accuracy  = (TP + TN) / len(df)
#     miss_rate = FN / (TP + FN) if TP + FN else 0
#     false_alarm = FP / (FP + TN) if FP + TN else 0
#
#     print(f"[类别分布] 正样本: {(df['label'] == 1).sum()}, 负样本: {(df['label'] == 0).sum()}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率: {accuracy:.2%}  精确率: {precision:.2%}  召回率: {recall:.2%}  F1: {f1:.2%}")
#     print(f"漏报率: {miss_rate:.2%}  误报率: {false_alarm:.2%}")
#     return dict(accuracy=accuracy, precision=precision, recall=recall, f1=f1,
#                 miss_rate=miss_rate, false_alarm=false_alarm)
#
# # ---------------- 编码器：复用你原来的 GRU ----------------
# class GRUEncoder(nn.Module):
#     def __init__(self, input_dim=4, d_model=64, num_layers=2, dropout=0.1, bidirectional=True):
#         super().__init__()
#         self.embed = nn.Linear(input_dim, d_model)
#         self.gru = nn.GRU(
#             input_size=d_model,
#             hidden_size=d_model,
#             num_layers=num_layers,
#             dropout=dropout if num_layers > 1 else 0.0,
#             batch_first=True,
#             bidirectional=bidirectional
#         )
#         self.pool = nn.AdaptiveAvgPool1d(1)
#         out_dim = d_model * (2 if bidirectional else 1)
#         self.proj = nn.Linear(out_dim, d_model)
#
#     def forward(self, x):
#         if x.dim() == 2:
#             x = x.unsqueeze(1)          # (B,1,F)
#         x = self.embed(x)               # (B,T,d_model)
#         y, _ = self.gru(x)              # (B,T,C)
#         y = y.permute(0, 2, 1)          # (B,C,T)
#         y = self.pool(y).squeeze(-1)    # (B,C)
#         return self.proj(y)             # (B,d_model)
#
# # ---------------- 显式交互 CNN ----------------
# class InteractionCNN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=4, out_dim=128):
#         super().__init__()
#         self.static_dim  = static_dim
#         self.dynamic_dim = dynamic_dim
#         self.cnn = nn.Sequential(
#             nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
#             nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
#             nn.AdaptiveAvgPool2d((4, 4)),             # -> (B,64,4,4)
#             nn.Flatten(),                             # -> 1024
#             nn.Linear(1024, out_dim), nn.ReLU()
#         )
#
#     def forward(self, static, dynamic):
#         # outer: (B,19,1) @ (B,1,4) -> (B,19,4)
#         outer = torch.bmm(static.unsqueeze(-1), dynamic.unsqueeze(1))
#         outer = outer.unsqueeze(1)                   # -> (B,1,19,4)
#         return self.cnn(outer)                       # -> (B,out_dim)
#
# # ---------------- 静态分支：易发度 ----------------
# class StaticBranch(nn.Module):
#     def __init__(self, in_dim=19, hid_dim=64):
#         super().__init__()
#         self.mlp = nn.Sequential(
#             nn.Linear(in_dim, hid_dim), nn.ReLU(),
#             nn.Linear(hid_dim, hid_dim), nn.ReLU(),
#             nn.Linear(hid_dim, 1)
#         )
#     def forward(self, x):
#         return self.mlp(x)                           # (B,1)
#
# # ---------------- 动态分支：诱发度 ----------------
# class DynamicBranch(nn.Module):
#     def __init__(self, in_dim=4, hid_dim=64):
#         super().__init__()
#         self.enc = GRUEncoder(in_dim, hid_dim)
#         self.fc  = nn.Linear(hid_dim, 1)
#     def forward(self, x):
#         return self.fc(self.enc(x))                  # (B,1)
#
# # ---------------- 思维链融合 ----------------
# class ChainOfThoughtFusion(nn.Module):
#     def __init__(self, interact_dim=128, hid_dim=64):
#         super().__init__()
#         # Step-1 交互门
#         self.gate_fc = nn.Sequential(
#             nn.Linear(interact_dim, 32), nn.ReLU(),
#             nn.Linear(32, 2), nn.Softmax(dim=1)       # 两支路权重
#         )
#         # Step-2 协同判别：同时高才高
#         self.co_fc = nn.Sequential(
#             nn.Linear(2, 32), nn.ReLU(),
#             nn.Linear(32, 1)                          # 协同分
#         )
#         # Step-3 二次校验：用交互特征抑制伪高危险
#         self.refine = nn.Sequential(
#             nn.Linear(interact_dim + 1, 32), nn.ReLU(),
#             nn.Linear(32, 1)                          # 最终危险度
#         )
#
#     def forward(self, E_s, E_d, I):
#         # Step-1 门控
#         gate_w = self.gate_fc(I)                                  # (B,2)
#         E_fuse = gate_w[:,0:1] * E_s + gate_w[:,1:2] * E_d        # (B,1)
#         # Step-2 协同判别：拼接原始 E_s, E_d
#         coop   = self.co_fc(torch.cat([E_s, E_d], dim=1))         # (B,1)
#         # Step-3 二次校验
#         H = self.refine(torch.cat([I, E_fuse + coop], dim=1))     # (B,1)
#         return H, {'E_s': E_s, 'E_d': E_d, 'gate': gate_w, 'coop': coop}
#
# # ---------------- 最终模型 ----------------
# class CoTModel(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=4, hid_dim=64, interact_dim=128):
#         super().__init__()
#         self.static_branch  = StaticBranch(static_dim, hid_dim)
#         self.dynamic_branch = DynamicBranch(dynamic_dim, hid_dim)
#         self.interact_cnn   = InteractionCNN(static_dim, dynamic_dim, interact_dim)
#         self.fusion         = ChainOfThoughtFusion(interact_dim, hid_dim)
#         # 简单分类头：危险度 -> 2 类
#         self.cls = nn.Sequential(
#             nn.Linear(1, 32), nn.ReLU(), nn.Dropout(0.3),
#             nn.Linear(32, 2)
#         )
#
#     def forward(self, dynamic_seq, static_feat):
#         E_s  = self.static_branch(static_feat)
#         E_d  = self.dynamic_branch(dynamic_seq)
#         I    = self.interact_cnn(static_feat, dynamic_seq.mean(dim=1) if dynamic_seq.dim()==3 else dynamic_seq)
#         H, info = self.fusion(E_s, E_d, I)
#         logits = self.cls(H)
#         return logits, info
#
# # ---------------- 数据预处理 ----------------
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit=False):
#     y = data.iloc[:, 0].values
#     static_env = data.iloc[:, 4:4+19].values
#     rainfall_seq = data.iloc[:, 4+19:4+23].values
#
#     static_env   = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit:
#         env_scaler = env_scaler or MinMaxScaler()
#         env_scaler.fit(static_env)
#         seq_scaler = seq_scaler or MinMaxScaler()
#         seq_scaler.fit(rainfall_seq)
#
#     static_env   = env_scaler.transform(static_env)
#     rainfall_seq = seq_scaler.transform(rainfall_seq)
#     return static_env.astype(np.float32), rainfall_seq.astype(np.float32), y, env_scaler, seq_scaler
#
# # ---------- 保存 / 加载 ----------
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, seed=42):
#     with open(f'scalers_cot_{seed}.pkl', 'wb') as f:
#         pickle.dump({'env_scaler': env_scaler, 'seq_scaler': seq_scaler,
#                      'static_dim': static_dim, 'seq_dim': seq_dim}, f)
#
# def load_scalers(seed=42):
#     with open(f'scalers_cot_{seed}.pkl', 'rb') as f:
#         d = pickle.load(f)
#     return d['env_scaler'], d['seq_scaler'], d['static_dim'], d['seq_dim']
#
# # ---------------- 训练函数 ----------------
# def train_cot(seed=42, verbose=True):
#     torch.manual_seed(seed); np.random.seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)
#
#     pos_data = load_data("危险性样本集正new降雨纠正.csv")
#     neg_data = load_data("危险性样本集负new降雨纠正.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     pred_data = load_data('20250812_prediction_samples.csv')
#     combined = pd.concat([all_data, pred_data], ignore_index=True)
#
#     static_env, rainfall_seq, _, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined, fit=True)
#
#     # 训练/测试划分
#     pos_train = int(len(pos_data) * 0.8)
#     neg_train = int(len(neg_data) * 0.8)
#     train_df = pd.concat([pos_data.iloc[:pos_train], neg_data.iloc[:neg_train]], ignore_index=True)
#     test_df  = pd.concat([pos_data.iloc[pos_train:], neg_data.iloc[neg_train:]], ignore_index=True)
#     y_train = np.concatenate([np.ones(pos_train), np.zeros(neg_train)])
#     y_test  = np.concatenate([np.ones(len(pos_data)-pos_train), np.zeros(len(neg_data)-neg_train)])
#
#     static_train, seq_train, _, _, _ = enhanced_preprocess_data(train_df, env_scaler, seq_scaler, fit=False)
#     static_test,  seq_test,  _, _, _ = enhanced_preprocess_data(test_df,  env_scaler, seq_scaler, fit=False)
#
#     # 对齐
#     n_train = min(len(static_train), len(seq_train), len(y_train))
#     n_test  = min(len(static_test),  len(seq_test),  len(y_test))
#     static_train, seq_train, y_train = static_train[:n_train], seq_train[:n_train], y_train[:n_train]
#     static_test,  seq_test,  y_test  = static_test[:n_test],   seq_test[:n_test],   y_test[:n_test]
#
#     # 转 tensor 并统一 3-D 动态序列
#     def make_tensor(static, seq, y=None):
#         static = torch.tensor(static, dtype=torch.float32)
#         seq    = torch.tensor(seq,    dtype=torch.float32)
#         if seq.dim() == 2:
#             seq = seq.unsqueeze(1)  # (B,1,4)
#         if y is None:
#             return static, seq
#         y = torch.tensor(y, dtype=torch.long)
#         return static, seq, y
#
#     static_train, seq_train, y_train = make_tensor(static_train, seq_train, y_train)
#     static_test,  seq_test,  y_test  = make_tensor(static_test,  seq_test,  y_test)
#
#     train_loader = DataLoader(TensorDataset(seq_train, static_train, y_train),
#                               batch_size=16, shuffle=True)
#     test_loader  = DataLoader(TensorDataset(seq_test,  static_test,  y_test),
#                               batch_size=16, shuffle=False)
#
#     static_dim = static_train.shape[1]
#     seq_dim    = seq_train.shape[2]
#
#     model = CoTModel(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     if verbose:
#         print(f"CoTModel 参数量: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=2e-3, epochs=120,
#         steps_per_epoch=len(train_loader), pct_start=0.3)
#
#     best_f1 = 0; patience = 0
#     for epoch in range(200):
#         model.train()
#         for seq, static, y in train_loader:
#             seq, static, y = seq.to(device), static.to(device), y.to(device)
#             optimizer.zero_grad()
#             logits, _ = model(seq, static)
#             loss = criterion(logits, y)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()
#             scheduler.step()
#
#         # eval
#         model.eval()
#         y_true, y_pred, y_prob = [], [], []
#         with torch.no_grad():
#             for seq, static, y in test_loader:
#                 seq, static = seq.to(device), static.to(device)
#                 logits, _ = model(seq, static)
#                 probs = torch.softmax(logits, dim=1).cpu().numpy()
#                 preds = (probs[:,1] >= 0.6).astype(int)
#                 y_true.extend(y.numpy()); y_pred.extend(preds); y_prob.extend(probs[:,1])
#         metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#         if metrics['f1'] > best_f1:
#             best_f1 = metrics['f1']; patience = 0
#             torch.save(model.state_dict(), f'cot_best_{seed}.pth')
#         else:
#             patience += 1
#         if patience >= 20:
#             print("Early stop."); break
#
#     # 最终测试
#     model.load_state_dict(torch.load(f'cot_best_{seed}.pth', map_location=device))
#     model.eval()
#     y_true, y_pred, y_prob = [], [], []
#     with torch.no_grad():
#         for seq, static, y in test_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits, _ = model(seq, static)
#             probs = torch.softmax(logits, dim=1).cpu().numpy()
#             preds = (probs[:,1] >= 0.6).astype(int)
#             y_true.extend(y.numpy()); y_pred.extend(preds); y_prob.extend(probs[:,1])
#     best_metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#     print("\n===== CoT 模型最终指标 =====")
#     print(f"准确率: {best_metrics['accuracy']:.4f}")
#     print(f"精确率: {best_metrics['precision']:.4f}")
#     print(f"召回率: {best_metrics['recall']:.4f}")
#     print(f"F1: {best_metrics['f1']:.4f}")
#     print(f"漏报率: {best_metrics['miss_rate']:.4f}")
#     print(f"误报率: {best_metrics['false_alarm']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, seed)
#     return best_metrics
#
# # ---------------- 预测 + 导出 ----------------
# def predict_cot(seed=42):
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(seed)
#     pred_data = load_data('20250812_prediction_samples.csv')
#     pred_data.insert(0, 'dummy_label', 0)
#     static_pred, seq_pred, _, _, _ = enhanced_preprocess_data(
#         pred_data, env_scaler, seq_scaler, fit=False)
#     static_pred, seq_pred = torch.tensor(static_pred, dtype=torch.float32), \
#                             torch.tensor(seq_pred,    dtype=torch.float32)
#     if seq_pred.dim() == 2:
#         seq_pred = seq_pred.unsqueeze(1)
#     pred_loader = DataLoader(TensorDataset(seq_pred, static_pred),
#                              batch_size=16, shuffle=False)
#
#     model = CoTModel(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     model.load_state_dict(torch.load(f'cot_best_{seed}.pth', map_location=device))
#     model.eval()
#
#     risk_probs = []
#     with torch.no_grad():
#         for seq, static in pred_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits, info = model(seq, static)
#             risk_probs.extend(torch.softmax(logits, dim=1)[:,1].cpu().numpy())
#
#     pd.DataFrame(np.array(risk_probs), columns=['similarity']).to_csv(
#         'cot_0812_similarities_new0331.csv', index=False)
#     print("预测完成，已保存 cot_0812_similarities_new0331.csv")
#
# # ---------------- main ----------------
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
#     t0 = time.time()
#     train_cot(seed=42, verbose=True)
#     predict_cot(seed=42)
#     print(f"总耗时: {time.time()-t0:.1f}s")

"增加因子交互可视化处理"
# import os
# import time
# import pickle
# import warnings
# import numpy as np
# import pandas as pd
# import seaborn as sns
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.preprocessing import MinMaxScaler
#
# warnings.filterwarnings('ignore')
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# torch.set_num_threads(1)
#
# # ---------------- 工具函数 ----------------
# def load_data(file_path):
#     return pd.read_csv(file_path, encoding='gbk')
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     df = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
#     FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
#     TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
#     FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()
#
#     precision = TP / (TP + FP) if TP + FP else 0
#     recall    = TP / (TP + FN) if TP + FN else 0
#     f1        = 2 * precision * recall / (precision + recall) if precision + recall else 0
#     accuracy  = (TP + TN) / len(df)
#     miss_rate = FN / (TP + FN) if TP + FN else 0
#     false_alarm = FP / (FP + TN) if FP + TN else 0
#
#     print(f"[类别分布] 正样本: {(df['label'] == 1).sum()}, 负样本: {(df['label'] == 0).sum()}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率: {accuracy:.2%}  精确率: {precision:.2%}  召回率: {recall:.2%}  F1: {f1:.2%}")
#     print(f"漏报率: {miss_rate:.2%}  误报率: {false_alarm:.2%}")
#     return dict(accuracy=accuracy, precision=precision, recall=recall, f1=f1,
#                 miss_rate=miss_rate, false_alarm=false_alarm)
#
# # ---------------- 编码器：复用你原来的 GRU ----------------
# class GRUEncoder(nn.Module):
#     def __init__(self, input_dim=4, d_model=64, num_layers=2, dropout=0.1, bidirectional=True):
#         super().__init__()
#         self.embed = nn.Linear(input_dim, d_model)
#         self.gru = nn.GRU(
#             input_size=d_model,
#             hidden_size=d_model,
#             num_layers=num_layers,
#             dropout=dropout if num_layers > 1 else 0.0,
#             batch_first=True,
#             bidirectional=bidirectional
#         )
#         self.pool = nn.AdaptiveAvgPool1d(1)
#         out_dim = d_model * (2 if bidirectional else 1)
#         self.proj = nn.Linear(out_dim, d_model)
#
#     def forward(self, x):
#         if x.dim() == 2:
#             x = x.unsqueeze(1)          # (B,1,F)
#         x = self.embed(x)               # (B,T,d_model)
#         y, _ = self.gru(x)              # (B,T,C)
#         y = y.permute(0, 2, 1)          # (B,C,T)
#         y = self.pool(y).squeeze(-1)    # (B,C)
#         return self.proj(y)             # (B,d_model)
#
# class SaliencyHook:
#     def __init__(self, module):
#         self.fmap = None
#         self.saliency = None
#         self.register = module.register_forward_hook(self._hook)
#
#     def _hook(self, module, inp, out):
#         self.fmap = out.detach()
#         self.saliency = torch.norm(self.fmap, p=2, dim=1, keepdim=True)
#
#     def upsample(self, size=(19, 4)):
#         with torch.no_grad():
#             up = torch.nn.functional.interpolate(
#                 self.saliency, size=size, mode='bilinear', align_corners=False)
#             return up.squeeze(1).cpu().numpy()
#
#     def remove(self):
#         self.register.remove()
#
# # ---------------- 显式交互 CNN ----------------
# class InteractionCNN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=4, out_dim=128):
#         super().__init__()
#         self.static_dim  = static_dim
#         self.dynamic_dim = dynamic_dim
#
#         self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
#         self.relu1 = nn.ReLU()
#         self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
#         self.relu2 = nn.ReLU()
#
#         self.pool = nn.AdaptiveAvgPool2d((4, 4))
#         self.flatten = nn.Flatten()
#         self.fc = nn.Sequential(
#             nn.Linear(1024, out_dim), nn.ReLU()
#         )
#
#         # 显著性钩子
#         self.hook1 = None
#         self.hook2 = None
#
#     # 前向不变
#     def forward(self, static, dynamic):
#         outer = torch.bmm(static.unsqueeze(-1), dynamic.unsqueeze(1))
#         outer = outer.unsqueeze(1)
#         x = self.relu1(self.conv1(outer))
#         x = self.relu2(self.conv2(x))
#         x = self.pool(x)
#         return self.fc(self.flatten(x))
#
#     # 下面两个方法必须存在
#     def register_saliency_hooks(self):
#         self.hook1 = SaliencyHook(self.conv1)
#         self.hook2 = SaliencyHook(self.conv2)
#
#     def remove_saliency_hooks(self):
#         if self.hook1:
#             self.hook1.remove()
#         if self.hook2:
#             self.hook2.remove()
#
# # ---------------- 静态分支：易发度 ----------------
# class StaticBranch(nn.Module):
#     def __init__(self, in_dim=19, hid_dim=64):
#         super().__init__()
#         self.mlp = nn.Sequential(
#             nn.Linear(in_dim, hid_dim), nn.ReLU(),
#             nn.Linear(hid_dim, hid_dim), nn.ReLU(),
#             nn.Linear(hid_dim, 1)
#         )
#     def forward(self, x):
#         return self.mlp(x)                           # (B,1)
#
# # ---------------- 动态分支：诱发度 ----------------
# class DynamicBranch(nn.Module):
#     def __init__(self, in_dim=4, hid_dim=64):
#         super().__init__()
#         self.enc = GRUEncoder(in_dim, hid_dim)
#         self.fc  = nn.Linear(hid_dim, 1)
#     def forward(self, x):
#         return self.fc(self.enc(x))                  # (B,1)
#
# # ---------------- 思维链融合 ----------------
# class ChainOfThoughtFusion(nn.Module):
#     def __init__(self, interact_dim=128, hid_dim=64):
#         super().__init__()
#         # Step-1 交互门
#         self.gate_fc = nn.Sequential(
#             nn.Linear(interact_dim, 32), nn.ReLU(),
#             nn.Linear(32, 2), nn.Softmax(dim=1)       # 两支路权重
#         )
#         # Step-2 协同判别：同时高才高
#         self.co_fc = nn.Sequential(
#             nn.Linear(2, 32), nn.ReLU(),
#             nn.Linear(32, 1)                          # 协同分
#         )
#         # Step-3 二次校验：用交互特征抑制伪高危险
#         self.refine = nn.Sequential(
#             nn.Linear(interact_dim + 1, 32), nn.ReLU(),
#             nn.Linear(32, 1)                          # 最终危险度
#         )
#
#     def forward(self, E_s, E_d, I):
#         # Step-1 门控
#         gate_w = self.gate_fc(I)                                  # (B,2)
#         E_fuse = gate_w[:,0:1] * E_s + gate_w[:,1:2] * E_d        # (B,1)
#         # Step-2 协同判别：拼接原始 E_s, E_d
#         coop   = self.co_fc(torch.cat([E_s, E_d], dim=1))         # (B,1)
#         # Step-3 二次校验
#         H = self.refine(torch.cat([I, E_fuse + coop], dim=1))     # (B,1)
#         return H, {'E_s': E_s, 'E_d': E_d, 'gate': gate_w, 'coop': coop}
#
# # ---------------- 最终模型 ----------------
# class CoTModel(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=4, hid_dim=64, interact_dim=128):
#         super().__init__()
#         self.static_branch  = StaticBranch(static_dim, hid_dim)
#         self.dynamic_branch = DynamicBranch(dynamic_dim, hid_dim)
#         self.interact_cnn   = InteractionCNN(static_dim, dynamic_dim, interact_dim)
#         self.fusion         = ChainOfThoughtFusion(interact_dim, hid_dim)
#         # 简单分类头：危险度 -> 2 类
#         self.cls = nn.Sequential(
#             nn.Linear(1, 32), nn.ReLU(), nn.Dropout(0.3),
#             nn.Linear(32, 2)
#         )
#
#     def forward(self, dynamic_seq, static_feat):
#         E_s  = self.static_branch(static_feat)
#         E_d  = self.dynamic_branch(dynamic_seq)
#         I    = self.interact_cnn(static_feat, dynamic_seq.mean(dim=1) if dynamic_seq.dim()==3 else dynamic_seq)
#         H, info = self.fusion(E_s, E_d, I)
#         logits = self.cls(H)
#         return logits, info
#
#     # 新增单样本可视化
#     def visualize_one(self, dynamic_seq, static_feat,
#                       static_names=None, dynamic_names=None,
#                       save_path=None):
#         """
#         只支持 B=1！
#         dynamic_seq: (1,T,4) 或 (1,4)
#         static_feat: (1,19)
#         static_names: list[str] 长度19，用于打印/画图纵轴
#         dynamic_names: list[str] 长度4，用于横轴
#         返回 dict，含：
#             sal1, sal2: (19,4) 显著性图
#             df_rank: DataFrame 把 (环境因子,致灾因子,显著性) 按从大到小排序
#         """
#         self.eval()
#         if dynamic_seq.dim() == 3 and dynamic_seq.shape[0] != 1:
#             raise ValueError("只支持单样本，batch 维必须为 1")
#         with torch.no_grad():
#             self.interact_cnn.register_saliency_hooks()
#             dyn = dynamic_seq.mean(dim=1) if dynamic_seq.dim() == 3 else dynamic_seq
#             _ = self.interact_cnn(static_feat, dyn)
#             sal1 = self.interact_cnn.hook1.upsample()[0]  # 取第0张 (19,4)
#             sal2 = self.interact_cnn.hook2.upsample()[0]
#             self.interact_cnn.remove_saliency_hooks()
#
#         # 画图
#         import textwrap
#         import matplotlib.pyplot as plt
#         from matplotlib import rcParams
#
#         # ① 全局字体强制 Times New Roman
#         rcParams['font.family'] = 'Times New Roman'
#         rcParams['mathtext.fontset'] = 'stix'  # 公式也统一
#
#         # ② 自动折行长度（按字符数）
#         wrap_x, wrap_y = 15, 12
#         x_labels = [textwrap.fill(name, wrap_x) for name in dynamic_names]
#         y_labels = [textwrap.fill(name, wrap_y) for name in static_names]
#
#         # ③ 动态计算画布大小：每行/列标签最长字符数 → 英寸
#         max_x_len = max([len(l) for l in x_labels]) * 0.09  # 0.09 inch/字符 经验系数
#         max_y_len = max([len(l) for l in y_labels]) * 0.09
#         fig_w = max(11, 4 + max_x_len)  # 至少 11 英寸宽
#         fig_h = max(6, 4 + max_y_len)  # 至少 6  英寸高
#         fig, ax = plt.subplots(figsize=(fig_w, fig_h))
#
#         # ④ 热力图 + 格网数值（两位小数）
#         sns.heatmap(sal2,
#                     annot=True, fmt='.2f',  # 显示数值，保留 2 位
#                     cmap='rocket_r',
#                     linewidths=.5,  # 格网线
#                     xticklabels=x_labels,
#                     yticklabels=y_labels,
#                     ax=ax,
#                     cbar_kws={'label': 'Saliency', 'shrink': 0.6})
#
#         # ⑤ 坐标轴与标题
#         ax.set_xlabel('Trigger factor', fontsize=13, fontname='Times New Roman')
#         ax.set_ylabel('Environmental factor', fontsize=13, fontname='Times New Roman')
#         # ax.set_title('Environmental-trigger factor interaction saliency heatmap',
#         #              fontsize=15, fontname='Times New Roman', pad=20)
#
#         # ⑥ 标签旋转 & 对齐
#         plt.xticks(rotation=45, ha='right', fontsize=11, fontname='Times New Roman')
#         plt.yticks(rotation=0, fontsize=11, fontname='Times New Roman')
#
#         # ⑦ 布局收紧，防溢出
#         plt.tight_layout()
#         if save_path:
#             plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='w')
#         plt.show()
#
#         # 生成排序表
#         rows = []
#         for i, sname in enumerate(static_names or [f'E{i}' for i in range(19)]):
#             for j, dname in enumerate(dynamic_names or [f'R{j}' for j in range(4)]):
#                 rows.append({'环境因子': sname, '致灾因子': dname,
#                              'conv1': sal1[i, j], 'conv2': sal2[i, j]})
#         df_rank = pd.DataFrame(rows).sort_values('conv2', ascending=False)
#         return {'sal1': sal1, 'sal2': sal2, 'df_rank': df_rank}
#
# # ---------------- 数据预处理 ----------------
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit=False):
#     y = data.iloc[:, 0].values
#     static_env = data.iloc[:, 4:4+19].values
#     rainfall_seq = data.iloc[:, 4+19:4+23].values
#
#     static_env   = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit:
#         env_scaler = env_scaler or MinMaxScaler()
#         env_scaler.fit(static_env)
#         seq_scaler = seq_scaler or MinMaxScaler()
#         seq_scaler.fit(rainfall_seq)
#
#     static_env   = env_scaler.transform(static_env)
#     rainfall_seq = seq_scaler.transform(rainfall_seq)
#     return static_env.astype(np.float32), rainfall_seq.astype(np.float32), y, env_scaler, seq_scaler
#
# # ---------- 保存 / 加载 ----------
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, seed=42):
#     with open(f'scalers_cot_{seed}.pkl', 'wb') as f:
#         pickle.dump({'env_scaler': env_scaler, 'seq_scaler': seq_scaler,
#                      'static_dim': static_dim, 'seq_dim': seq_dim}, f)
#
# def load_scalers(seed=42):
#     with open(f'scalers_cot_{seed}.pkl', 'rb') as f:
#         d = pickle.load(f)
#     return d['env_scaler'], d['seq_scaler'], d['static_dim'], d['seq_dim']
#
# # ---------------- 训练函数 ----------------
# def train_cot(seed=42, verbose=True):
#     torch.manual_seed(seed); np.random.seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)
#
#     # pos_data = load_data("危险性样本集正.csv")
#     # neg_data = load_data("危险性样本集负1.csv")
#     pos_data = load_data("危险性样本集正new.csv")
#     # neg_data = load_data("危险性样本集负new.csv")
#     neg_data = load_data("危险性样本集负new1.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#     pred_data = load_data('20240701_prediction_samples.csv')
#     combined = pd.concat([all_data, pred_data], ignore_index=True)
#
#     static_env, rainfall_seq, _, env_scaler, seq_scaler = enhanced_preprocess_data(
#         combined, fit=True)
#
#     # 训练/测试划分
#     pos_train = int(len(pos_data) * 0.7)
#     neg_train = int(len(neg_data) * 0.7)
#     train_df = pd.concat([pos_data.iloc[:pos_train], neg_data.iloc[:neg_train]], ignore_index=True)
#     test_df  = pd.concat([pos_data.iloc[pos_train:], neg_data.iloc[neg_train:]], ignore_index=True)
#     y_train = np.concatenate([np.ones(pos_train), np.zeros(neg_train)])
#     y_test  = np.concatenate([np.ones(len(pos_data)-pos_train), np.zeros(len(neg_data)-neg_train)])
#
#     static_train, seq_train, _, _, _ = enhanced_preprocess_data(train_df, env_scaler, seq_scaler, fit=False)
#     static_test,  seq_test,  _, _, _ = enhanced_preprocess_data(test_df,  env_scaler, seq_scaler, fit=False)
#
#     # 对齐
#     n_train = min(len(static_train), len(seq_train), len(y_train))
#     n_test  = min(len(static_test),  len(seq_test),  len(y_test))
#     static_train, seq_train, y_train = static_train[:n_train], seq_train[:n_train], y_train[:n_train]
#     static_test,  seq_test,  y_test  = static_test[:n_test],   seq_test[:n_test],   y_test[:n_test]
#
#     # 转 tensor 并统一 3-D 动态序列
#     def make_tensor(static, seq, y=None):
#         static = torch.tensor(static, dtype=torch.float32)
#         seq    = torch.tensor(seq,    dtype=torch.float32)
#         if seq.dim() == 2:
#             seq = seq.unsqueeze(1)  # (B,1,4)
#         if y is None:
#             return static, seq
#         y = torch.tensor(y, dtype=torch.long)
#         return static, seq, y
#
#     static_train, seq_train, y_train = make_tensor(static_train, seq_train, y_train)
#     static_test,  seq_test,  y_test  = make_tensor(static_test,  seq_test,  y_test)
#
#     train_loader = DataLoader(TensorDataset(seq_train, static_train, y_train),
#                               batch_size=16, shuffle=True)
#     test_loader  = DataLoader(TensorDataset(seq_test,  static_test,  y_test),
#                               batch_size=16, shuffle=False)
#
#     static_dim = static_train.shape[1]
#     seq_dim    = seq_train.shape[2]
#
#     model = CoTModel(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     if verbose:
#         print(f"CoTModel 参数量: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=2e-3, epochs=120,
#         steps_per_epoch=len(train_loader), pct_start=0.3)
#
#     best_f1 = 0; patience = 0
#     for epoch in range(200):
#         model.train()
#         for seq, static, y in train_loader:
#             seq, static, y = seq.to(device), static.to(device), y.to(device)
#             optimizer.zero_grad()
#             logits, _ = model(seq, static)
#             loss = criterion(logits, y)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()
#             scheduler.step()
#
#         # eval
#         model.eval()
#         y_true, y_pred, y_prob = [], [], []
#         with torch.no_grad():
#             for seq, static, y in test_loader:
#                 seq, static = seq.to(device), static.to(device)
#                 logits, _ = model(seq, static)
#                 probs = torch.softmax(logits, dim=1).cpu().numpy()
#                 preds = (probs[:,1] >= 0.6).astype(int)
#                 y_true.extend(y.numpy()); y_pred.extend(preds); y_prob.extend(probs[:,1])
#         metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#         if metrics['f1'] > best_f1:
#             best_f1 = metrics['f1']; patience = 0
#             torch.save(model.state_dict(), f'cot_best_{seed}.pth')
#         else:
#             patience += 1
#         if patience >= 20:
#             print("Early stop."); break
#
#     # 最终测试
#     model.load_state_dict(torch.load(f'cot_best_{seed}.pth', map_location=device))
#     model.eval()
#     y_true, y_pred, y_prob = [], [], []
#     with torch.no_grad():
#         for seq, static, y in test_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits, _ = model(seq, static)
#             probs = torch.softmax(logits, dim=1).cpu().numpy()
#             preds = (probs[:,1] >= 0.6).astype(int)
#             y_true.extend(y.numpy()); y_pred.extend(preds); y_prob.extend(probs[:,1])
#     best_metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#     print("\n===== CoT 模型最终指标 =====")
#     print(f"准确率: {best_metrics['accuracy']:.4f}")
#     print(f"精确率: {best_metrics['precision']:.4f}")
#     print(f"召回率: {best_metrics['recall']:.4f}")
#     print(f"F1: {best_metrics['f1']:.4f}")
#     print(f"漏报率: {best_metrics['miss_rate']:.4f}")
#     print(f"误报率: {best_metrics['false_alarm']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, seed)
#     return best_metrics
#
# # ---------------- 预测 + 导出 ----------------
# def predict_cot(seed=42, zhenxiong_idx=0):
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(seed)
#     pred_data = load_data('20240701_prediction_samples.csv')
#     # pred_data = load_data('20240526_prediction_samples - 副本.csv')
#     # 1. 整体预测（保持原逻辑）
#     pred_data.insert(0, 'dummy_label', 0)
#     static_pred, seq_pred, _, _, _ = enhanced_preprocess_data(
#         pred_data, env_scaler, seq_scaler, fit=False)
#     static_pred, seq_pred = torch.tensor(static_pred, dtype=torch.float32), \
#                             torch.tensor(seq_pred, dtype=torch.float32)
#     if seq_pred.dim() == 2:
#         seq_pred = seq_pred.unsqueeze(1)
#     pred_loader = DataLoader(TensorDataset(seq_pred, static_pred),
#                              batch_size=16, shuffle=False)
#
#     model = CoTModel(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     model.load_state_dict(torch.load(f'cot_best_{seed}.pth', map_location=device))
#     model.eval()
#
#     risk_probs = []
#     with torch.no_grad():
#         for seq, static in pred_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits, _ = model(seq, static)
#             risk_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
#     pd.DataFrame(np.array(risk_probs), columns=['similarity']).to_csv(
#         'cot_0701_similarities_newsample.csv', index=False)
#     print("0526 预测完成，已保存 cot_0701_similarities_newsample.csv")
#
#     # 2. 单样本可视化
#     zx_static = static_pred[zhenxiong_idx:zhenxiong_idx+1].to(device)    # 保持 batch=1
#     zx_seq    = seq_pred[zhenxiong_idx:zhenxiong_idx+1].to(device)
#     res = model.visualize_one(zx_seq, zx_static,
#                               static_names=static_names,
#                               dynamic_names=dynamic_names,
#                               save_path='interaction.png')
#     # 打印前 10 对最敏感组合
#     print('某滑坡最敏感交互对（按 Conv2 显著性）：')
#     print(res['df_rank'].head(10))
#     return res,static_pred,seq_pred
# # ---------------- main ----------------
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
#     t0 = time.time()
#     train_cot(seed=42, verbose=True)
#     static_names = ['NDVI','Human density','Density of secondary road','Distance to secondary road','Profile curvature',
#                     'Land use type','Soil type','Topographic ruggedness','Aspect','Slope','Lithology',
#                     'Planar curvature','Annual precipitation','Fault density','Distance to fault','Distance to river','Elevation',
#                     'Density of major road','Distance to major road']
#     dynamic_names = ["Previous day's maximum hourly rainfall", 'Historical 7-day maximum 3-hour rainfall', 'Historical 7-day effective rainfall', 'Historical 15-day cumulative rainfall']
#
#     res,static_pred,seq_pred = predict_cot(seed=42, zhenxiong_idx=66)
#     # res,static_pred,seq_pred = predict_cot(seed=42, zhenxiong_idx=664622)
#     print(f"总耗时: {time.time()-t0:.1f}s")

"测试11基础上,解决数据归一化泄露问题"
# import os
# import time
# import pickle
# import warnings
# import numpy as np
# import pandas as pd
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import TensorDataset, DataLoader
# from sklearn.preprocessing import MinMaxScaler
#
# warnings.filterwarnings('ignore')
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# torch.set_num_threads(1)
#
#
# # ---------------- 工具函数 ----------------
# def load_data(file_path):
#     return pd.read_csv(file_path, encoding='gbk')
#
#
# def _generate_pi_transformer_report(y_true, y_pred, y_prob):
#     df = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
#     TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
#     FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
#     TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
#     FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()
#
#     precision = TP / (TP + FP) if TP + FP else 0
#     recall = TP / (TP + FN) if TP + FN else 0
#     f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
#     accuracy = (TP + TN) / len(df)
#     miss_rate = FN / (TP + FN) if TP + FN else 0
#     false_alarm = FP / (FP + TN) if FP + TN else 0
#
#     print(f"[类别分布] 正样本: {(df['label'] == 1).sum()}, 负样本: {(df['label'] == 0).sum()}")
#     print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
#     print("----- 性能指标 -----")
#     print(f"准确率: {accuracy:.2%}  精确率: {precision:.2%}  召回率: {recall:.2%}  F1: {f1:.2%}")
#     print(f"漏报率: {miss_rate:.2%}  误报率: {false_alarm:.2%}")
#     return dict(accuracy=accuracy, precision=precision, recall=recall, f1=f1,
#                 miss_rate=miss_rate, false_alarm=false_alarm)
#
#
# # ---------------- 编码器：复用你原来的 GRU ----------------
# class GRUEncoder(nn.Module):
#     def __init__(self, input_dim=4, d_model=64, num_layers=2, dropout=0.1, bidirectional=True):
#         super().__init__()
#         self.embed = nn.Linear(input_dim, d_model)
#         self.gru = nn.GRU(
#             input_size=d_model,
#             hidden_size=d_model,
#             num_layers=num_layers,
#             dropout=dropout if num_layers > 1 else 0.0,
#             batch_first=True,
#             bidirectional=bidirectional
#         )
#         self.pool = nn.AdaptiveAvgPool1d(1)
#         out_dim = d_model * (2 if bidirectional else 1)
#         self.proj = nn.Linear(out_dim, d_model)
#
#     def forward(self, x):
#         if x.dim() == 2:
#             x = x.unsqueeze(1)  # (B,1,F)
#         x = self.embed(x)  # (B,T,d_model)
#         y, _ = self.gru(x)  # (B,T,C)
#         y = y.permute(0, 2, 1)  # (B,C,T)
#         y = self.pool(y).squeeze(-1)  # (B,C)
#         return self.proj(y)  # (B,d_model)
#
#
# # ---------------- 显式交互 CNN ----------------
# class InteractionCNN(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=4, out_dim=128):
#         super().__init__()
#         self.static_dim = static_dim
#         self.dynamic_dim = dynamic_dim
#         self.cnn = nn.Sequential(
#             nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
#             nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
#             nn.AdaptiveAvgPool2d((4, 4)),  # -> (B,64,4,4)
#             nn.Flatten(),  # -> 1024
#             nn.Linear(1024, out_dim), nn.ReLU()
#         )
#
#     def forward(self, static, dynamic):
#         # outer: (B,19,1) @ (B,1,4) -> (B,19,4)
#         outer = torch.bmm(static.unsqueeze(-1), dynamic.unsqueeze(1))
#         outer = outer.unsqueeze(1)  # -> (B,1,19,4)
#         return self.cnn(outer)  # -> (B,out_dim)
#
#
# # ---------------- 静态分支：易发度 ----------------
# class StaticBranch(nn.Module):
#     def __init__(self, in_dim=19, hid_dim=64):
#         super().__init__()
#         self.mlp = nn.Sequential(
#             nn.Linear(in_dim, hid_dim), nn.ReLU(),
#             nn.Linear(hid_dim, hid_dim), nn.ReLU(),
#             nn.Linear(hid_dim, 1)
#         )
#
#     def forward(self, x):
#         return self.mlp(x)  # (B,1)
#
#
# # ---------------- 动态分支：诱发度 ----------------
# class DynamicBranch(nn.Module):
#     def __init__(self, in_dim=4, hid_dim=64):
#         super().__init__()
#         self.enc = GRUEncoder(in_dim, hid_dim)
#         self.fc = nn.Linear(hid_dim, 1)
#
#     def forward(self, x):
#         return self.fc(self.enc(x))  # (B,1)
#
#
# # ---------------- 思维链融合 ----------------
# class ChainOfThoughtFusion(nn.Module):
#     def __init__(self, interact_dim=128, hid_dim=64):
#         super().__init__()
#         # Step-1 交互门
#         self.gate_fc = nn.Sequential(
#             nn.Linear(interact_dim, 32), nn.ReLU(),
#             nn.Linear(32, 2), nn.Softmax(dim=1)  # 两支路权重
#         )
#         # Step-2 协同判别：同时高才高
#         self.co_fc = nn.Sequential(
#             nn.Linear(2, 32), nn.ReLU(),
#             nn.Linear(32, 1)  # 协同分
#         )
#         # Step-3 二次校验：用交互特征抑制伪高危险
#         self.refine = nn.Sequential(
#             nn.Linear(interact_dim + 1, 32), nn.ReLU(),
#             nn.Linear(32, 1)  # 最终危险度
#         )
#
#     def forward(self, E_s, E_d, I):
#         # Step-1 门控
#         gate_w = self.gate_fc(I)  # (B,2)
#         E_fuse = gate_w[:, 0:1] * E_s + gate_w[:, 1:2] * E_d  # (B,1)
#         # Step-2 协同判别：拼接原始 E_s, E_d
#         coop = self.co_fc(torch.cat([E_s, E_d], dim=1))  # (B,1)
#         # Step-3 二次校验
#         H = self.refine(torch.cat([I, E_fuse + coop], dim=1))  # (B,1)
#         return H, {'E_s': E_s, 'E_d': E_d, 'gate': gate_w, 'coop': coop}
#
#
# # ---------------- 最终模型 ----------------
# class CoTModel(nn.Module):
#     def __init__(self, static_dim=19, dynamic_dim=4, hid_dim=64, interact_dim=128):
#         super().__init__()
#         self.static_branch = StaticBranch(static_dim, hid_dim)
#         self.dynamic_branch = DynamicBranch(dynamic_dim, hid_dim)
#         self.interact_cnn = InteractionCNN(static_dim, dynamic_dim, interact_dim)
#         self.fusion = ChainOfThoughtFusion(interact_dim, hid_dim)
#         # 简单分类头：危险度 -> 2 类
#         self.cls = nn.Sequential(
#             nn.Linear(1, 32), nn.ReLU(), nn.Dropout(0.3),
#             nn.Linear(32, 2)
#         )
#
#     def forward(self, dynamic_seq, static_feat):
#         E_s = self.static_branch(static_feat)
#         E_d = self.dynamic_branch(dynamic_seq)
#         I = self.interact_cnn(static_feat, dynamic_seq.mean(dim=1) if dynamic_seq.dim() == 3 else dynamic_seq)
#         H, info = self.fusion(E_s, E_d, I)
#         logits = self.cls(H)
#         return logits, info
#
#
# # ---------------- 数据预处理 ----------------
# def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit=False):
#     y = data.iloc[:, 0].values
#     static_env = data.iloc[:, 4:4 + 19].values
#     rainfall_seq = data.iloc[:, 4 + 19:4 + 23].values
#
#     static_env = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
#     rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)
#
#     if fit:
#         env_scaler = env_scaler or MinMaxScaler()
#         env_scaler.fit(static_env)
#         seq_scaler = seq_scaler or MinMaxScaler()
#         seq_scaler.fit(rainfall_seq)
#
#     static_env = env_scaler.transform(static_env)
#     rainfall_seq = seq_scaler.transform(rainfall_seq)
#     return static_env.astype(np.float32), rainfall_seq.astype(np.float32), y, env_scaler, seq_scaler
#
#
# # ---------- 保存 / 加载 ----------
# def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, seed=42):
#     with open(f'scalers_cot_{seed}.pkl', 'wb') as f:
#         pickle.dump({'env_scaler': env_scaler, 'seq_scaler': seq_scaler,
#                      'static_dim': static_dim, 'seq_dim': seq_dim}, f)
#
#
# def load_scalers(seed=42):
#     with open(f'scalers_cot_{seed}.pkl', 'rb') as f:
#         d = pickle.load(f)
#     return d['env_scaler'], d['seq_scaler'], d['static_dim'], d['seq_dim']
#
#
# # ---------------- 训练函数 ----------------
# def train_cot(seed=42, verbose=True):
#     torch.manual_seed(seed);
#     np.random.seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)
#
#     pos_data = load_data("危险性样本集正new降雨纠正.csv")
#     neg_data = load_data("危险性样本集负new降雨纠正.csv")
#     all_data = pd.concat([pos_data, neg_data], ignore_index=True)
#
#     # 修改为：仅在训练数据上拟合scaler，不包含预测样本
#     _, _, _, env_scaler, seq_scaler = enhanced_preprocess_data(all_data, fit=True)
#
#     # 训练/测试划分
#     pos_train = int(len(pos_data) * 0.8)
#     neg_train = int(len(neg_data) * 0.8)
#     train_df = pd.concat([pos_data.iloc[:pos_train], neg_data.iloc[:neg_train]], ignore_index=True)
#     test_df = pd.concat([pos_data.iloc[pos_train:], neg_data.iloc[neg_train:]], ignore_index=True)
#     y_train = np.concatenate([np.ones(pos_train), np.zeros(neg_train)])
#     y_test = np.concatenate([np.ones(len(pos_data) - pos_train), np.zeros(len(neg_data) - neg_train)])
#
#     static_train, seq_train, _, _, _ = enhanced_preprocess_data(train_df, env_scaler, seq_scaler, fit=False)
#     static_test, seq_test, _, _, _ = enhanced_preprocess_data(test_df, env_scaler, seq_scaler, fit=False)
#
#     # 对齐
#     n_train = min(len(static_train), len(seq_train), len(y_train))
#     n_test = min(len(static_test), len(seq_test), len(y_test))
#     static_train, seq_train, y_train = static_train[:n_train], seq_train[:n_train], y_train[:n_train]
#     static_test, seq_test, y_test = static_test[:n_test], seq_test[:n_test], y_test[:n_test]
#
#     # 转 tensor 并统一 3-D 动态序列
#     def make_tensor(static, seq, y=None):
#         static = torch.tensor(static, dtype=torch.float32)
#         seq = torch.tensor(seq, dtype=torch.float32)
#         if seq.dim() == 2:
#             seq = seq.unsqueeze(1)  # (B,1,4)
#         if y is None:
#             return static, seq
#         y = torch.tensor(y, dtype=torch.long)
#         return static, seq, y
#
#     static_train, seq_train, y_train = make_tensor(static_train, seq_train, y_train)
#     static_test, seq_test, y_test = make_tensor(static_test, seq_test, y_test)
#
#     train_loader = DataLoader(TensorDataset(seq_train, static_train, y_train),
#                               batch_size=16, shuffle=True)
#     test_loader = DataLoader(TensorDataset(seq_test, static_test, y_test),
#                              batch_size=16, shuffle=False)
#
#     static_dim = static_train.shape[1]
#     seq_dim = seq_train.shape[2]
#
#     model = CoTModel(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     if verbose:
#         print(f"CoTModel 参数量: {sum(p.numel() for p in model.parameters()):,}")
#
#     optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
#     criterion = nn.CrossEntropyLoss()
#     scheduler = optim.lr_scheduler.OneCycleLR(
#         optimizer, max_lr=2e-3, epochs=120,
#         steps_per_epoch=len(train_loader), pct_start=0.3)
#
#     best_f1 = 0;
#     patience = 0
#     for epoch in range(200):
#         model.train()
#         for seq, static, y in train_loader:
#             seq, static, y = seq.to(device), static.to(device), y.to(device)
#             optimizer.zero_grad()
#             logits, _ = model(seq, static)
#             loss = criterion(logits, y)
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#             optimizer.step()
#             scheduler.step()
#
#         # eval
#         model.eval()
#         y_true, y_pred, y_prob = [], [], []
#         with torch.no_grad():
#             for seq, static, y in test_loader:
#                 seq, static = seq.to(device), static.to(device)
#                 logits, _ = model(seq, static)
#                 probs = torch.softmax(logits, dim=1).cpu().numpy()
#                 preds = (probs[:, 1] >= 0.6).astype(int)
#                 y_true.extend(y.numpy());
#                 y_pred.extend(preds);
#                 y_prob.extend(probs[:, 1])
#         metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#         if metrics['f1'] > best_f1:
#             best_f1 = metrics['f1'];
#             patience = 0
#             torch.save(model.state_dict(), f'cot_best_{seed}.pth')
#         else:
#             patience += 1
#         if patience >= 10:
#             print("Early stop.");
#             break
#
#     # 最终测试
#     model.load_state_dict(torch.load(f'cot_best_{seed}.pth', map_location=device))
#     model.eval()
#     y_true, y_pred, y_prob = [], [], []
#     with torch.no_grad():
#         for seq, static, y in test_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits, _ = model(seq, static)
#             probs = torch.softmax(logits, dim=1).cpu().numpy()
#             preds = (probs[:, 1] >= 0.6).astype(int)
#             y_true.extend(y.numpy());
#             y_pred.extend(preds);
#             y_prob.extend(probs[:, 1])
#     best_metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
#
#     print("\n===== CoT 模型最终指标 =====")
#     print(f"准确率: {best_metrics['accuracy']:.4f}")
#     print(f"精确率: {best_metrics['precision']:.4f}")
#     print(f"召回率: {best_metrics['recall']:.4f}")
#     print(f"F1: {best_metrics['f1']:.4f}")
#     print(f"漏报率: {best_metrics['miss_rate']:.4f}")
#     print(f"误报率: {best_metrics['false_alarm']:.4f}")
#
#     save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, seed)
#     return best_metrics
#
#
# # ---------------- 预测 + 导出 ----------------
# def predict_cot(seed=42):
#     env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(seed)
#     pred_data = load_data('20250812_prediction_samples.csv')
#     pred_data.insert(0, 'dummy_label', 0)
#     static_pred, seq_pred, _, _, _ = enhanced_preprocess_data(
#         pred_data, env_scaler, seq_scaler, fit=False)
#     static_pred, seq_pred = torch.tensor(static_pred, dtype=torch.float32), \
#         torch.tensor(seq_pred, dtype=torch.float32)
#     if seq_pred.dim() == 2:
#         seq_pred = seq_pred.unsqueeze(1)
#     pred_loader = DataLoader(TensorDataset(seq_pred, static_pred),
#                              batch_size=16, shuffle=False)
#
#     model = CoTModel(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
#     model.load_state_dict(torch.load(f'cot_best_{seed}.pth', map_location=device))
#     model.eval()
#
#     risk_probs = []
#     with torch.no_grad():
#         for seq, static in pred_loader:
#             seq, static = seq.to(device), static.to(device)
#             logits, info = model(seq, static)
#             risk_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
#
#     pd.DataFrame(np.array(risk_probs), columns=['similarity']).to_csv(
#         'cot_0812_similarities_new0331.csv', index=False)
#     print("预测完成，已保存 cot_0812_similarities_new0331.csv")
#
#
# # ---------------- main ----------------
# if __name__ == "__main__":
#     os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
#     t0 = time.time()
#     train_cot(seed=42, verbose=True)
#     predict_cot(seed=42)
#     print(f"总耗时: {time.time() - t0:.1f}s")

"测试11基础上,解决数据归一化泄露问题,优化COT模型的交互模块和思维链模块"
import os
import time
import pickle
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings('ignore')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(1)


# ---------------- 工具函数 ----------------
def load_data(file_path):
    return pd.read_csv(file_path, encoding='gbk')


def _generate_pi_transformer_report(y_true, y_pred, y_prob):
    df = pd.DataFrame({'label': y_true, 'pred': y_pred, 'prob': y_prob})
    TP = ((df['pred'] == 1) & (df['label'] == 1)).sum()
    FP = ((df['pred'] == 1) & (df['label'] == 0)).sum()
    TN = ((df['pred'] == 0) & (df['label'] == 0)).sum()
    FN = ((df['pred'] == 0) & (df['label'] == 1)).sum()

    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    accuracy = (TP + TN) / len(df)
    miss_rate = FN / (TP + FN) if TP + FN else 0
    false_alarm = FP / (FP + TN) if FP + TN else 0

    print(f"[类别分布] 正样本: {(df['label'] == 1).sum()}, 负样本: {(df['label'] == 0).sum()}")
    print(f"[混淆矩阵] TP={TP}, FP={FP}, TN={TN}, FN={FN}")
    print("----- 性能指标 -----")
    print(f"准确率: {accuracy:.2%}  精确率: {precision:.2%}  召回率: {recall:.2%}  F1: {f1:.2%}")
    print(f"漏报率: {miss_rate:.2%}  误报率: {false_alarm:.2%}")
    return dict(accuracy=accuracy, precision=precision, recall=recall, f1=f1,
                miss_rate=miss_rate, false_alarm=false_alarm)


# ---------------- 编码器：复用你原来的 GRU ----------------
class GRUEncoder(nn.Module):
    def __init__(self, input_dim=4, d_model=32):
        super().__init__()
        self.embed = nn.Linear(input_dim, d_model)
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=1,          # ⭐降复杂度
            batch_first=True,
            bidirectional=False    # ⭐去双向
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.embed(x)
        y, _ = self.gru(x)
        y = y[:, -1, :]          # ⭐最后时刻
        return self.norm(y)

# ---------------- 交互模块 ----------------
class Interaction(nn.Module):
    """条件门控交互（替换外积CNN）"""
    def __init__(self, static_dim=19, dynamic_dim=4, out_dim=128):
        super().__init__()
        self.sensitivity_gate = nn.Sequential(
            nn.Linear(static_dim, 32), nn.ReLU(),
            nn.Linear(32, dynamic_dim), nn.Sigmoid()
        )
        self.fusion = nn.Sequential(
            nn.Linear(dynamic_dim, 64), nn.ReLU(),
            nn.Linear(64, out_dim)
        )

    def forward(self, static, dynamic):
        if dynamic.dim() == 3:
            dynamic = dynamic.mean(dim=1)

        gate = self.sensitivity_gate(static)

        # ⭐关键修改：只允许削弱，不允许增强
        modulated_dynamic = dynamic * (0.5 + 0.5 * gate)

        return self.fusion(modulated_dynamic)


# ---------------- 静态分支：易发度 ----------------
class StaticBranch(nn.Module):
    def __init__(self, in_dim=19, hid_dim=32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, 1),
            nn.Tanh()   # ⭐限制范围
        )

    def forward(self, x):
        return self.mlp(x)


# ---------------- 动态分支：诱发度 ----------------
class DynamicBranch(nn.Module):
    def __init__(self, in_dim=4, hid_dim=32):
        super().__init__()
        self.enc = GRUEncoder(in_dim, hid_dim)
        self.fc = nn.Sequential(
            nn.Linear(hid_dim, 1),
            nn.Tanh()   # ⭐限制范围
        )

    def forward(self, x):
        return self.fc(self.enc(x))


# ---------------- 思维链融合 ----------------
class ChainOfThoughtFusion(nn.Module):
    """修正版：软门控加法融合 + 残差连接"""

    def __init__(self, interact_dim=128, hid_dim=64):
        super().__init__()
        # 门控生成（保留但软化）
        self.gate_s = nn.Sequential(nn.Linear(interact_dim, hid_dim), nn.Sigmoid())
        self.gate_d = nn.Sequential(nn.Linear(interact_dim, hid_dim), nn.Sigmoid())

        # 特征精炼（去掉输出层sigmoid，改用tanh保留负值）
        self.refine = nn.Sequential(
            nn.Linear(interact_dim + hid_dim, 64),
            nn.LayerNorm(64),  # 添加归一化稳定训练
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
            nn.Tanh()  # 改为tanh，输出[-1,1]，保留负信号
        )

        # 可学习融合权重（替代硬乘法）
        self.fusion_weight = nn.Parameter(torch.tensor([0.5, 0.5]))

        self.conflict_weight = nn.Parameter(torch.tensor(0.1))

    def forward(self, E_s, E_d, I):
        gate_s = self.gate_s(I)
        gate_d = self.gate_d(I)

        E_s_active = E_s * gate_s
        E_d_active = E_d * gate_d
        # E_s_active = E_s * (0.3 + 0.7 * gate_s)
        # E_d_active = E_d * (0.3 + 0.7 * gate_d)

        # ⭐关键：冲突抑制
        conflict = torch.abs(E_s - E_d)

        w = torch.softmax(self.fusion_weight, dim=0)

        conflict_weight = F.softplus(self.conflict_weight)
        E_fuse = w[0] * E_s_active + w[1] * E_d_active - 0.4 * conflict
        # E_fuse = w[0] * E_s_active + w[1] * E_d_active - conflict_weight * conflict

        combined = torch.cat([I, E_fuse], dim=1)

        H = self.refine(combined)
        H = (H + 1) / 2

        return H, {
            'E_s': E_s,
            'E_d': E_d,
            'E_fuse': E_fuse
        }

# ---------------- 最终模型 ----------------
class CoTModel(nn.Module):
    def __init__(self, static_dim=19, dynamic_dim=4, hid_dim=64, interact_dim=128):
        super().__init__()
        self.static_branch = StaticBranch(static_dim, hid_dim)
        self.dynamic_branch = DynamicBranch(dynamic_dim, hid_dim)
        self.interact_cnn = Interaction(static_dim, dynamic_dim, interact_dim)
        self.fusion = ChainOfThoughtFusion(interact_dim, hid_dim)
        # 简单分类头：危险度 -> 2 类
        self.cls = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )

    def forward(self, dynamic_seq, static_feat):
        E_s = self.static_branch(static_feat)
        E_d = self.dynamic_branch(dynamic_seq)
        I = self.interact_cnn(static_feat, dynamic_seq.mean(dim=1) if dynamic_seq.dim() == 3 else dynamic_seq)
        H, info = self.fusion(E_s, E_d, I)
        logits = self.cls(H)
        return logits, info


# ---------------- 数据预处理 ----------------
def enhanced_preprocess_data(data, env_scaler=None, seq_scaler=None, fit=False):
    y = data.iloc[:, 0].values
    static_env = data.iloc[:, 4:4 + 19].values
    rainfall_seq = data.iloc[:, 4 + 19:4 + 23].values

    static_env = np.nan_to_num(static_env, nan=0.0, posinf=0.0, neginf=0.0)
    rainfall_seq = np.nan_to_num(rainfall_seq, nan=0.0, posinf=0.0, neginf=0.0)

    if fit:
        env_scaler = env_scaler or MinMaxScaler()
        env_scaler.fit(static_env)
        seq_scaler = seq_scaler or MinMaxScaler()
        seq_scaler.fit(rainfall_seq)

    static_env = env_scaler.transform(static_env)
    rainfall_seq = seq_scaler.transform(rainfall_seq)
    return static_env.astype(np.float32), rainfall_seq.astype(np.float32), y, env_scaler, seq_scaler


# ---------- 保存 / 加载 ----------
def save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, seed=42):
    with open(f'scalers_cot_{seed}.pkl', 'wb') as f:
        pickle.dump({'env_scaler': env_scaler, 'seq_scaler': seq_scaler,
                     'static_dim': static_dim, 'seq_dim': seq_dim}, f)


def load_scalers(seed=42):
    with open(f'scalers_cot_{seed}.pkl', 'rb') as f:
        d = pickle.load(f)
    return d['env_scaler'], d['seq_scaler'], d['static_dim'], d['seq_dim']


# ---------------- 训练函数 ----------------
def train_cot(seed=42, verbose=True):
    torch.manual_seed(seed);
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    pos_data = load_data("危险性样本集正new降雨纠正.csv")
    neg_data = load_data("危险性样本集_时空随机_负降雨纠正1.csv")
    # neg_data = load_data("危险性样本集负new降雨纠正1.csv")
    all_data = pd.concat([pos_data, neg_data], ignore_index=True)

    # 修改为：仅在训练数据上拟合scaler，不包含预测样本
    _, _, _, env_scaler, seq_scaler = enhanced_preprocess_data(all_data, fit=True)

    # 训练/测试划分
    pos_train = int(len(pos_data) * 0.8)
    neg_train = int(len(neg_data) * 0.8)
    train_df = pd.concat([pos_data.iloc[:pos_train], neg_data.iloc[:neg_train]], ignore_index=True)
    test_df = pd.concat([pos_data.iloc[pos_train:], neg_data.iloc[neg_train:]], ignore_index=True)
    y_train = np.concatenate([np.ones(pos_train), np.zeros(neg_train)])
    y_test = np.concatenate([np.ones(len(pos_data) - pos_train), np.zeros(len(neg_data) - neg_train)])

    static_train, seq_train, _, _, _ = enhanced_preprocess_data(train_df, env_scaler, seq_scaler, fit=False)
    static_test, seq_test, _, _, _ = enhanced_preprocess_data(test_df, env_scaler, seq_scaler, fit=False)

    # 对齐
    n_train = min(len(static_train), len(seq_train), len(y_train))
    n_test = min(len(static_test), len(seq_test), len(y_test))
    static_train, seq_train, y_train = static_train[:n_train], seq_train[:n_train], y_train[:n_train]
    static_test, seq_test, y_test = static_test[:n_test], seq_test[:n_test], y_test[:n_test]

    # 转 tensor 并统一 3-D 动态序列
    def make_tensor(static, seq, y=None):
        static = torch.tensor(static, dtype=torch.float32)
        seq = torch.tensor(seq, dtype=torch.float32)
        if seq.dim() == 2:
            seq = seq.unsqueeze(1)  # (B,1,4)
        if y is None:
            return static, seq
        y = torch.tensor(y, dtype=torch.long)
        return static, seq, y

    static_train, seq_train, y_train = make_tensor(static_train, seq_train, y_train)
    static_test, seq_test, y_test = make_tensor(static_test, seq_test, y_test)

    train_loader = DataLoader(TensorDataset(seq_train, static_train, y_train),
                              batch_size=16, shuffle=True)
    test_loader = DataLoader(TensorDataset(seq_test, static_test, y_test),
                             batch_size=16, shuffle=False)

    static_dim = static_train.shape[1]
    seq_dim = seq_train.shape[2]

    model = CoTModel(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
    if verbose:
        print(f"CoTModel 参数量: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)

    # 添加类别权重计算（解决类别不平衡）
    from collections import Counter
    class_counts = Counter(y_train.cpu().numpy() if isinstance(y_train, torch.Tensor) else y_train)
    total = sum(class_counts.values())
    # 权重 = 总样本数 / (类别数 * 该类样本数)，避免极端权重可加入平滑
    weights = [total / (len(class_counts) * class_counts[i]) for i in range(len(class_counts))]
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    print(f"类别权重: {weights}, 类别分布: {dict(class_counts)}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=2e-3, epochs=120,
        steps_per_epoch=len(train_loader), pct_start=0.3)

    best_f1 = 0
    patience = 0
    for epoch in range(200):
        model.train()
        for seq, static, y in train_loader:
            seq, static, y = seq.to(device), static.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(seq, static)
            probs = torch.softmax(logits, dim=1)[:, 1]
            # ⭐关键：分布约束（防止整体偏高）
            reg = torch.mean((probs - 0.5) ** 2)
            loss = criterion(logits, y) + 0.1 * reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        # eval
        model.eval()
        y_true, y_pred, y_prob = [], [], []
        with torch.no_grad():
            for seq, static, y in test_loader:
                seq, static = seq.to(device), static.to(device)
                logits, _ = model(seq, static)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                preds = (probs[:, 1] >= 0.6).astype(int)
                y_true.extend(y.numpy());
                y_pred.extend(preds);
                y_prob.extend(probs[:, 1])
        metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)
        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1'];
            patience = 0
            torch.save(model.state_dict(), f'cot_best_new{seed}.pth')
        else:
            patience += 1
        if patience >= 10:
            print("Early stop.");
            break

    # 最终测试
    model.load_state_dict(torch.load(f'cot_best_new{seed}.pth', map_location=device))
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for seq, static, y in test_loader:
            seq, static = seq.to(device), static.to(device)
            logits, _ = model(seq, static)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = (probs[:, 1] >= 0.6).astype(int)
            y_true.extend(y.numpy());
            y_pred.extend(preds);
            y_prob.extend(probs[:, 1])
    best_metrics = _generate_pi_transformer_report(y_true, y_pred, y_prob)

    print("\n===== CoT 模型最终指标 =====")
    print(f"准确率: {best_metrics['accuracy']:.4f}")
    print(f"精确率: {best_metrics['precision']:.4f}")
    print(f"召回率: {best_metrics['recall']:.4f}")
    print(f"F1: {best_metrics['f1']:.4f}")
    print(f"漏报率: {best_metrics['miss_rate']:.4f}")
    print(f"误报率: {best_metrics['false_alarm']:.4f}")

    save_scalers(env_scaler, seq_scaler, static_dim, seq_dim, seed)
    return best_metrics


# ---------------- 预测 + 导出 ----------------
def predict_cot(seed=42):
    env_scaler, seq_scaler, static_dim, seq_dim = load_scalers(seed)
    pred_data = load_data('20240526_prediction_samples.csv')
    pred_data.insert(0, 'dummy_label', 0)
    static_pred, seq_pred, _, _, _ = enhanced_preprocess_data(
        pred_data, env_scaler, seq_scaler, fit=False)
    static_pred, seq_pred = torch.tensor(static_pred, dtype=torch.float32), \
        torch.tensor(seq_pred, dtype=torch.float32)
    if seq_pred.dim() == 2:
        seq_pred = seq_pred.unsqueeze(1)
    pred_loader = DataLoader(TensorDataset(seq_pred, static_pred),
                             batch_size=16, shuffle=False)

    model = CoTModel(static_dim=static_dim, dynamic_dim=seq_dim).to(device)
    model.load_state_dict(torch.load(f'cot_best_new{seed}.pth', map_location=device))
    model.eval()

    risk_probs = []
    with torch.no_grad():
        for seq, static in pred_loader:
            seq, static = seq.to(device), static.to(device)
            logits, info = model(seq, static)
            risk_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())

    pd.DataFrame(np.array(risk_probs), columns=['similarity']).to_csv(
        'cot_0526_similarities_new0331.csv', index=False)
    print("预测完成，已保存 cot_0526_similarities_new0331.csv")


# ---------------- main ----------------
if __name__ == "__main__":
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    t0 = time.time()
    train_cot(seed=42, verbose=True)
    predict_cot(seed=42)
    print(f"总耗时: {time.time() - t0:.1f}s")