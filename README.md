# DTIR-master
DTIR: Reasoning Guided Dual Tower Interactive Model for Hazard Assessment of Rainfall-Induced Landslides
本仓库/代码集用于滑坡危险性评价实验，包含样本生成、降雨特征提取、模型训练与评估、预测结果栅格化等流程。实验以易发性静态因子和降雨特征为输入，构建正负样本，训练逻辑回归（LR）、深层多层感知机（DeepMLP）、图卷积网络（GCN）等模型，并输出危险性预测概率及 TIFF 栅格结果。代码中另包含实验性混合 PI-Transformer 脚本 TTT.py。
1. 实验设计概览
1.1 任务定义
任务：滑坡危险性二分类评价。

标签：1 表示危险性正样本，0 表示负样本。

输入：静态易发性因子 + 降雨特征。

输出：样本属于危险性正类的概率，或二分类预测标签。

最终可将预测概率 CSV 转换为与参考栅格一致的 TIFF 危险性图。

1.2 数据与样本
代码中主要使用以下样本文件：

文件	用途
危险性样本集正new降雨纠正.csv	正样本
危险性样本集_时空随机_负降雨纠正1.csv	时空随机负样本
2022-2025易发性样本集_时空随机.csv	生成危险性样本的易发性样本输入
2022-2025滑坡灾情点-297.xls	灾害点发生时间
20250930_prediction_samples.csv	预测样本，文件名随预测日期变化
样本生成脚本 Hazard_sample_gen_new.py 的逻辑为：

读取易发性样本集和灾害点 Excel；

正样本的“发生时间”赋值为灾害点 HAPPENEDDATE；

负样本随机生成发生时间，范围约为 2022-05-01 至 2025-05-01；

逐样本提取降雨特征；

输出 危险性样本集_时空随机负样本.csv。

注意：负样本随机日期未显式设置随机种子，复现时建议在脚本开头加入 np.random.seed(42)。

1.3 特征列
代码中模型统一读取 CSV 的第 5 至第 27 列，即 Python 0-based 切片：

python
data.iloc[:, 4:27]
共 23 维特征。根据 hazard_sample_pre.py 和 Hazard_sample_gen_new.py，降雨特征包括：

前一天最大小时降雨量；

历史 7 天最大 3 小时降雨量；

历史 7 天有效降雨量；

历史 15 天累计降雨量；

历史第 1～15 天累计降雨量。

其余列为静态易发性因子。代码中 GCN 对特征数有硬校验：

python
if len(self.feature_columns) != 23:
    raise ValueError(...)
若论文采用“4 列二阶降雨特征”版本，需要同步修改 MLP.py、GCN.py、LR.py 中的特征切片、GCN 特征数校验及预测样本列检查。

1.4 数据划分与预处理
模型	划分方式	预处理
LR	正、负样本各自按文件顺序前 80% 训练、后 20% 测试	SimpleImputer(fill_value=0) + MinMaxScaler
DeepMLP	正、负样本各自按文件顺序前 80% 训练、后 20% 测试	正样本拟合 MinMaxScaler，负样本使用同一 scaler
GCN	正、负样本各自按文件顺序前 80% 训练、后 20% 测试	数值转换、缺失值填 0、MinMaxScaler
注意：当前划分不是随机分层划分，而是按文件顺序切分。若论文使用随机划分，需要修改为 train_test_split 并固定随机种子。

1.5 模型与超参数
模型	主要结构	关键超参数	阈值
LR	LogisticRegression	C=1.0, solver='liblinear', max_iter=1000	0.6
DeepMLP	5 层全连接：input→128→128→128→64→2，ReLU + Dropout	dropout=0.5, AdamW lr=0.002, weight_decay=0.02, OneCycleLR max_lr=0.005, epochs=150, batch_size=32, patience=30	0.6
GCN	2 层 GCNConv + global_mean_pool + MLP 分类器	hidden_dim=64, AdamW lr=0.001, weight_decay=1e-4, CosineAnnealingLR, epochs=200, patience=15, batch_size=32	0.6
TTT	混合 PI-Transformer，含时序分支、特征分支、交叉注意力	代码未完整启用	—
GCN 的图构建方式：每个样本为一个图，23 个特征作为 23 个节点，节点特征维度为 1；根据训练集特征相关性矩阵，绝对值大于 0.3 的特征对建立边，去除自环。

1.6 评价指标
代码统一计算以下指标：

Accuracy：准确率；

Precision：精确率；

Recall：召回率；

F1 Score；

Miss Rate：漏报率，FN / (TP + FN)；

False Alarm：误报率，FP / (FP + TN)；

AUC：ROC AUC。

二分类阈值默认使用 0.6。MLP 和 GCN 使用正类概率阈值；LR 中先调用 predict 得到 0/1 标签后再做 >=0.6 判断，实际等价于使用模型默认分类结果。

2. 代码结构
文件	功能
Hazard_sample_gen_new.py	由易发性样本和灾害点生成带降雨特征的正负样本
hazard_sample_pre.py	由静态因子栅格和降雨数据生成指定日期的预测样本，并可导出降雨特征 TIFF
LR.py	逻辑回归训练、评估与预测
MLP.py	DeepMLP 训练、评估、早停、最佳模型保存与预测
GCN.py	GCN 图构建、训练、评估与预测
LS_prediction.py	将预测概率 CSV 转为 TIFF，并按行政边界裁剪
TTT.py	实验性混合 PI-Transformer 脚本，当前大部分代码被注释，未完整接入主流程
3. 环境依赖
建议环境：

Python >= 3.8

pandas

numpy

scikit-learn

torch

torch_geometric

matplotlib

GDAL / osgeo

pyproj

openpyxl（读取 .xls/.xlsx）

time、os、datetime 等标准库

安装示例：

bash
pip install pandas numpy scikit-learn torch torch-geometric matplotlib pyproj openpyxl
# GDAL 建议通过 conda 安装
conda install -c conda-forge gdal
4. 数据目录与路径配置
代码中存在大量 Windows 硬编码路径，复现前需统一修改。

4.1 降雨数据路径
Hazard_sample_gen_new.py 和 hazard_sample_pre.py 中：

python
rainfall_data_path = r"F:\云南格点雨量数据"
降雨数据目录结构为：

text
F:\云南格点雨量数据\
  YYYY\
    YYYYMM\
      qpe\
        01|03|06|12|24\
          DD\
            duration\
              YYYYMMDDduration.txt
文本文件通常前两行为文件头，后续每行包含：

text
lon lat rain
4.2 静态因子与输出路径
hazard_sample_pre.py 中：

python
static_factors_path = r"E:\0FRAR易发性\pyGAT-master\FP-growth\frequency_ratio_rasters"
base_output_dir = r"E:\GAT实验\GAT危险性评价"
rainfall_features_dir = os.path.join(base_output_dir, "降雨特征图")
4.3 参考栅格与行政边界
LS_prediction.py 和 hazard_sample_pre.py 中：

python
reference_filename = '易发性.tif'
boundary_shp = '行政边界/云南省.shp'
请确保参考栅格与行政边界文件在当前工作目录或修改为绝对路径。

5. 复现步骤
步骤 1：生成训练样本（可选）
如果已有正负样本 CSV，可跳过此步。

bash
python Hazard_sample_gen_new.py
脚本会读取：

2022-2025易发性样本集_时空随机.csv

2022-2025滑坡灾情点-297.xls

输出：

危险性样本集_时空随机负样本.csv

正样本文件需另行准备或由脚本生成后整理为 危险性样本集正new降雨纠正.csv。代码中负样本文件为 危险性样本集_时空随机_负降雨纠正1.csv，请确认文件名一致。

步骤 2：训练与评估模型
逻辑回归
bash
python LR.py
输出：

控制台性能指标；

LR_hazard_prednew.csv。

DeepMLP
bash
python MLP.py
输出：

控制台每轮指标；

最佳模型 best_deep_mlp.pth；

预测结果 DeepMLP_hazard_endnew.csv。

GCN
bash
python GCN.py
输出：

控制台指标；

最佳模型 best_gcn_landslide.pth；

损失曲线 training_validation_loss_GCN.png；

预测结果 gcn_hazard_endnew.csv。

注意：MLP.py 和 GCN.py 的预测输入路径硬编码为 E:\GAT实验\GAT危险性评价\20250930_prediction_samples.csv，请按实际预测日期修改。

步骤 3：生成指定日期的预测样本
修改 hazard_sample_pre.py 中的预测日期：

python
prediction_date = '2023-08-08'
运行：

bash
python hazard_sample_pre.py
输出：

{YYYYMMDD}_prediction_samples.csv；

降雨特征图 目录下的各降雨特征 TIFF。

该脚本会从静态因子栅格构建网格，将坐标由 EPSG:4543 转为 EPSG:4326，并将经纬度保留两位小数后与降雨数据匹配。

步骤 4：使用模型预测
训练脚本中的 predict_on_file 函数会读取预测样本 CSV 并输出概率 CSV。请确保：

预测样本列顺序与训练特征一致；

预测样本行顺序与参考栅格 flatten() 顺序一致；

输出 CSV 行数等于参考栅格行数 × 列数；

输出列名可为 similarity 或 Predicted_Value，LS_prediction.py 直接读取第一列数值。

步骤 5：预测结果栅格化
修改 LS_prediction.py 中的输入 CSV 和输出 TIFF 路径：

python
similarities_csv_filename = '.../DeepMLP_hazard_endnew.csv'
save_filename_end = '.../MLP_hazardnew0930.tif'
运行：

bash
python LS_prediction.py
脚本逻辑：

读取参考栅格 易发性.tif 的地理变换、投影、行列数；

将预测 CSV 第一列 reshape 为 (nYSize, nXSize)；

写入临时 TIFF；

使用 gdal.Warp 按 行政边界/云南省.shp 裁剪；

输出最终危险性 TIFF，NoData 为 -255；

删除临时文件。

6. 输出文件说明
输出	说明
best_deep_mlp.pth	DeepMLP 最佳模型权重，按测试集 F1 保存
best_gcn_landslide.pth	GCN 最佳模型权重，按验证损失保存
training_validation_loss_GCN.png	GCN 训练/验证损失曲线
DeepMLP_hazard_endnew.csv	DeepMLP 预测概率
gcn_hazard_endnew.csv	GCN 预测概率
LR_hazard_prednew.csv	LR 预测概率
*_hazardnew*.tif	裁剪后的危险性栅格
{date}_prediction_samples.csv	指定日期预测样本
降雨特征图/*.tif	各降雨特征栅格
7. 复现注意事项与常见问题
编码问题：CSV 读写统一使用 encoding='gbk'。若文件实际为 UTF-8，请修改编码参数。

路径硬编码：多个脚本包含 E:\GAT实验\...、F:\云南格点雨量数据 等路径，复现前需全局替换。

特征列一致性：所有模型均假设第 5～27 列为 23 维特征。若使用“4 列二阶降雨特征”版本，需同步修改 iloc[:, 4:27]、GCN 的 len == 23 校验和预测列检查。

样本顺序：当前按文件顺序切分训练/测试集，且预测结果栅格化依赖样本顺序与栅格 flatten 顺序一致。不要随意打乱预测样本顺序。

随机性：MLP 设置了随机种子 42；GCN 未显式设置；负样本随机日期未设置种子。若需严格复现，请统一设置 random、numpy、torch 种子。

阈值：所有模型默认使用 0.6 阈值。若论文使用 0.5 或其他阈值，请修改 predicted = (probabilities[:, 1] >= 0.6) 等位置。

GCN 最佳模型评估：GCN.py 在加载最佳模型后重新调用 evaluate()，最终打印的 best_metrics 是加载后模型在测试集上的指标，不是训练过程中最佳轮次的指标快照。若论文要求报告最佳轮次指标，建议在训练循环中保存对应指标。

TTT.py 未完整启用：该文件包含混合 PI-Transformer、降雨特征工程和交互特征函数，但大量代码被注释，末尾不完整。复现 TTT 实验需先补全训练循环、数据加载、预测和主函数。

GDAL 裁剪：LS_prediction.py 使用 cropToCutline=False，hazard_sample_pre.py 中降雨特征导出使用 cropToCutline=True。若裁剪范围不一致，请按论文要求统一。

预测样本行数：栅格化前请检查预测 CSV 行数是否等于参考栅格 nYSize * nXSize，否则 reshape 会失败或结果错位。

8. 建议的复现命令顺序
bash
# 1. 生成训练样本（如已有样本可跳过）
python Hazard_sample_gen_new.py

# 2. 训练与评估
python LR.py
python MLP.py
python GCN.py

# 3. 生成预测样本
# 修改 hazard_sample_pre.py 中 prediction_date 后运行
python hazard_sample_pre.py

# 4. 使用各模型预测，输出 CSV
# 修改 MLP.py / GCN.py / LR.py 中预测样本路径后运行
python MLP.py
python GCN.py
python LR.py

# 5. 将预测 CSV 转为 TIFF
# 修改 LS_prediction.py 中输入 CSV 和输出 TIFF 路径后运行
python LS_prediction.py
9. 引用与联系
如使用本代码，请结合论文中的实验设置引用相应方法。代码作者信息见各脚本文件头：

Author: Qinghao Liu

Email: 1580748414@qq.com

复现过程中如遇路径、编码、特征列或 GDAL 环境问题，优先检查上述“复现注意事项”。
