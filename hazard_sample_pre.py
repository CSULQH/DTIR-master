import os
import pandas as pd
import numpy as np
from osgeo import gdal, osr
from datetime import datetime, timedelta
from pyproj import CRS, Transformer
import time

# 设置路径
static_factors_path = r"E:\0FRAR易发性\pyGAT-master\FP-growth\frequency_ratio_rasters"
rainfall_data_path = r"F:\云南格点雨量数据"
base_output_dir = r"E:\GAT实验\GAT危险性评价"
rainfall_features_dir = os.path.join(base_output_dir, "降雨特征图")

# 创建输出目录
os.makedirs(base_output_dir, exist_ok=True)
os.makedirs(rainfall_features_dir, exist_ok=True)


def generate_static_factors_sample(factors_path, prediction_date='2023-08-13'):
    tif_files = [f for f in os.listdir(factors_path) if f.endswith('.tif')]
    data_dict = {}
    for f in tif_files:
        base_name = os.path.splitext(f)[0].split('_')[0]
        data_dict[base_name] = []

    if not tif_files:
        print("未找到TIF文件")
        return pd.DataFrame()

    first_file_name = tif_files[0]
    first_dataset = gdal.Open(os.path.join(factors_path, first_file_name))
    if first_dataset is None:
        print("无法打开第一个TIF文件")
        return pd.DataFrame()

    geotransform = first_dataset.GetGeoTransform()
    x_min, lon_step = geotransform[0], geotransform[1]
    y_max, lat_step = geotransform[3], geotransform[5]
    num_rows, num_cols = first_dataset.RasterYSize, first_dataset.RasterXSize

    # 初始化经纬度数组
    lons = np.linspace(x_min + lon_step / 2, x_min + lon_step * num_cols - lon_step / 2, num_cols)
    lats = np.linspace(y_max + lat_step / 2, y_max + lat_step * num_rows - lat_step / 2, num_rows)
    # 创建网格坐标
    y_grid, x_grid = np.meshgrid(lons, lats)

    # 预创建Transformer对象
    crs_input = CRS.from_epsg(4543)
    crs_output = CRS.from_epsg(4326)
    transformer = Transformer.from_crs(crs_input, crs_output)

    # 向量化坐标转换
    lat_grid, lon_grid = transformer.transform(x_grid, y_grid)

    # 读取每个tif文件
    for file_name in tif_files:
        file_path = os.path.join(factors_path, file_name)
        dataset = gdal.Open(file_path)
        if dataset is None:
            print(f"无法打开文件: {file_path}")
            continue
        band = dataset.GetRasterBand(1)
        array = band.ReadAsArray()

        base_name = os.path.splitext(file_name)[0].split('_')[0]
        data_dict[base_name].extend(array.flatten())

    hazard_points = np.zeros(num_rows * num_cols)
    data = pd.DataFrame(data_dict)
    data.insert(0, '灾害（隐患点）', hazard_points)
    data.insert(1, '预测时间', prediction_date)
    data.insert(2, '经度', lon_grid.flatten())
    data.insert(3, '纬度', lat_grid.flatten())

    # 保留原始经纬度列
    data['经度_原始'] = data['经度']
    data['纬度_原始'] = data['纬度']

    # 保留两位小数用于匹配
    data['经度'] = data['经度'].round(2)
    data['纬度'] = data['纬度'].round(2)

    return data


def generate_hazard_sample_new(static_factors_path, prediction_date='2023-08-13', output_dir=None):
    if output_dir is None:
        output_dir = base_output_dir
    start_time = time.time()

    # 生成基础预测样本
    static_data = generate_static_factors_sample(static_factors_path, prediction_date)

    # 添加雨量特征
    static_data = add_rainfall_features(static_data, prediction_date)

    # 恢复原始经纬度列
    static_data['经度'] = static_data['经度_原始']
    static_data['纬度'] = static_data['纬度_原始']
    static_data = static_data.drop(['经度_原始', '纬度_原始'], axis=1)

    # 保存最终预测样本
    output_file = f"{prediction_date.replace('-', '')}_prediction_samples.csv"
    output_path = os.path.join(output_dir, output_file)
    static_data.to_csv(output_path, index=False, encoding='gbk')
    print(f"预测样本已生成并保存到: {output_path}")

    end_time = time.time()
    print(f"危险性评价预测样本生成耗时: {end_time - start_time:.2f} 秒")

    return output_path


def add_rainfall_features(df_samples, prediction_date):
    date = datetime.strptime(prediction_date, '%Y-%m-%d')

    # 计算前一天最大小时降雨量
    prev_day_1h_matrix = get_rainfall_matrix_for_day(date - timedelta(days=1), time_interval=1)
    if prev_day_1h_matrix is not None:
        # 保留两位小数
        prev_day_1h_matrix['lon'] = prev_day_1h_matrix['lon'].round(2)
        prev_day_1h_matrix['lat'] = prev_day_1h_matrix['lat'].round(2)
        # 提取最大值
        max_rainfall = prev_day_1h_matrix.groupby(['lon', 'lat'])['rain'].max().reset_index()
        # 重命名列以便合并
        max_rainfall.rename(columns={'lon': '经度', 'lat': '纬度', 'rain': '前一天最大小时降雨量'}, inplace=True)
        # 合并到样本数据
        df_samples = pd.merge(df_samples, max_rainfall[['经度', '纬度', '前一天最大小时降雨量']],
                              on=['经度', '纬度'], how='left', suffixes=('', '_drop'))

    # # 计算历史7天最大3小时降雨量
    # max_3h_rainfall = None
    # for day in range(1, 8):
    #     check_date = date - timedelta(days=day)
    #     rainfall_matrix = get_rainfall_matrix_for_day(check_date, time_interval=3)
    #     if rainfall_matrix is not None:
    #         # 保留两位小数
    #         rainfall_matrix['lon'] = rainfall_matrix['lon'].round(2)
    #         rainfall_matrix['lat'] = rainfall_matrix['lat'].round(2)
    #         if max_3h_rainfall is None:
    #             max_3h_rainfall = rainfall_matrix
    #         else:
    #             max_3h_rainfall = pd.concat([max_3h_rainfall, rainfall_matrix])
    # if max_3h_rainfall is not None:
    #     max_rainfall = max_3h_rainfall.groupby(['lon', 'lat'])['rain'].max().reset_index()
    #     max_rainfall.rename(columns={'lon': '经度', 'lat': '纬度', 'rain': '历史7天最大3小时降雨量'}, inplace=True)
    #     df_samples = pd.merge(df_samples, max_rainfall[['经度', '纬度', '历史7天最大3小时降雨量']],
    #                           on=['经度', '纬度'], how='left', suffixes=('', '_drop'))

    # 计算历史7天有效降雨量

    # 计算历史7天最大3小时降雨量（修改部分）
    all_3h_data = []  # 存储所有天的3小时数据
    for day in range(1, 8):
        check_date = date - timedelta(days=day)
        # 先尝试获取3小时数据
        rainfall_3h = get_rainfall_matrix_for_day(check_date, time_interval=3)

        # 如果3小时数据不存在，则使用1小时数据计算3小时滑动和
        if rainfall_3h is None:
            rainfall_1h = get_rainfall_matrix_for_day(check_date, time_interval=1)
            if rainfall_1h is not None:
                # 对1小时数据进行3小时滑动窗口求和
                rainfall_1h_sorted = rainfall_1h.sort_values(['lon', 'lat', 'duration'])
                rainfall_3h = rainfall_1h_sorted.groupby(['lon', 'lat'])['rain'].rolling(
                    window=3, min_periods=1
                ).sum().reset_index()
                rainfall_3h = rainfall_3h.rename(columns={'rain': 'rain', 'level_2': 'duration'})

        # 如果获取到了数据（直接或通过1小时计算），添加到列表
        if rainfall_3h is not None and not rainfall_3h.empty:
            all_3h_data.append(rainfall_3h)

    # 计算最大值并合并到样本
    if all_3h_data:
        max_3h_rainfall = pd.concat(all_3h_data, ignore_index=True)
        max_3h_rainfall['lon'] = max_3h_rainfall['lon'].round(2)
        max_3h_rainfall['lat'] = max_3h_rainfall['lat'].round(2)
        max_rainfall = max_3h_rainfall.groupby(['lon', 'lat'])['rain'].max().reset_index()
        max_rainfall.rename(columns={'lon': '经度', 'lat': '纬度', 'rain': '历史7天最大3小时降雨量'}, inplace=True)
        df_samples = pd.merge(df_samples, max_rainfall[['经度', '纬度', '历史7天最大3小时降雨量']],
                              on=['经度', '纬度'], how='left', suffixes=('', '_drop'))

    effective_rainfall = None
    for day in range(0, 7):
        check_date = date - timedelta(days=day)
        rainfall_matrix = get_rainfall_matrix(check_date, time_interval=24)
        if rainfall_matrix is not None:
            # 保留两位小数
            rainfall_matrix['lon'] = rainfall_matrix['lon'].round(2)
            rainfall_matrix['lat'] = rainfall_matrix['lat'].round(2)
            filtered_matrix = rainfall_matrix[rainfall_matrix['rain'] > 1].copy()
            filtered_matrix['rain'] *= 0.8 ** day
            if effective_rainfall is None:
                effective_rainfall = filtered_matrix
            else:
                effective_rainfall = pd.concat([effective_rainfall, filtered_matrix])
    if effective_rainfall is not None:
        sum_rainfall = effective_rainfall.groupby(['lon', 'lat'])['rain'].sum().reset_index()
        sum_rainfall.rename(columns={'lon': '经度', 'lat': '纬度', 'rain': '历史7天有效降雨量'}, inplace=True)
        df_samples = pd.merge(df_samples, sum_rainfall[['经度', '纬度', '历史7天有效降雨量']],
                              on=['经度', '纬度'], how='left', suffixes=('', '_drop'))

    # 计算历史15天累计降雨量
    total_rainfall = None
    for day in range(0, 15):
        check_date = date - timedelta(days=day)
        rainfall_matrix = get_rainfall_matrix(check_date, time_interval=24)
        if rainfall_matrix is not None:
            # 保留两位小数
            rainfall_matrix['lon'] = rainfall_matrix['lon'].round(2)
            rainfall_matrix['lat'] = rainfall_matrix['lat'].round(2)
            if total_rainfall is None:
                total_rainfall = rainfall_matrix
            else:
                total_rainfall = pd.concat([total_rainfall, rainfall_matrix])
    if total_rainfall is not None:
        sum_rainfall = total_rainfall.groupby(['lon', 'lat'])['rain'].sum().reset_index()
        sum_rainfall.rename(columns={'lon': '经度', 'lat': '纬度', 'rain': '历史15天累计降雨量'}, inplace=True)
        df_samples = pd.merge(df_samples, sum_rainfall[['经度', '纬度', '历史15天累计降雨量']],
                              on=['经度', '纬度'], how='left', suffixes=('', '_drop'))

    # 计算历史第1-15天累计降雨量
    for day in range(1, 16):
        check_date = date - timedelta(days=day-1)
        rainfall_matrix = get_rainfall_matrix(check_date, time_interval=24)
        if rainfall_matrix is not None:
            # 保留两位小数
            rainfall_matrix['lon'] = rainfall_matrix['lon'].round(2)
            rainfall_matrix['lat'] = rainfall_matrix['lat'].round(2)
            # 直接使用当天的降雨量值
            rainfall_matrix.rename(columns={'lon': '经度', 'lat': '纬度', 'rain': f'历史第{day}天累计降雨量'},
                                   inplace=True)
            df_samples = pd.merge(df_samples, rainfall_matrix[['经度', '纬度', f'历史第{day}天累计降雨量']],
                                  on=['经度', '纬度'], how='left', suffixes=('', '_drop'))

    return df_samples


def get_rainfall_matrix_for_day(date, time_interval):
    """
    获取指定日期和时间间隔的雨量数据矩阵，遍历一天中所有 duration_str（000 到 023）
    """
    all_data = []
    for duration in range(24):
        duration_str = f"{duration:03d}"  # 生成从 '000' 到 '023' 的 duration_str
        day_rainfall = get_rainfall_matrix(date, time_interval, duration_str)
        if day_rainfall is not None:
            day_rainfall['duration'] = int(duration_str)
            all_data.append(day_rainfall)

    if not all_data:
        return None

    return pd.concat(all_data, ignore_index=True)


def get_rainfall_matrix(date, time_interval, duration_str=None):
    """
    获取指定日期、时间间隔和 duration_str 的雨量数据矩阵
    """
    year = date.strftime('%Y')
    year_month = date.strftime('%Y%m')
    day = date.strftime('%d')

    if duration_str is None:
        duration_str = '008'

    if time_interval == 1:
        interval_str = '01'
    elif time_interval == 3:
        interval_str = '03'
    elif time_interval == 6:
        interval_str = '06'
    elif time_interval == 12:
        interval_str = '12'
    elif time_interval == 24:
        interval_str = '24'
    else:
        return None

    path = os.path.join(rainfall_data_path, year, year_month, 'qpe', interval_str, day, duration_str)
    if not os.path.exists(path):
        return None

    file_list = [f for f in os.listdir(path) if f.endswith('.txt')]
    if not file_list:
        return None

    all_data = []
    for file_name in file_list:
        file_path = os.path.join(path, file_name)
        try:
            with open(file_path, 'r', encoding="utf-8") as f:
                lines = f.readlines()
                for line in lines[2:]:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        try:
                            lon = float(parts[0])
                            lat = float(parts[1])
                            rain = float(parts[2])
                            all_data.append({'lon': lon, 'lat': lat, 'rain': rain})
                        except ValueError:
                            continue
        except Exception as e:
            print(f"读取文件失败：文件路径={file_path}, 错误信息={str(e)}")
            continue

    if not all_data:
        return None

    return pd.DataFrame(all_data)


def save_similarities_as_tif(similarities, ori_filename, reference_filename):
    """
    将相似性数据保存为TIF文件，并处理空值填充为0以及保留两位小数
    """
    # 打开参考的TIFF文件，以获取其地理变换和投影信息
    ref_dataset = gdal.Open(reference_filename)
    if ref_dataset is None:
        print(f"无法打开参考文件: {reference_filename}")
        return  # 如果无法打开参考文件，直接返回

    ref_geotransform = ref_dataset.GetGeoTransform()
    ref_projection = ref_dataset.GetProjection()
    nXSize = ref_dataset.RasterXSize  # 列数
    nYSize = ref_dataset.RasterYSize  # 行数

    # 处理相似性数组
    # 1. 将NaN值填充为0
    similarities = np.nan_to_num(similarities, nan=0.0)
    # 2. 保留两位小数
    similarities = np.round(similarities, decimals=2)

    # 验证相似性数组的形状是否与参考文件一致
    if similarities.shape != (nYSize * nXSize,):
        print(f"相似性数组形状 {similarities.shape} 与参考文件形状 ({nYSize}, {nXSize}) 不匹配")
        return

    # 创建TIFF文件的驱动
    driver = gdal.GetDriverByName('GTiff')

    # 创建新的TIFF文件
    new_dataset = driver.Create(ori_filename, nXSize, nYSize, 1, gdal.GDT_Float32)

    # 设置新的TIFF文件的地理变换和投影信息
    new_dataset.SetGeoTransform(ref_geotransform)
    new_dataset.SetProjection(ref_projection)

    # 将similarities数组reshape成与参考TIFF文件一致的形状，并写入新的TIFF文件的第一个波段
    similarities_reshaped = np.reshape(similarities, (nYSize, nXSize))
    new_dataset.GetRasterBand(1).WriteArray(similarities_reshaped)

    # 清理和关闭文件
    new_dataset.FlushCache()
    new_dataset = None
    ref_dataset = None


def save_rainfall_features_as_tif(df_samples, prediction_date, reference_filename, rainfall_features_dir):
    """
    将雨量特征数据保存为TIF文件
    """
    # 定义降雨特征列
    rainfall_features = [
        '前一天最大小时降雨量',
        '历史7天最大3小时降雨量',
        '历史7天有效降雨量',
        '历史15天累计降雨量'
    ]
    for day in range(1, 16):
        rainfall_features.append(f'历史第{day}天累计降雨量')

    for feature_name in rainfall_features:
        try:
            # 提取特征数据
            feature_data = df_samples[feature_name].values

            # 创建输出文件名
            output_file = os.path.join(rainfall_features_dir, f"{feature_name}.tif")
            output_file_new = os.path.join(rainfall_features_dir, f"{prediction_date}_{feature_name}.tif")
            # 调用save_similarities_as_tif函数保存特征数据为TIF文件
            save_similarities_as_tif(feature_data, output_file, reference_filename)

            # 检查文件是否已存在并关闭所有引用
            if os.path.exists(output_file):
                # 尝试删除文件以避免权限问题
                try:
                    os.remove(output_file)
                except PermissionError:
                    print(f"无法删除文件: {output_file}，可能正在被其他程序使用")
                    continue

            # 重新保存文件
            save_similarities_as_tif(feature_data, output_file, reference_filename)

            # 裁剪文件
            boundary_shp = '行政边界/云南省.shp'
            try:
                # 使用gdal.Warp进行裁剪
                gdal.Warp(output_file_new, output_file, cutlineDSName=boundary_shp, cropToCutline=True, srcNodata=None,
                          dstNodata=-255)
            except Exception as e:
                print(f"裁剪文件失败: {output_file}, 错误信息: {str(e)}")

            print(f"已保存 {feature_name} 特征到 {output_file_new}")
        except Exception as e:
            print(f"处理特征 {feature_name} 时出错: {str(e)}")


if __name__ == "__main__":
    # 设置预测日期
    # prediction_date = '2025-09-30'
    prediction_date = '2023-08-08'
    reference_filename = '易发性.tif'  # 参考TIFF文件路径

    # 生成危险性评价预测样本
    output_path = generate_hazard_sample_new(static_factors_path, prediction_date)

    # 将特征数据保存为TIF文件
    df_samples = pd.read_csv(output_path, encoding='gbk')
    save_rainfall_features_as_tif(df_samples, prediction_date, reference_filename, rainfall_features_dir)