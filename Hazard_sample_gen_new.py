import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import time  # 用于计时

# 全局变量
rainfall_data_path = r"F:\云南格点雨量数据"  # 降雨数据存储路径

def generate_hazard_sample(input_path, disaster_path, output_dir):
    start_time = time.time()  # 开始计时

    # 读取易发性样本集，指定文件编码
    df_samples = pd.read_csv(input_path, encoding='gbk')

    # 读取灾害点数据集
    df_disasters = pd.read_excel(disaster_path)

    # 格式化灾害点数据集的时间字段，只保留年/月/日
    df_disasters['HAPPENEDDATE'] = pd.to_datetime(df_disasters['HAPPENEDDATE']).dt.date
    df_disasters['HAPPENEDDATE'] = df_disasters['HAPPENEDDATE'].astype(str)

    # 添加“发生时间”字段
    df_samples.insert(1, '发生时间', '')  # 在第二列插入空列

    # 处理正样本：直接将df_disasters的HAPPENEDDATE赋值给正样本的'发生时间'
    positive_samples = df_samples[df_samples['灾害（隐患点）'] == 1]
    df_samples.loc[positive_samples.index, '发生时间'] = df_disasters['HAPPENEDDATE'].values

    # 处理未匹配到的正样本（如果存在）
    unmatched_positive = df_samples[(df_samples['灾害（隐患点）'] == 1) & (df_samples['发生时间'] == '')]
    df_samples.loc[unmatched_positive.index, '发生时间'] = '2025-05-01'

    # 处理负样本：生成随机时间
    random_dates = [datetime(2022, 5, 1) + timedelta(days=np.random.randint(0, (datetime(2025, 5, 1) - datetime(2022, 5, 1)).days))
                    for _ in range(len(df_samples[df_samples['灾害（隐患点）'] == 0]))]
    df_samples.loc[df_samples['灾害（隐患点）'] == 0, '发生时间'] = [date.strftime('%Y-%m-%d') for date in random_dates]

    # 添加降雨特征
    df_samples = add_rainfall_features(df_samples)

    # 保存结果
    output_file = r'危险性样本集_时空随机负样本.csv'
    # output_file = r'危险性样本集_频率比优化.csv'
    output_path = os.path.join(output_dir, output_file)
    df_samples.to_csv(output_path, index=False, encoding='gbk')
    print(f"文件已生成并保存到: {output_path}")

    end_time = time.time()  # 结束计时
    elapsed_time = end_time - start_time
    print(f"generate_hazard_sample 函数执行耗时: {elapsed_time:.2f} 秒")


def add_rainfall_features(df_samples):
    # 新增列
    df_samples['前一天最大小时降雨量'] = 0.0
    df_samples['历史7天最大3小时降雨量'] = 0.0
    df_samples['历史7天有效降雨量'] = 0.0
    df_samples['历史15天累计降雨量'] = 0.0

    # 新增历史15天每天的累计降雨量的列
    for day in range(1, 16):
        df_samples[f'历史第{day}天累计降雨量'] = 0.0

    # 遍历每一行样本
    for idx in df_samples.index:
        date_str = df_samples.loc[idx, '发生时间']
        lon = format(df_samples.loc[idx, '经度'], '.2f')  # 保留两位小数
        lat = format(df_samples.loc[idx, '纬度'], '.2f')  # 保留两位小数

        # 转换日期格式为 datetime
        try:
            date = datetime.strptime(date_str, '%Y-%m-%d')
            # 打印正在处理的样本信息
            print(f"正在处理 时间：{date_str} 经度：{lon} 纬度：{lat} 的样本数据")
        except:
            # 打印正在处理的样本信息
            print(f"{date_str} 为无效日期")
            continue  # 跳过无效日期

        # 提取降雨特征
        max_1h_prev_day = get_max_1h_rainfall_prev_day(date, lon, lat)
        max_3h_7days = get_max_3h_rainfall_7days(date, lon, lat)
        effective_rain_7days = get_effective_rainfall_7days(date, lon, lat)
        total_rain_15days = get_total_rainfall_15days(date, lon, lat)

        # 赋值
        df_samples.loc[idx, '前一天最大小时降雨量'] = max_1h_prev_day
        df_samples.loc[idx, '历史7天最大3小时降雨量'] = max_3h_7days
        df_samples.loc[idx, '历史7天有效降雨量'] = effective_rain_7days
        df_samples.loc[idx, '历史15天累计降雨量'] = total_rain_15days

        # 计算历史15天每天的累计降雨量
        for day in range(1, 16):
            check_date = date - timedelta(days=day-1)
            rain = get_rainfall_data(check_date, lon, lat, time_interval=24, duration=8)  # 假设0代表日降雨量
            df_samples.loc[idx, f'历史第{day}天累计降雨量'] = rain if rain is not None else 0.0

    return df_samples


def get_rainfall_data(date, lon, lat, time_interval, duration):
    """
    根据日期、经纬度、时间间隔和持续时间获取降雨数据
    """
    # 构建文件路径
    year = date.strftime('%Y')
    year_month = date.strftime('%Y%m')
    day = date.strftime('%d')
    duration_str = f"{duration:03d}"

    if time_interval == 1:  # 1小时
        path = os.path.join(rainfall_data_path, year, year_month, 'qpe', '01', day, duration_str)
    elif time_interval == 3:  # 3小时
        path = os.path.join(rainfall_data_path, year, year_month, 'qpe', '03', day, duration_str)
    elif time_interval == 6:  # 6小时
        path = os.path.join(rainfall_data_path, year, year_month, 'qpe', '06', day, duration_str)
    elif time_interval == 12:  # 12小时
        path = os.path.join(rainfall_data_path, year, year_month, 'qpe', '12', day, duration_str)
    elif time_interval == 24:  # 24小时
        path = os.path.join(rainfall_data_path, year, year_month, 'qpe', '24', day, duration_str)
    else:
        return None

    # 构建文件名
    date_str = date.strftime('%Y%m%d')
    file_name = f"{date_str}{duration_str}.txt"
    file_path = os.path.join(path, file_name)

    # 检查文件是否存在
    if not os.path.exists(file_path):
        print("路径不存在")
        return None

    # 读取文件
    try:
        with open(file_path, 'r', encoding="utf-8") as f:
            lines = f.readlines()
            for line in lines[2:]:  # 跳过前两行文件头
                parts = line.strip().split()
                if len(parts) >= 3:
                    try:
                        lon_file = float(parts[0])
                        lat_file = float(parts[1])
                        rain = float(parts[2])
                        if abs(lon_file - float(lon)) < 1e-4 and abs(lat_file - float(lat)) < 1e-4:
                            return rain
                    except ValueError:
                        continue  # 跳过无法转换为数值的行
    except Exception as e:
        print(f"读取文件失败：文件路径={file_path}, 错误信息={str(e)}")
        return None


def get_max_1h_rainfall_prev_day(date, lon, lat):
    """
    获取前一天最大小时降雨量
    """
    prev_date = date - timedelta(days=1)
    max_rain = 0.0

    for hour in range(24):
        check_date = prev_date.replace(hour=hour)
        rain = get_rainfall_data(check_date, lon, lat, time_interval=1, duration=hour)
        if rain is not None and rain > max_rain:
            max_rain = rain

    return max_rain


# def get_max_3h_rainfall_7days(date, lon, lat):
#     """
#     获取历史7天最大3小时降雨量
#     """
#     max_rain = 0.0
#
#     for day in range(1, 8):
#         check_date = date - timedelta(days=day)
#         for hour in range(0, 24, 1):
#             rain = get_rainfall_data(check_date, lon, lat, time_interval=3, duration=hour)
#             if rain is not None and rain > max_rain:
#                 max_rain = rain
#
#     return max_rain

def get_max_3h_rainfall_7days(date, lon, lat):
    """
    获取历史7天最大3小时降雨量
    如果3小时数据不存在，则使用1小时数据进行叠加计算
    """
    max_rain = 0.0

    for day in range(1, 8):
        check_date = date - timedelta(days=day)
        for hour in range(0, 24, 1):
            # 尝试获取3小时数据
            rain = get_rainfall_data(check_date, lon, lat, time_interval=3, duration=hour)

            if rain is None:
                # 如果3小时数据不存在，则使用1小时数据进行叠加计算
                rain = 0.0
                for sub_hour in range(hour - 3, hour):
                    rain += get_rainfall_data(check_date, lon, lat, time_interval=1, duration=sub_hour) or 0.0

            if rain is not None and rain > max_rain:
                max_rain = rain

    return max_rain


def get_effective_rainfall_7days(date, lon, lat):
    """
    获取历史7天有效降雨量（例如：日降雨量大于1mm的天数有效雨量之和）
    """
    effective_rain = 0.0

    for day in range(0, 7):
        check_date = date - timedelta(days=day)
        rain = get_rainfall_data(check_date, lon, lat, time_interval=24, duration=8)  # 假设0代表日降雨量
        if rain is not None and rain > 1:
            effective_rain += rain * 0.8 ** day

    return effective_rain


def get_total_rainfall_15days(date, lon, lat):
    """
    获取历史15天累计降雨量
    """
    total_rain = 0.0

    for day in range(1, 16):
        check_date = date - timedelta(days=day-1)
        rain = get_rainfall_data(check_date, lon, lat, time_interval=24, duration=8)  # 假设0代表日降雨量
        if rain is not None:
            total_rain += rain

    return total_rain


if __name__ == '__main__':
    # input_file = r'2022-2024易发性样本集_频率比优化.csv'
    # disaster_file = r'2022-2024滑坡灾情点-127.xls'

    # input_file = r'2022-2025易发性样本集_频率比优化.csv'
    input_file = r'2022-2025易发性样本集_时空随机.csv'
    disaster_file = r'2022-2025滑坡灾情点-297.xls'
    output_dir = r'E:\GAT实验\GAT危险性评价'
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 生成并保存文件
    generate_hazard_sample(input_file, disaster_file, output_dir)



# 以下是并行处理方案
# import pandas as pd
# import numpy as np
# import os
# from datetime import datetime, timedelta
# import time  # 用于计时
# from concurrent.futures import ProcessPoolExecutor, as_completed
#
# # 全局变量
# rainfall_data_path = r"F:\云南格点雨量数据"  # 降雨数据存储路径
#
# def generate_hazard_sample(input_path, disaster_path, output_dir):
#     start_time = time.time()  # 开始计时
#
#     # 读取易发性样本集，指定文件编码
#     df_samples = pd.read_csv(input_path, encoding='gbk')
#
#     # 读取灾害点数据集
#     df_disasters = pd.read_excel(disaster_path)
#
#     # 格式化灾害点数据集的时间字段，只保留年/月/日
#     df_disasters['HAPPENEDDATE'] = pd.to_datetime(df_disasters['HAPPENEDDATE']).dt.date
#     df_disasters['HAPPENEDDATE'] = df_disasters['HAPPENEDDATE'].astype(str)
#
#     # 添加“发生时间”字段
#     df_samples.insert(1, '发生时间', '')  # 在第二列插入空列
#
#     # 处理正样本：直接将df_disasters的HAPPENEDDATE赋值给正样本的'发生时间'
#     positive_samples = df_samples[df_samples['灾害（隐患点）'] == 1]
#     df_samples.loc[positive_samples.index, '发生时间'] = df_disasters['HAPPENEDDATE'].values
#
#     # 处理未匹配到的正样本（如果存在）
#     unmatched_positive = df_samples[(df_samples['灾害（隐患点）'] == 1) & (df_samples['发生时间'] == '')]
#     df_samples.loc[unmatched_positive.index, '发生时间'] = '2025-05-01'
#
#     # 处理负样本：生成随机时间
#     random_dates = [datetime(2022, 5, 1) + timedelta(days=np.random.randint(0, (datetime(2024, 5, 1) - datetime(2022, 5, 1)).days))
#                     for _ in range(len(df_samples[df_samples['灾害（隐患点）'] == 0]))]
#     df_samples.loc[df_samples['灾害（隐患点）'] == 0, '发生时间'] = [date.strftime('%Y-%m-%d') for date in random_dates]
#
#     # 添加降雨特征
#     df_samples = add_rainfall_features_parallel(df_samples)
#
#     # 保存结果
#     output_file = r'危险性样本集_频率比优化.csv'
#     output_path = os.path.join(output_dir, output_file)
#     df_samples.to_csv(output_path, index=False, encoding='gbk')
#     print(f"文件已生成并保存到: {output_path}")
#
#     end_time = time.time()  # 结束计时
#     elapsed_time = end_time - start_time
#     print(f"generate_hazard_sample 函数执行耗时: {elapsed_time:.2f} 秒")
#
#
# def add_rainfall_features_parallel(df_samples):
#     # 新增列
#     df_samples['前一天最大小时降雨量'] = 0.0
#     df_samples['历史7天最大3小时降雨量'] = 0.0
#     df_samples['历史7天有效降雨量'] = 0.0
#     df_samples['历史15天累计降雨量'] = 0.0
#
#     # 新增历史15天每天的累计降雨量的列
#     for day in range(1, 16):
#         df_samples[f'历史第{day}天累计降雨量'] = 0.0
#
#     # 使用多进程并行处理
#     with ProcessPoolExecutor() as executor:
#         futures = []
#         for idx in df_samples.index:
#             date_str = df_samples.loc[idx, '发生时间']
#             lon = format(df_samples.loc[idx, '经度'], '.2f')  # 保留两位小数
#             lat = format(df_samples.loc[idx, '纬度'], '.2f')  # 保留两位小数
#
#             future = executor.submit(process_sample, idx, date_str, lon, lat)
#             futures.append(future)
#
#         for future in as_completed(futures):
#             result = future.result()
#             if result:
#                 idx, max_1h_prev_day, max_3h_7days, effective_rain_7days, total_rain_15days, day_rains = result
#                 df_samples.loc[idx, '前一天最大小时降雨量'] = max_1h_prev_day
#                 df_samples.loc[idx, '历史7天最大3小时降雨量'] = max_3h_7days
#                 df_samples.loc[idx, '历史7天有效降雨量'] = effective_rain_7days
#                 df_samples.loc[idx, '历史15天累计降雨量'] = total_rain_15days
#                 for day in range(1, 11):
#                     df_samples.loc[idx, f'历史第{day}天累计降雨量'] = day_rains.get(day, 0.0)
#
#     return df_samples
#
#
# def process_sample(idx, date_str, lon, lat):
#     try:
#         date = datetime.strptime(date_str, '%Y-%m-%d')
#     except:
#         print(f"{date_str} 为无效日期")
#         return None
#
#     max_1h_prev_day = get_max_1h_rainfall_prev_day(date, lon, lat)
#     max_3h_7days = get_max_3h_rainfall_7days(date, lon, lat)
#     effective_rain_7days = get_effective_rainfall_7days(date, lon, lat)
#     total_rain_15days = get_total_rainfall_15days(date, lon, lat)
#
#     day_rains = {}
#     for day in range(1, 11):
#         check_date = date - timedelta(days=day)
#         rain = get_rainfall_data(check_date, lon, lat, time_interval=24, duration=8)  # 假设0代表日降雨量
#         day_rains[day] = rain if rain is not None else 0.0
#
#     return idx, max_1h_prev_day, max_3h_7days, effective_rain_7days, total_rain_15days, day_rains
#
#
# def get_rainfall_data(date, lon, lat, time_interval, duration):
#     """
#     根据日期、经纬度、时间间隔和持续时间获取降雨数据
#     """
#     # 构建文件路径
#     year = date.strftime('%Y')
#     year_month = date.strftime('%Y%m')
#     day = date.strftime('%d')
#     duration_str = f"{duration:03d}"
#
#     if time_interval == 1:  # 1小时
#         path = os.path.join(rainfall_data_path, year, year_month, 'qpe', '01', day, duration_str)
#     elif time_interval == 3:  # 3小时
#         path = os.path.join(rainfall_data_path, year, year_month, 'qpe', '03', day, duration_str)
#     elif time_interval == 6:  # 6小时
#         path = os.path.join(rainfall_data_path, year, year_month, 'qpe', '06', day, duration_str)
#     elif time_interval == 12:  # 12小时
#         path = os.path.join(rainfall_data_path, year, year_month, 'qpe', '12', day, duration_str)
#     elif time_interval == 24:  # 24小时
#         path = os.path.join(rainfall_data_path, year, year_month, 'qpe', '24', day, duration_str)
#     else:
#         return None
#
#     # 构建文件名
#     date_str = date.strftime('%Y%m%d')
#     file_name = f"{date_str}{duration_str}.txt"
#     file_path = os.path.join(path, file_name)
#
#     # 检查文件是否存在
#     if not os.path.exists(file_path):
#         return None
#
#     # 读取文件
#     try:
#         with open(file_path, 'r', encoding="utf-8") as f:
#             lines = f.readlines()
#             for line in lines[2:]:  # 跳过前两行文件头
#                 parts = line.strip().split()
#                 if len(parts) >= 3:
#                     try:
#                         lon_file = float(parts[0])
#                         lat_file = float(parts[1])
#                         rain = float(parts[2])
#                         if abs(lon_file - float(lon)) < 1e-4 and abs(lat_file - float(lat)) < 1e-4:
#                             return rain
#                     except ValueError:
#                         continue  # 跳过无法转换为数值的行
#     except Exception as e:
#         print(f"读取文件失败：文件路径={file_path}, 错误信息={str(e)}")
#         return None
#
#
# def get_max_1h_rainfall_prev_day(date, lon, lat):
#     """
#     获取前一天最大小时降雨量
#     """
#     prev_date = date - timedelta(days=1)
#     max_rain = 0.0
#
#     for hour in range(24):
#         check_date = prev_date.replace(hour=hour)
#         rain = get_rainfall_data(check_date, lon, lat, time_interval=1, duration=hour)
#         if rain is not None and rain > max_rain:
#             max_rain = rain
#
#     return max_rain
#
#
# # def get_max_3h_rainfall_7days(date, lon, lat):
# #     """
# #     获取历史7天最大3小时降雨量
# #     """
# #     max_rain = 0.0
# #
# #     for day in range(1, 8):
# #         check_date = date - timedelta(days=day)
# #         for hour in range(0, 24, 1):
# #             rain = get_rainfall_data(check_date, lon, lat, time_interval=3, duration=hour)
# #             if rain is not None and rain > max_rain:
# #                 max_rain = rain
# #
# #     return max_rain
#
# def get_max_3h_rainfall_7days(date, lon, lat):
#     """
#     获取历史7天最大3小时降雨量
#     如果3小时数据不存在，则使用1小时数据进行叠加计算
#     """
#     max_rain = 0.0
#
#     for day in range(1, 8):
#         check_date = date - timedelta(days=day)
#         for hour in range(0, 24, 1):
#             # 尝试获取3小时数据
#             rain = get_rainfall_data(check_date, lon, lat, time_interval=3, duration=hour)
#
#             if rain is None:
#                 # 如果3小时数据不存在，则使用1小时数据进行叠加计算
#                 rain = 0.0
#                 for sub_hour in range(hour - 3, hour):
#                     rain += get_rainfall_data(check_date, lon, lat, time_interval=1, duration=sub_hour) or 0.0
#
#             if rain is not None and rain > max_rain:
#                 max_rain = rain
#
#     return max_rain
#
#
# def get_effective_rainfall_7days(date, lon, lat):
#     """
#     获取历史7天有效降雨量（例如：日降雨量大于1mm的天数有效雨量之和）
#     """
#     effective_rain = 0.0
#
#     for day in range(1, 8):
#         check_date = date - timedelta(days=day)
#         rain = get_rainfall_data(check_date, lon, lat, time_interval=24, duration=8)  # 假设0代表日降雨量
#         if rain is not None and rain > 1:
#             effective_rain += rain * 0.8 ** day
#
#     return effective_rain
#
#
# def get_total_rainfall_15days(date, lon, lat):
#     """
#     获取历史15天累计降雨量
#     """
#     total_rain = 0.0
#
#     for day in range(1, 16):
#         check_date = date - timedelta(days=day)
#         rain = get_rainfall_data(check_date, lon, lat, time_interval=24, duration=8)  # 假设0代表日降雨量
#         if rain is not None:
#             total_rain += rain
#
#     return total_rain
#
#
# if __name__ == '__main__':
#     input_file = r'2022-2025易发性样本集_频率比优化.csv'
#     disaster_file = r'2022-2025滑坡灾情点-297.xls'
#     output_dir = r'E:\GAT实验\GAT危险性评价'
#
#     # 确保输出目录存在
#     os.makedirs(output_dir, exist_ok=True)
#
#     # 生成并保存文件
#     generate_hazard_sample(input_file, disaster_file, output_dir)