import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 定义结构频率映射表 (从Table 3)
frequency_params = {
    'A': [29.821, 8.9930, 4.2677, 2.4824, 1.6214, 1.1415, 0.8470],
    'B': [2.2883, 0.70727, 0.34743, 0.20682, 0.13726, 0.09776, 0.07317],
    'C': [8.7427, 2.6800, 1.3028, 0.76995, 0.50840, 0.36074, 0.26923],
    'D': [18.330, 5.5668, 2.6721, 1.5659, 1.0280, 0.72635, 0.54038],
    'E': [13.672, 4.217, 2.050, 1.211, 0.799, 0.567, 0.423],
    'F': [6.345, 1.916, 0.960, 0.572, 0.378, 0.268, 0.201],
    'G': [1.629, 0.505, 0.249, 0.148, 0.098, 0.070, 0.052],
    'H': [22.961, 7.071, 3.410, 2.003, 1.317, 0.931, 0.693],
    'I': [11.381, 3.532, 1.725, 1.211, 0.676, 0.481, 0.359],
    'J': [5.227, 1.621, 0.796, 0.473, 0.314, 0.224, 0.167],
    'K': [1.333, 0.413, 0.204, 0.121, 0.081, 0.058, 0.043],
    'L': [19.357, 6.016, 2.922, 1.725, 1.137, 0.806, 0.601]
}

# 结构参数映射表 (从Table 2)
structure_params = {
    'A': {'D1': 0.8, 'M': 3000},
    'B': {'D1': 0.2, 'M': 3000},
    'C': {'D1': 0.4, 'M': 3000},
    'D': {'D1': 0.6, 'M': 3000},
    'E': {'D1': 0.6, 'M': 6000},
    'F': {'D1': 0.4, 'M': 6000},
    'G': {'D1': 0.2, 'M': 6000},
    'H': {'D1': 0.8, 'M': 6000},
    'I': {'D1': 0.6, 'M': 9000},
    'J': {'D1': 0.4, 'M': 9000},
    'K': {'D1': 0.2, 'M': 9000},
    'L': {'D1': 0.8, 'M': 9000}
}

def load_excel_data(file_path):
    """从Excel文件加载数据并转换为程序可用的格式"""
    print(f"正在加载Excel文件: {file_path}")
    
    # 读取Excel文件
    excel_file = pd.ExcelFile(file_path)
    file_content = []
    
    # 处理每个sheet
    for sheet_name in excel_file.sheet_names:
        print(f"处理工作表: {sheet_name}")
        
        try:
            # 尝试不同的读取方式
            # 方式1: 不使用header，直接读取所有数据
            df = pd.read_excel(file_path, sheet_name=sheet_name, header=None)
            
            # 检查数据框的形状和内容
            print(f"  - DataFrame形状: {df.shape}")
            print(f"  - 列名: {df.columns.tolist()}")
            
            # 转换为列表格式
            data = []
            for _, row in df.iterrows():
                # 跳过完全为空的行
                if row.isna().all():
                    continue
                    
                # 将行转换为列表，并处理NaN值
                row_data = []
                for val in row:
                    if pd.isna(val):
                        row_data.append(0.0)  # 将NaN替换为0
                    else:
                        row_data.append(val)
                data.append(row_data)
            
            print(f"  - 有效数据行数: {len(data)}")
            if len(data) > 0:
                print(f"  - 第一行数据前5个值: {data[0][:5]}")
            
            # 添加到file_content
            sheet_info = {
                'metadata': {
                    'sheet_name': sheet_name,
                    'sheet_index_num': excel_file.sheet_names.index(sheet_name) + 1
                },
                'data': data
            }
            file_content.append(sheet_info)
            
        except Exception as e:
            print(f"  - 读取工作表 {sheet_name} 时出错: {e}")
            continue
    
    print(f"成功加载 {len(file_content)} 个工作表")
    return file_content

def parse_sheet_data_with_frequency(file_content):
    """解析Excel数据并使用结构频率构建特征数据集"""
    features_list = []
    targets_list = []
    structure_info_list = []
    
    print("\n开始解析工作表数据...")
    
    # 处理每个sheet
    for sheet_info in file_content:
        sheet_name = sheet_info['metadata']['sheet_name']
        print(f"\n解析工作表: {sheet_name}")
        
        # 解析结构参数
        structure_code = None
        floor_num = None
        
        # 尝试不同的命名模式
        naming_patterns = [
            ('DZD1-', 5),  # DZD1-C1 格式
            ('DZD2-', 5),  # DZD2-B1 格式  
            ('DZD3-', 5),  # DZD3-A1 格式
        ]
        
        for pattern, length in naming_patterns:
            if pattern in sheet_name:
                parts = sheet_name.split(pattern)[1]
                if len(parts) >= length:
                    structure_code = parts[0]  # 获取A-L
                    # 提取数字部分
                    digits = ''.join(filter(str.isdigit, parts))
                    if digits:
                        floor_num = int(digits)
                    break
        
        print(f"  - 解析结果: 结构代码={structure_code}, 楼层数={floor_num}")
        
        if structure_code is None or floor_num is None:
            print(f"  - 警告: 无法解析工作表名称 {sheet_name}")
            continue
            
        if structure_code not in frequency_params:
            print(f"  - 警告: 未知的结构代码 {structure_code}")
            continue
        
        # 获取结构频率和参数
        if floor_num <= len(frequency_params[structure_code]):
            natural_frequency = frequency_params[structure_code][floor_num-1]  # 第一阶频率
        else:
            print(f"  - 警告: 楼层数 {floor_num} 超出范围")
            continue
            
        D1 = structure_params[structure_code]['D1']
        M = structure_params[structure_code]['M']
        
        # 获取数据
        data = sheet_info['data']
        if len(data) == 0:
            print(f"  - 警告: 工作表 {sheet_name} 没有数据")
            continue
        
        print(f"  - 找到 {len(data)} 行数据")
            
        # 处理数据 - 第一列是地震特征频率，其他列是加速度响应
        valid_rows = 0
        for row_idx, row in enumerate(data):
            if len(row) < 2:
                continue
                
            # 检查第一列是否为数值（地震特征频率）
            try:
                seismic_freq = float(row[0])
            except (ValueError, TypeError):
                continue
            
            # 计算频率比 - 这是关键特征！
            frequency_ratio = seismic_freq / natural_frequency if natural_frequency > 0 else 0
            
            # 创建特征向量 - 使用频率相关的特征
            features = [
                seismic_freq,           # 地震特征频率
                natural_frequency,      # 结构第一阶频率
                frequency_ratio,        # 频率比 (地震频率/结构频率)
                D1,                     # 层间刚度参数
                M,                      # 楼层质量
                floor_num,              # 总楼层数
                np.log1p(natural_frequency),  # 频率的对数变换
                frequency_ratio**2,     # 频率比的平方
                1/frequency_ratio if frequency_ratio > 0 else 0,  # 频率比的倒数
            ]
            
            # 对于每个加速度响应值创建一个样本
            for i in range(1, min(len(row), floor_num + 1)):  # 确保不超出楼层数
                try:
                    acceleration = float(row[i])
                except (ValueError, TypeError):
                    continue
                
                # 添加楼层位置特征
                features_with_floor = features + [
                    i,                    # 楼层位置
                    i/floor_num,          # 相对楼层位置
                    (i-1)/(floor_num-1) if floor_num > 1 else 0  # 标准化楼层位置
                ]
                features_list.append(features_with_floor)
                targets_list.append(acceleration)
                structure_info_list.append({
                    'structure': structure_code,
                    'floors': floor_num,
                    'seismic_freq': seismic_freq,
                    'natural_freq': natural_frequency,
                    'sheet': sheet_name
                })
                valid_rows += 1
        
        print(f"  - 从工作表 {sheet_name} 提取了 {valid_rows} 个有效数据点")
    
    print(f"\n数据解析完成:")
    print(f"- 总特征样本数: {len(features_list)}")
    print(f"- 总目标样本数: {len(targets_list)}")
    if structure_info_list:
        print(f"- 涉及的工作表: {set(info['sheet'] for info in structure_info_list)}")
    else:
        print("- 没有成功解析任何数据")
    
    return np.array(features_list), np.array(targets_list), structure_info_list

def create_sample_data():
    """创建示例数据用于测试"""
    print("创建示例数据用于测试...")
    
    features_list = []
    targets_list = []
    structure_info_list = []
    
    # 创建一些示例数据
    sample_structures = ['A', 'B', 'C', 'D']
    
    for structure in sample_structures:
        for floors in range(1, 4):  # 1-3层
            if floors <= len(frequency_params[structure]):
                natural_freq = frequency_params[structure][floors-1]
                D1 = structure_params[structure]['D1']
                M = structure_params[structure]['M']
                
                # 创建一些地震频率
                for seismic_freq in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
                    freq_ratio = seismic_freq / natural_freq
                    
                    # 为每个楼层创建加速度数据
                    for floor_pos in range(1, floors + 1):
                        # 模拟加速度响应
                        base_acc = np.exp(-abs(freq_ratio-1)) * (1 + 0.2 * np.random.random())
                        acceleration = base_acc * (1 + 0.1 * (floor_pos - 1))
                        
                        features = [
                            seismic_freq,
                            natural_freq,
                            freq_ratio,
                            D1,
                            M,
                            floors,
                            np.log1p(natural_freq),
                            freq_ratio**2,
                            1/freq_ratio if freq_ratio > 0 else 0,
                            floor_pos,
                            floor_pos/floors,
                            (floor_pos-1)/(floors-1) if floors > 1 else 0
                        ]
                        
                        features_list.append(features)
                        targets_list.append(acceleration)
                        structure_info_list.append({
                            'structure': structure,
                            'floors': floors,
                            'seismic_freq': seismic_freq,
                            'natural_freq': natural_freq,
                            'sheet': f'SAMPLE-{structure}{floors}'
                        })
    
    print(f"创建的示例数据: {len(features_list)} 个样本")
    return np.array(features_list), np.array(targets_list), structure_info_list

def build_frequency_based_models(X, y, structure_info):
    """构建基于频率的随机森林和XGBoost模型"""
    
    # 特征名称
    feature_names = [
        'Seismic_Freq', 'Natural_Freq', 'Freq_Ratio', 'D1_Stiffness', 'Mass',
        'Total_Floors', 'Log_Natural_Freq', 'Freq_Ratio_Squared', 'Inv_Freq_Ratio',
        'Floor_Position', 'Relative_Floor', 'Normalized_Floor'
    ]
    
    print(f"数据集形状: X={X.shape}, y={y.shape}")
    print(f"特征数量: {len(feature_names)}")
    
    # 划分训练测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 标准化特征
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 初始化模型
    rf_model = RandomForestRegressor(
        n_estimators=100,  # 减少树的数量以加快训练
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    xgb_model = XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    
    # 训练模型
    print("训练随机森林模型...")
    rf_model.fit(X_train_scaled, y_train)
    
    print("训练XGBoost模型...")
    xgb_model.fit(X_train_scaled, y_train)
    
    # 预测
    rf_pred = rf_model.predict(X_test_scaled)
    xgb_pred = xgb_model.predict(X_test_scaled)
    
    # 评估模型
    def evaluate_model(y_true, y_pred, model_name):
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        print(f"\n{model_name} 模型评估:")
        print(f"均方误差 (MSE): {mse:.4f}")
        print(f"平均绝对误差 (MAE): {mae:.4f}")
        print(f"均方根误差 (RMSE): {rmse:.4f}")
        print(f"决定系数 (R²): {r2:.4f}")
        
        return mse, mae, rmse, r2
    
    rf_metrics = evaluate_model(y_test, rf_pred, "随机森林")
    xgb_metrics = evaluate_model(y_test, xgb_pred, "XGBoost")
    
    # 特征重要性
    print("\n特征重要性分析:")
    rf_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    xgb_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': xgb_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n随机森林特征重要性:")
    print(rf_importance)
    
    print("\nXGBoost特征重要性:")
    print(xgb_importance)
    
    # 可视化结果
    plt.figure(figsize=(15, 10))
    
    # 1. 预测 vs 真实值
    plt.subplot(2, 3, 1)
    plt.scatter(y_test, rf_pred, alpha=0.6, label='随机森林', s=20)
    plt.scatter(y_test, xgb_pred, alpha=0.6, label='XGBoost', s=20)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
    plt.xlabel('真实加速度')
    plt.ylabel('预测加速度')
    plt.title('预测值 vs 真实值')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. 特征重要性 - 随机森林
    plt.subplot(2, 3, 2)
    sns.barplot(data=rf_importance.head(8), x='importance', y='feature')
    plt.title('随机森林特征重要性 (Top 8)')
    
    # 3. 特征重要性 - XGBoost
    plt.subplot(2, 3, 3)
    sns.barplot(data=xgb_importance.head(8), x='importance', y='feature')
    plt.title('XGBoost特征重要性 (Top 8)')
    
    # 4. 模型性能比较
    plt.subplot(2, 3, 4)
    models = ['随机森林', 'XGBoost']
    rmse_values = [rf_metrics[2], xgb_metrics[2]]
    r2_values = [rf_metrics[3], xgb_metrics[3]]
    
    x = np.arange(len(models))
    width = 0.35
    
    plt.bar(x - width/2, rmse_values, width, label='RMSE', alpha=0.7)
    plt.bar(x + width/2, r2_values, width, label='R²', alpha=0.7)
    plt.xlabel('模型')
    plt.ylabel('分数')
    plt.title('模型性能比较')
    plt.xticks(x, models)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. 频率比对加速度的影响
    plt.subplot(2, 3, 5)
    freq_ratio_test = X_test[:, 2]  # 频率比
    plt.scatter(freq_ratio_test, y_test, alpha=0.6, c=rf_pred, cmap='viridis', s=20)
    plt.colorbar(label='预测加速度')
    plt.xlabel('频率比 (地震频率/结构频率)')
    plt.ylabel('真实加速度')
    plt.title('频率比对加速度的影响')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return {
        'rf_model': rf_model,
        'xgb_model': xgb_model,
        'scaler': scaler,
        'feature_names': feature_names,
        'rf_importance': rf_importance,
        'xgb_importance': xgb_importance,
        'test_metrics': {
            'rf': rf_metrics,
            'xgb': xgb_metrics
        }
    }

def predict_with_frequency_model(model_results, seismic_freq, structure_code, total_floors, floor_position):
    """使用频率模型预测新数据"""
    
    if structure_code not in frequency_params or total_floors > len(frequency_params[structure_code]):
        print(f"错误: 结构{structure_code}的{total_floors}层数据不存在")
        return None, None
    
    # 获取结构频率和参数
    natural_frequency = frequency_params[structure_code][total_floors-1]
    D1 = structure_params[structure_code]['D1']
    M = structure_params[structure_code]['M']
    
    # 计算特征
    frequency_ratio = seismic_freq / natural_frequency
    relative_floor = floor_position / total_floors
    normalized_floor = (floor_position-1)/(total_floors-1) if total_floors > 1 else 0
    
    features = np.array([[
        seismic_freq,           # 地震特征频率
        natural_frequency,      # 结构第一阶频率
        frequency_ratio,        # 频率比
        D1,                     # 层间刚度
        M,                      # 质量
        total_floors,           # 总楼层数
        np.log1p(natural_frequency),  # 频率对数
        frequency_ratio**2,     # 频率比平方
        1/frequency_ratio if frequency_ratio > 0 else 0,  # 频率比倒数
        floor_position,         # 楼层位置
        relative_floor,         # 相对楼层位置
        normalized_floor        # 标准化楼层位置
    ]])
    
    features_scaled = model_results['scaler'].transform(features)
    
    rf_pred = model_results['rf_model'].predict(features_scaled)[0]
    xgb_pred = model_results['xgb_model'].predict(features_scaled)[0]
    
    print(f"\n预测结果:")
    print(f"结构: {structure_code}, 楼层: {total_floors}层, 位置: {floor_position}层")
    print(f"地震频率: {seismic_freq:.3f} Hz, 结构频率: {natural_frequency:.3f} Hz")
    print(f"频率比: {frequency_ratio:.3f}")
    print(f"随机森林预测加速度: {rf_pred:.4f}")
    print(f"XGBoost预测加速度: {xgb_pred:.4f}")
    print(f"平均预测加速度: {(rf_pred + xgb_pred)/2:.4f}")
    
    # 共振风险评估
    if 0.8 <= frequency_ratio <= 1.2:
        print("⚠️  警告: 接近共振区域! 结构响应可能显著放大")
    elif frequency_ratio < 0.5:
        print("✅ 安全: 远低于共振频率，结构响应较小")
    elif frequency_ratio > 2.0:
        print("✅ 安全: 远高于共振频率，结构响应较小")
    
    return rf_pred, xgb_pred

# 主程序
if __name__ == "__main__":
    print("基于结构频率的地震响应预测模型")
    print("="*50)
    
    # 加载Excel文件 - 请将路径替换为您的实际文件路径
    excel_file_path = "ACCXT_Data.xlsx"  # 修改为您的实际路径
    
    try:
        # 加载Excel数据
        file_content = load_excel_data(excel_file_path)
        
        # 解析数据（使用频率特征）
        X, y, structure_info = parse_sheet_data_with_frequency(file_content)
        
        if len(X) == 0:
            print("\n警告: 没有从Excel文件成功解析到数据!")
            print("可能的原因:")
            print("1. 工作表名称格式不匹配")
            print("2. 数据格式不正确")
            print("3. 文件路径错误")
            print("\n将使用示例数据进行演示...")
            
            # 使用示例数据
            X, y, structure_info = create_sample_data()
        
        print(f"\n最终数据集信息:")
        print(f"- 总样本数: {X.shape[0]}")
        print(f"- 特征数量: {X.shape[1]}")
        if len(structure_info) > 0:
            print(f"- 结构类型数: {len(set(info['structure'] for info in structure_info))}")
            print(f"- 楼层范围: {min(info['floors'] for info in structure_info)}-{max(info['floors'] for info in structure_info)}层")
            print(f"- 地震频率范围: {X[:,0].min():.3f}-{X[:,0].max():.3f} Hz")
            print(f"- 结构频率范围: {X[:,1].min():.3f}-{X[:,1].max():.3f} Hz")
            print(f"- 频率比范围: {X[:,2].min():.3f}-{X[:,2].max():.3f}")
            print(f"- 加速度范围: {y.min():.3f}-{y.max():.3f} m/s²")
        
        # 构建和评估基于频率的模型
        model_results = build_frequency_based_models(X, y, structure_info)
        
        # 示例预测 - 展示不同频率比情况
        print("\n" + "="*50)
        print("示例预测")
        print("="*50)
        
        examples = [
            (0.15, 'C', 7, 4),
            (0.25, 'A', 5, 3),
            (0.35, 'B', 3, 2),
        ]
        
        for example in examples:
            predict_with_frequency_model(model_results, *example)
            print("-" * 40)
        
    except FileNotFoundError:
        print(f"错误: 找不到文件 {excel_file_path}")
        print("请检查文件路径是否正确")
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()
