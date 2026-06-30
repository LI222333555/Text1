import pandas as pd

# 读取数据集
diabetes_df = pd.read_csv('diabetes.csv', encoding='utf-8')

# 查看预处理前数据基本信息
print("预处理前 - 数据集基本信息：")
print(diabetes_df.info())
print("\n预处理前 - 数值特征统计（前5个特征）：")
print(diabetes_df[['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']].describe())

# 处理不合理的0值（生理指标不可能为0，替换为中位数）
cols_to_process = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols_to_process:
    median_val = diabetes_df[col].median()
    diabetes_df[col] = diabetes_df[col].replace(0, median_val)

# 删除处理后仍可能存在的无效行（若有）
diabetes_df.dropna(inplace=True)

# 定义特征变量和目标变量（Outcome为1表示患糖尿病，0表示未患）
features = diabetes_df[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']]
output = diabetes_df['Outcome']

# 输出预处理后的数据
print("\n预处理后 - 数据集形状：", diabetes_df.shape)
print("\n预处理后 - 前5行数据：")
print(diabetes_df.head())
print("\n预处理后 - 数值特征统计（前5个特征）：")
print(diabetes_df[cols_to_process].describe())