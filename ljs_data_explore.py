import pandas as pd

# 设置输出格式，避免中文对齐问题
pd.set_option('display.unicode.east_asian_width', True)

# 读取数据集（指定编码为utf-8）
diabetes_df = pd.read_csv('diabetes.csv', encoding='utf-8')

# 输出数据集前5行
print("数据集前5行：")
print(diabetes_df.head())

# 文本类型变量描述（本数据集无纯文本特征，仅作格式预留）
categorical_columns = []
if categorical_columns:
    for col in categorical_columns:
        print(f"\n{col}描述：")
        print(f"样本数：{diabetes_df[col].count()}")
        print(f"众数：{diabetes_df[col].mode().iloc[0]}")
        print(f"缺失值数：{diabetes_df[col].isnull().sum()}")

# 数值类型变量描述
numerical_columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                     'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
for col in numerical_columns:
    print(f"\n{col}描述：")
    print(f"样本数：{diabetes_df[col].count()}")
    print(f"缺失值数：{diabetes_df[col].isnull().sum()}")
    print(f"最大值：{diabetes_df[col].max()}")
    print(f"最小值：{diabetes_df[col].min()}")
    print(f"平均数：{diabetes_df[col].mean():.2f}")
    print(f"中位数：{diabetes_df[col].median()}")
    print(f"标准差：{diabetes_df[col].std():.2f}")
    print(f"极差：{diabetes_df[col].max() - diabetes_df[col].min()}")