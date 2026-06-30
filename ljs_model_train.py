import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# 读取预处理后的数据集（或直接加载预处理步骤）
diabetes_df = pd.read_csv('diabetes.csv', encoding='utf-8')

# 重复预处理步骤（确保数据一致性）
cols_to_process = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols_to_process:
    median_val = diabetes_df[col].median()
    diabetes_df[col] = diabetes_df[col].replace(0, median_val)
diabetes_df.dropna(inplace=True)

# 定义特征和目标变量
features = diabetes_df[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']]
output = diabetes_df['Outcome']

# 划分训练集（80%）和测试集（20%）
x_train, x_test, y_train, y_test = train_test_split(
    features, output, train_size=0.8, random_state=42, stratify=output
)

# 构建随机森林分类器
rfc = RandomForestClassifier(n_estimators=100, random_state=42)

# 训练模型
rfc.fit(x_train, y_train)

# 测试模型
y_pred = rfc.predict(x_test)

# 计算准确率并输出评估报告
accuracy = accuracy_score(y_test, y_pred)
print(f"模型测试准确率：{accuracy:.4f}")
print("\n模型分类报告：")
print(classification_report(y_test, y_pred))

# 输出训练集和测试集大小
print(f"\n训练集样本数：{x_train.shape[0]}")
print(f"测试集样本数：{x_test.shape[0]}")