import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 数据预处理与模型训练（完整流程）
diabetes_df = pd.read_csv('diabetes.csv', encoding='utf-8')
cols_to_process = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols_to_process:
    median_val = diabetes_df[col].median()
    diabetes_df[col] = diabetes_df[col].replace(0, median_val)
diabetes_df.dropna(inplace=True)

features = diabetes_df[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']]
output = diabetes_df['Outcome']

x_train, x_test, y_train, y_test = train_test_split(
    features, output, train_size=0.8, random_state=42, stratify=output
)

rfc = RandomForestClassifier(n_estimators=100, random_state=42)
rfc.fit(x_train, y_train)

# 保存模型（序列化）
with open('diabetes_rfc_model.pkl', 'wb') as f:
    pickle.dump(rfc, f)

# 保存特征列名称（用于Web应用中数据格式匹配）
feature_names = features.columns.tolist()
with open('diabetes_feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)

print("模型保存成功！")
print(f"保存文件：diabetes_rfc_model.pkl（模型）、diabetes_feature_names.pkl（特征名称）")