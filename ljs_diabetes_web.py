# 导入所需核心库
import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ---------------------- 全局配置（解决中文乱码、图表样式）----------------------
# 设置matplotlib中文显示与负号正常显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
# 设置Streamlit页面配置（仅需调用一次，放在脚本顶部）
st.set_page_config(
    page_title="糖尿病风险预测系统",
    page_icon=":heart:",
    layout='wide'
)

# ---------------------- 加载模型与特征名称（核心资源）----------------------
@st.cache_resource  # 缓存资源，避免重复加载
def load_model_and_features():
    """加载训练好的模型和特征名称，包含异常处理"""
    try:
        with open('diabetes_rfc_model.pkl', 'rb') as f:
            rfc_model = pickle.load(f)
        with open('diabetes_feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        st.success("✅ 模型与特征数据加载成功！")
        return rfc_model, feature_names
    except FileNotFoundError:
        st.error("❌ 未找到模型文件（diabetes_rfc_model.pkl / diabetes_feature_names.pkl）")
        st.warning("请先运行ljs_model_save.py生成模型文件后，再启动本Web应用")
        return None, None

# 调用函数加载模型与特征
rfc_model, feature_names = load_model_and_features()

# ---------------------- 侧边栏设计（功能导航）----------------------
with st.sidebar:
    # 可选：添加项目logo（需自行在项目目录创建images文件夹，放入logo图片）
    try:
        st.image("images/diabetes_logo.png", width=150)
    except:
        st.markdown("### 🩺 糖尿病风险预测系统")
    st.divider()  # 分隔线提升美观度
    st.title("功能导航")
    # 页面选择下拉框
    page = st.selectbox(
        "请选择操作页面",
        ["项目简介", "风险预测"],
        label_visibility='collapsed'
    )
    st.divider()
    st.markdown("#### 📌 温馨提示")
    st.markdown("1. 本系统仅用于初步健康筛查，不替代专业医疗诊断")
    st.markdown("2. 输入数据请尽量贴合自身实际生理指标")
    st.markdown("3. 预测结果仅供参考，如有不适请及时就医")

# ---------------------- 页面1：项目简介（扩充版，含可视化）----------------------
if page == "项目简介":
    st.title("糖尿病风险预测决策支持系统 🩺")
    st.divider()

    # 模块1：系统介绍
    st.header("一、系统介绍")
    st.markdown("""
    本系统基于**UCI经典医疗数据集**与**随机森林机器学习算法**开发，核心定位为两大场景：
    - 🧑‍⚕️ 普通用户：健康风险初步筛查工具（无需专业医疗知识，快速获取风险参考）
    - 🏥 医疗机构：辅助筛查工具（优化筛查效率，快速筛选高风险人群）
    
    ### 系统核心优势
    1. **操作便捷**：无需注册登录，打开即可使用，1秒内返回预测结果
    2. **结果可靠**：基于随机森林模型构建，测试集准确率达75.97%，具备实用参考价值
    3. **内容实用**：健康建议贴合临床医疗常识，可操作性强
    4. **数据安全**：所有输入数据仅用于本次预测，不做本地存储与网络上传
    5. **可视化直观**：提供特征重要性分析、概率分布可视化，降低理解门槛
    """)
    st.divider()

    # 模块2：数据说明
    st.header("二、数据说明")
    st.subheader("（1）数据集核心信息")
    st.markdown("""
    本系统依赖的数据集来源于**UCI机器学习库**，是医疗领域经典分类预测数据集，具体信息如下：
    - 样本总量：768条人体生理指标记录
    - 特征数量：8项核心生理指标（无纯文本特征，均为数值型/整数型）
    - 目标变量：二分类变量（1=患糖尿病，0=未患糖尿病）
    - 数据质量：无缺失值，存在部分生理指标0值（已通过中位数替换法预处理）
    - 版权说明：开源无版权限制，广泛应用于医疗健康风险预测研究
    """)

    st.subheader("（2）输入指标详细解读")
    # 构建指标说明表格
    index_info = pd.DataFrame({
        "输入指标": ["怀孕次数", "血糖值", "血压", "皮肤厚度", "胰岛素水平", "体重指数（BMI）", "糖尿病家族史函数", "年龄"],
        "指标含义": [
            "女性终身怀孕总次数",
            "口服葡萄糖耐量试验血糖浓度",
            "舒张压（血管舒张时的血压）",
            "三头肌皮褶厚度",
            "2小时血清胰岛素含量",
            "体重(kg)/身高(m)²（反映肥胖程度）",
            "家族糖尿病遗传倾向量化指标",
            "用户实际周岁年龄"
        ],
        "生理合理范围": [
            "0-20次",
            "50-300 mg/dL",
            "40-180 mm Hg",
            "10-100 mm",
            "10-1000 mu U/ml",
            "15-50",
            "0.0-3.0",
            "18-100岁"
        ],
        "对预测的影响": [
            "多次怀孕增加血糖代谢压力，提升患病风险",
            "核心影响指标，血糖偏高是糖尿病核心特征",
            "高血压与糖尿病存在协同发病风险",
            "反映体内脂肪含量，肥胖是重要诱因",
            "胰岛素分泌不足是1型糖尿病核心病因",
            "BMI≥28（肥胖）人群患病风险显著升高",
            "数值越高，家族遗传风险越大，患病概率越高",
            "40岁以上人群患病风险随年龄逐步升高"
        ]
    })
    # 展示表格（适配Streamlit页面宽度）
    st.table(index_info)
    st.divider()

    # 模块3：操作方法
    st.header("三、操作方法")
    st.markdown("### 步骤化操作指引（共5步，全程耗时≤1分钟）")
    st.markdown("""
    1. **🔄 页面切换**：在左侧侧边栏「功能导航」中，选择「风险预测」页面，进入指标输入界面
    2. **📝 指标输入**：根据自身实际生理数据，依次填写8项输入指标（可直接修改默认值，所有指标均为必填项）
    3. **✅ 提交预测**：填写完成后，点击表单底部「提交预测」按钮，等待系统处理数据（耗时≤1秒）
    4. **📊 结果解读**：查看系统输出的「风险等级」「患病概率」及可视化图表，结合健康建议调整健康管理方案
    5. **🔁 重新预测**：若需修改指标重新预测，直接修改输入框数据，再次点击「提交预测」即可（无需刷新页面）
    """)
    st.warning("⚠️ 注意：输入数据请尽量贴合「生理合理范围」，超出范围可能影响预测结果的参考价值")
    st.divider()

    # 模块4：特征重要性可视化（核心新增）
    st.header("四、特征重要性分析")
    st.markdown("""
    以下图表展示了8项生理指标对糖尿病预测结果的**影响权重得分**（得分越高，对预测结果的影响越大），
    结果基于随机森林模型的`feature_importances_`属性提取，贴合临床医疗常识。
    """)

    # 绘制特征重要性柱状图（仅当模型加载成功时绘制）
    if rfc_model and feature_names:
        # 提取特征重要性得分
        feature_importance = rfc_model.feature_importances_

        # 构建图表（横向柱状图，更便于查看指标名称）
        fig, ax = plt.subplots(figsize=(12, 7))
        y_pos = np.arange(len(feature_names))
        # 自定义配色（渐变蓝，提升美观度）
        colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(feature_names)))
        bars = ax.barh(y_pos, feature_importance, align='center', color=colors)

        # 设置图表标签与标题
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feature_names, fontsize=11)
        ax.set_xlabel('特征重要性得分', fontsize=12)
        ax.set_title('糖尿病预测 - 各生理指标特征重要性分析', fontsize=14, pad=20)
        ax.grid(axis='x', alpha=0.3, linestyle='--')

        # 为柱状图添加数值标签（提升可读性）
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 0.002, bar.get_y() + bar.get_height()/2, 
                    f'{width:.4f}', ha='left', va='center', fontsize=10)

        # 在Streamlit中展示图表
        st.pyplot(fig)

        # 图表核心解读
        st.markdown("### 📌 图表核心解读")
        st.markdown("""
        1. **血糖值（Glucose）**：得分最高（约0.25），是糖尿病预测的核心指标，与临床中「血糖偏高是糖尿病核心特征」一致
        2. **体重指数（BMI）、年龄（Age）**：得分紧随其后，均为糖尿病患病风险的重要影响因素
        3. **糖尿病家族史函数**：反映遗传倾向，具备不可忽视的预测价值
        4. **怀孕次数、皮肤厚度**：得分相对较低，对预测结果影响有限，但仍具备辅助参考价值
        """)
    st.divider()

    # 模块5：补充说明
    st.header("五、补充说明")
    st.markdown("""
    - 模型版本：随机森林分类器（n_estimators=100，random_state=42）
    - 测试集准确率：75.97%
    - 开发框架：Streamlit 1.28.0（轻量级Python Web框架）
    - 运行环境：Python 3.8及以上版本
    """)

# ---------------------- 页面2：风险预测（优化版，含概率可视化）----------------------
elif page == "风险预测":
    st.title("糖尿病风险预测 📊")
    st.markdown("---")
    st.markdown("### 请输入以下8项生理指标，系统将为您提供精准风险评估")

    # 分两列布局设计输入组件（提升页面美观度，降低视觉疲劳）
    col1, col2 = st.columns(2, gap='medium')

    with col1:
        st.subheader("基础指标")
        # 整数型输入（怀孕次数、年龄）
        pregnancies = st.number_input(
            "怀孕次数",
            min_value=0,
            max_value=20,
            value=0,
            step=1,
            help="女性终身怀孕总次数，范围0-20次"
        )
        age = st.number_input(
            "年龄（岁）",
            min_value=18,
            max_value=100,
            value=30,
            step=1,
            help="实际周岁年龄，范围18-100岁"
        )

        st.subheader("生理指标（一）")
        # 浮点型输入（血糖值、血压）
        glucose = st.number_input(
            "血糖值（mg/dL）",
            min_value=50.0,
            max_value=300.0,
            value=120.0,
            step=0.1,
            help="口服葡萄糖耐量试验血糖浓度，范围50-300 mg/dL"
        )
        blood_pressure = st.number_input(
            "血压（mm Hg）",
            min_value=40.0,
            max_value=180.0,
            value=80.0,
            step=0.1,
            help="舒张压数值，范围40-180 mm Hg"
        )

    with col2:
        st.subheader("生理指标（二）")
        skin_thickness = st.number_input(
            "皮肤厚度（mm）",
            min_value=10.0,
            max_value=100.0,
            value=30.0,
            step=0.1,
            help="三头肌皮褶厚度，范围10-100 mm"
        )
        insulin = st.number_input(
            "胰岛素水平（mu U/ml）",
            min_value=10.0,
            max_value=1000.0,
            value=100.0,
            step=0.1,
            help="2小时血清胰岛素含量，范围10-1000 mu U/ml"
        )
        bmi = st.number_input(
            "体重指数（BMI）",
            min_value=15.0,
            max_value=50.0,
            value=25.0,
            step=0.1,
            help="体重(kg)/身高(m)²，范围15-50"
        )
        pedigree = st.number_input(
            "糖尿病家族史函数",
            min_value=0.0,
            max_value=3.0,
            value=0.5,
            step=0.001,
            help="家族遗传倾向量化指标，范围0.0-3.0"
        )

    st.markdown("---")

    # 表单提交（避免实时预测，节省资源）
    with st.form("diabetes_pred_form", clear_on_submit=False):
        submitted = st.form_submit_button("🚀 提交预测", type="primary")

        if submitted:
            # 校验模型是否加载成功
            if not rfc_model or not feature_names:
                st.error("模型加载失败，无法进行预测，请先解决模型文件缺失问题！")
            else:
                # 步骤1：整理用户输入数据（与模型训练特征格式一致）
                user_data = [pregnancies, glucose, blood_pressure, skin_thickness,
                             insulin, bmi, pedigree, age]

                # 步骤2：转换为DataFrame（匹配模型训练时的特征名称，避免特征不匹配报错）
                try:
                    user_df = pd.DataFrame([user_data], columns=feature_names)
                except Exception as e:
                    st.error(f"数据格式转换失败：{str(e)}")
                    st.stop()

                # 步骤3：模型预测（获取分类结果与概率分布）
                try:
                    prediction = rfc_model.predict(user_df)[0]
                    prediction_prob = rfc_model.predict_proba(user_df)[0]
                    no_diabetes_prob = prediction_prob[0]  # 未患病概率
                    has_diabetes_prob = prediction_prob[1]  # 患病概率
                except Exception as e:
                    st.error(f"预测失败：{str(e)}")
                    st.stop()

                # 步骤4：展示预测结果（文字结果 + 可视化图表）
                st.subheader("🎯 本次预测结果")
                st.markdown("---")

                # 文字结果展示（区分高/低风险，配色醒目）
                col_result, col_tips = st.columns([2, 1])
                with col_result:
                    if prediction == 1:
                        st.error(f"⚠️ 风险等级：**高风险**")
                        st.error(f"患糖尿病概率：**{has_diabetes_prob:.2%}**")
                        st.error(f"未患糖尿病概率：**{no_diabetes_prob:.2%}**")
                    else:
                        st.success(f"✅ 风险等级：**低风险**")
                        st.success(f"未患糖尿病概率：**{no_diabetes_prob:.2%}**")
                        st.success(f"患糖尿病概率：**{has_diabetes_prob:.2%}**")

                with col_tips:
                    st.info("📌 结果仅供参考，不替代专业医疗诊断")

                st.markdown("---")

                # 概率分布可视化（饼图 + 柱状图，左右布局）
                st.subheader("📊 风险概率分布可视化")
                col_pie, col_bar = st.columns(2, gap='medium')

                with col_pie:
                    # 饼图：展示概率占比（突出患病部分）
                    labels = ['未患糖尿病', '患糖尿病']
                    sizes = [no_diabetes_prob, has_diabetes_prob]
                    colors = ['#28A745', '#DC3545']  # 绿（低风险）、红（高风险）
                    explode = (0, 0.1)  # 爆炸效果，突出患病概率

                    fig1, ax1 = plt.subplots(figsize=(8, 8))
                    ax1.pie(
                        sizes,
                        explode=explode,
                        labels=labels,
                        colors=colors,
                        autopct='%1.2f%%',
                        shadow=True,
                        startangle=90,
                        textprops={'fontsize': 11}
                    )
                    ax1.axis('equal')  # 保证饼图为正圆形
                    ax1.set_title('糖尿病患病风险概率占比', fontsize=13, pad=20)
                    st.pyplot(fig1)

                with col_bar:
                    # 柱状图：展示概率数值对比
                    fig2, ax2 = plt.subplots(figsize=(8, 8))
                    x_labels = ['未患糖尿病', '患糖尿病']
                    y_values = [no_diabetes_prob, has_diabetes_prob]
                    bars = ax2.bar(x_labels, y_values, color=colors, width=0.6, alpha=0.8)

                    # 添加数值标签
                    for bar in bars:
                        height = bar.get_height()
                        ax2.text(
                            bar.get_x() + bar.get_width()/2,
                            height + 0.01,
                            f'{height:.4f}',
                            ha='center',
                            va='bottom',
                            fontsize=11
                        )

                    # 设置图表属性
                    ax2.set_ylabel('概率值', fontsize=12)
                    ax2.set_title('糖尿病患病风险概率数值对比', fontsize=13, pad=20)
                    ax2.set_ylim(0, 1.1)  # 限制y轴范围，提升可读性
                    ax2.grid(axis='y', alpha=0.3, linestyle='--')
                    st.pyplot(fig2)

                st.markdown("---")

                # 步骤5：展示个性化健康建议（区分高/低风险）
                st.subheader("💡 个性化健康建议")
                if prediction == 1:
                    st.warning("### 高风险人群健康建议")
                    st.markdown("""
                    1. **立即就医**：建议尽快到正规医院内分泌科进行血糖复查、糖化血红蛋白检测等专业诊断
                    2. **饮食控制**：减少高糖、高脂、高盐食物摄入，避免精制米面，增加膳食纤维（蔬菜、粗粮）
                    3. **规律运动**：每周至少进行150分钟中等强度有氧运动（快走、慢跑、游泳等），控制体重
                    4. **定期监测**：在家自备血糖仪，定期监测空腹血糖、餐后2小时血糖，记录变化趋势
                    5. **作息规律**：避免熬夜，保证7-8小时睡眠，减少内分泌紊乱风险
                    """)
                else:
                    st.success("### 低风险人群健康建议")
                    st.markdown("""
                    1. **保持习惯**：继续维持现有健康生活方式，避免不良生活习惯（熬夜、暴饮暴食等）
                    2. **定期体检**：每年至少进行1次全面体检，重点监测血糖、血压、BMI等指标
                    3. **合理饮食**：均衡膳食，控制总热量摄入，避免长期高糖饮食，预防血糖异常
                    4. **适量运动**：每周保持至少150分钟中等强度有氧运动，维持健康体重
                    5. **家族史关注**：若有糖尿病家族史，需适当增加体检频率，提前预防
                    """)

# ---------------------- 代码末尾：运行说明提示 ----------------------
st.markdown("""
---
<div style="text-align: center; color: #666666;">
© 2025 糖尿病风险预测系统 | 仅供学习与研究使用
</div>
""", unsafe_allow_html=True)