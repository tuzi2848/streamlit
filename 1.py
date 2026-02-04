import streamlit as st
import pandas as pd
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier

# --- 页面设置 ---
st.set_page_config(page_title="简易预测模型", layout="wide")

st.write("""
# 🌸 鸢尾花品种预测应用
这个应用通过用户输入的参数，利用 **随机森林 (Random Forest)** 算法预测花的种类。
""")

# --- 侧边栏：获取用户输入 ---
st.sidebar.header('输入植物特征参数')

def user_input_features():
    sepal_length = st.sidebar.slider('花萼长度 (Sepal length)', 4.3, 7.9, 5.4)
    sepal_width = st.sidebar.slider('花萼宽度 (Sepal width)', 2.0, 4.4, 3.4)
    petal_length = st.sidebar.slider('花瓣长度 (Petal length)', 1.0, 6.9, 1.3)
    petal_width = st.sidebar.slider('花瓣宽度 (Petal width)', 0.1, 2.5, 0.2)
    data = {
        'sepal_length': sepal_length,
        'sepal_width': sepal_width,
        'petal_length': petal_length,
        'petal_width': petal_width
    }
    features = pd.DataFrame(data, index=[0])
    return features

df = user_input_features()

# --- 展示用户输入的参数 ---
st.subheader('您输入的参数：')
st.write(df)

# --- 模型逻辑 ---
iris = datasets.load_iris()
X = iris.data
Y = iris.target

clf = RandomForestClassifier()
clf.fit(X, Y)

prediction = clf.predict(df)
prediction_proba = clf.predict_proba(df)

# --- 展示预测结果 ---
st.subheader('预测结果')
st.markdown(f"预测该品种为: **{iris.target_names[prediction][0]}**")

st.subheader('预测概率 (%)')
proba_df = pd.DataFrame(prediction_proba, columns=iris.target_names)
st.write(proba_df)