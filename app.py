
import streamlit as st
import random
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="百家樂 Top-N 預測助手", layout="wide")

# 初始化 session state
if "history" not in st.session_state:
    st.session_state.history = []
if "model" not in st.session_state:
    st.session_state.model = RandomForestClassifier(n_estimators=50, random_state=42)

choices = ["莊", "閒", "和"]
encode_map = {"莊": 0, "閒": 1, "和": 2}

def train_and_predict(history):
    if len(history) < 5:
        return None
    X = [[encode_map[c]] for c in history[:-1]]
    y = [encode_map[c] for c in history[1:]]
    model = st.session_state.model
    model.fit(X, y)
    probs = model.predict_proba([[encode_map[history[-1]]]])[0]
    return dict(zip(choices, probs))

st.title("🎲 百家樂 Top-N AI 預測助手")

# Sidebar - Top-N 選擇
top_n = st.sidebar.slider("顯示 Top-N 建議數量", 1, 3, 2)

# 三個按鈕輸入
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("莊"):
        st.session_state.history.append("莊")
with col2:
    if st.button("閒"):
        st.session_state.history.append("閒")
with col3:
    if st.button("和"):
        st.session_state.history.append("和")

# 清除紀錄
if st.button("清除紀錄 ❌"):
    st.session_state.history = []

st.subheader("📝 已開紀錄")
st.write(" → ".join(st.session_state.history))

# 預測區
if len(st.session_state.history) >= 5:
    pred_probs = train_and_predict(st.session_state.history)
    if pred_probs:
        st.subheader("📊 機率分佈")
        df = pd.DataFrame.from_dict(pred_probs, orient="index", columns=["機率"]).sort_values("機率", ascending=False)
        st.bar_chart(df)

        st.subheader(f"⭐ Top-{top_n} 建議")
        for i, (choice, prob) in enumerate(df.head(top_n).iterrows(), 1):
            st.write(f"Top {i}: {choice} ({prob['機率']:.2%})")
else:
    st.info("請至少輸入 5 筆紀錄後再開始預測。")
