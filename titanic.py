from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


CSV_PATH = Path(__file__).resolve().with_name("titanic_cleaned.csv")
TARGET = "survived"
PORTS = {"S": "南安普敦", "C": "瑟堡", "Q": "皇后鎮"}
SEX_LABELS = {"female": "女", "male": "男"}
FEATURES = [
    "pclass",
    "sex_female",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked_S",
    "embarked_C",
    "embarked_Q",
]


def encode_features(passengers: pd.DataFrame) -> pd.DataFrame:
    """將乘客資料轉成訓練與預測共用的數值欄位。"""
    encoded = passengers.assign(sex_female=passengers["sex"].eq("female").astype(int))
    # 每個登船港口各有一欄，用 0 和 1 表示是否從該港口登船。
    for port in PORTS:
        encoded[f"embarked_{port}"] = passengers["embarked"].eq(port).astype(int)
    return encoded[FEATURES]


def train_model(data: pd.DataFrame):
    """以 80% 資料訓練隨機森林，再用保留的 20% 資料評估。"""
    X = data[FEATURES]
    y = data[TARGET]
    # 分層抽樣維持訓練集與測試集的生存比例，固定種子便於重現。
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model = RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=3, random_state=42
    )
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    return model, accuracy_score(y_test, predicted), confusion_matrix(
        y_test, predicted, labels=[0, 1]
    )


def predict_survival(model, features: pd.DataFrame) -> tuple[int, float]:
    """回傳預測類別與生存類別的模型機率。"""
    prediction = int(model.predict(features)[0])
    survival_column = list(model.classes_).index(1)
    probability = float(model.predict_proba(features)[0, survival_column])
    return prediction, probability


# CSV 內容相同時重用模型，送出表單時可以直接做預測。
cached_train_model = st.cache_resource(show_spinner=False)(train_model)


def main() -> None:
    st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢")
    st.title("🚢鐵達尼號生存預測💀")
    st.write("輸入一位乘客的資料，查看隨機森林模型估計的生存機率。")

    try:
        data = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        st.error("找不到 titanic_cleaned.csv。請執行 Notebook 的第一階段匯出資料。")
        st.stop()

    with st.spinner("正在訓練隨機森林模型…"):
        model, accuracy, matrix = cached_train_model(data)

    st.subheader("乘客資料")
    with st.form("passenger"):
        left, right = st.columns(2)
        with left:
            pclass = st.selectbox("船艙等級", [1, 2, 3], format_func=lambda value: f"{value} 等艙")
            sex = st.radio("性別", list(SEX_LABELS), format_func=SEX_LABELS.get, horizontal=True)
            age = st.number_input("年齡（歲）", min_value=0.0, value=30.0, step=0.5)
            fare = st.number_input("票價（英鎊）", min_value=0.0, value=30.0, step=1.0)
        with right:
            embarked = st.selectbox("登船港口", list(PORTS), format_func=PORTS.get)
            sibsp = st.number_input("同行兄弟姊妹與配偶人數", min_value=0, value=0, step=1)
            parch = st.number_input("同行父母與子女人數", min_value=0, value=0, step=1)
        submitted = st.form_submit_button("預測生存", type="primary")

    # 只在送出表單後建立輸入資料、轉換欄位並呼叫模型。
    if submitted:
        passenger = pd.DataFrame(
            [{
                "pclass": pclass,
                "sex": sex,
                "age": age,
                "sibsp": sibsp,
                "parch": parch,
                "fare": fare,
                "embarked": embarked,
            }]
        )
        prediction, probability = predict_survival(model, encode_features(passenger))
        st.subheader("預測結果")
        st.metric("模型估計生存機率", f"{probability:.1%}")
        if prediction == 1:
            st.success("預測為生存")
        else:
            st.info("預測為未生存")

    with st.expander("模型評估"):
        st.metric("測試集準確率", f"{accuracy:.1%}")
        st.table(
            pd.DataFrame(
                matrix,
                index=["實際未生存", "實際生存"],
                columns=["預測未生存", "預測生存"],
            )
        )
        st.caption(f"使用 {len(data)} 筆清理後資料，保留 20% 作為測試集。")


if __name__ == "__main__":
    main()
