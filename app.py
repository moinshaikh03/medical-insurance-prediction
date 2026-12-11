"""Simple Streamlit app: insurance cost predictor. Chalane ke liye: streamlit run app.py"""
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Insurance Cost Predictor", page_icon="🏥")


@st.cache_resource
def train_model():
    # Model yahin train hota hai (1-2 second), isliye alag file save karne ki zaroorat nahi
    df = pd.read_csv("insurance.csv")
    X = pd.get_dummies(df.drop(columns="charges"), drop_first=True)
    model = RandomForestRegressor(n_estimators=200, max_depth=5,
                                  min_samples_leaf=10, random_state=42)
    model.fit(X, df["charges"])
    return model, X.columns.tolist()


model, columns = train_model()

st.title("🏥 Insurance Cost Predictor")
st.write("Details bharo aur dekho ki yearly medical insurance kharcha kitna aa sakta hai.")

c1, c2 = st.columns(2)
age = c1.slider("Age", 18, 64, 30)
bmi = c1.slider("BMI", 15.0, 50.0, 25.0, 0.1)
children = c1.slider("Children", 0, 5, 0)
sex = c2.selectbox("Gender", ["female", "male"])
smoker = c2.selectbox("Smoker?", ["no", "yes"])
region = c2.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

row = pd.DataFrame([{"age": age, "sex": sex, "bmi": bmi, "children": children,
                     "smoker": smoker, "region": region}])
row = pd.get_dummies(row).reindex(columns=columns, fill_value=0)
# get_dummies on a single row drops categories; rebuild the flags explicitly
row["sex_male"] = int(sex == "male")
row["smoker_yes"] = int(smoker == "yes")
for r in ["northwest", "southeast", "southwest"]:
    row[f"region_{r}"] = int(region == r)

if st.button("Predict", type="primary"):
    cost = model.predict(row[columns])[0]
    st.metric("Estimated yearly insurance cost", f"${cost:,.0f}")
    if smoker == "yes":
        st.warning("Smoking sabse bada factor hai. Chhodne se kharcha kaafi kam ho sakta hai.")
    elif bmi >= 30:
        st.info("BMI 30 se upar hai, isse kharcha badhta hai.")
    else:
        st.success("Healthy profile: kharcha kam aane ke chances hain.")

st.divider()
st.subheader("Data se insights")
a, b = st.columns(2)
a.image("charts/1_smoker.png")
b.image("charts/4_importance.png")
