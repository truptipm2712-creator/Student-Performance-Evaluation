import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Student Performance Evaluation", page_icon="🎓", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("data/student_performance.csv")

@st.cache_resource
def train_model(data):
    features = ["study_hours_per_day", "attendance_percent", "assignment_score", "previous_score", "sleep_hours"]
    X, y = data[features], data["final_score"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, pred),
        "rmse": mean_squared_error(y_test, pred) ** 0.5,
        "r2": r2_score(y_test, pred)
    }
    return model, metrics, features

st.title("🎓 Student Performance Evaluation & Prediction")
st.caption("A data science project for analysing student outcomes and predicting academic performance.")
data = load_data()
model, metrics, features = train_model(data)

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Choose a section", ["Dashboard", "Explore Data", "Predict Performance", "About Project"])
    st.divider()
    st.caption("Dataset: 500 synthetic student records")

if page == "Dashboard":
    st.subheader("Academic performance overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Students", f"{len(data):,}")
    c2.metric("Average score", f"{data.final_score.mean():.1f}/100")
    c3.metric("Average attendance", f"{data.attendance_percent.mean():.1f}%")
    c4.metric("Excellent performers", int((data.performance_level == "Excellent").sum()))
    left,right = st.columns(2)
    with left:
        st.markdown("**Score distribution**")
        fig,ax=plt.subplots()
        sns.histplot(data.final_score,bins=20,kde=True,ax=ax)
        ax.set_xlabel("Final score")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Performance categories**")
        counts=data.performance_level.value_counts().reindex(["Needs Support","Average","Good","Excellent"])
        fig,ax=plt.subplots()
        counts.plot(kind="bar",ax=ax)
        ax.set_ylabel("Number of students")
        ax.tick_params(axis="x",rotation=20)
        st.pyplot(fig)
        plt.close(fig)
    st.markdown("**Model evaluation (80/20 hold-out test set)**")
    m1,m2,m3=st.columns(3)
    m1.metric("MAE",f"{metrics['mae']:.2f}")
    m2.metric("RMSE",f"{metrics['rmse']:.2f}")
    m3.metric("R²",f"{metrics['r2']:.3f}")
    st.caption("Metrics are calculated from the included sample dataset; results may vary with a real institution's data.")

elif page == "Explore Data":
    st.subheader("Explore student records")
    min_score,max_score=st.slider("Filter by final score",0.0,100.0,(0.0,100.0))
    filtered=data[data.final_score.between(min_score,max_score)]
    st.write(f"Showing {len(filtered)} of {len(data)} records")
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button("Download filtered CSV",filtered.to_csv(index=False).encode("utf-8"),"filtered_student_data.csv","text/csv")
    st.markdown("**Study hours vs final score**")
    fig,ax=plt.subplots()
    sns.scatterplot(data=filtered,x="study_hours_per_day",y="final_score",hue="performance_level",ax=ax)
    st.pyplot(fig)
    plt.close(fig)

elif page == "Predict Performance":
    st.subheader("Predict an estimated final score")
    st.write("Enter student details below. The model returns an estimated score, not an official grade.")
    col1,col2=st.columns(2)
    with col1:
        study=st.slider("Study hours per day",0,12,3)
        attendance=st.slider("Attendance (%)",0,100,80)
        assignment=st.slider("Assignment score",0,100,70)
    with col2:
        previous=st.slider("Previous exam score",0,100,65)
        sleep=st.slider("Sleep hours",0,12,7)
    if st.button("Predict score",type="primary"):
        row=pd.DataFrame([[study,attendance,assignment,previous,sleep]],columns=features)
        score=float(np.clip(model.predict(row)[0],0,100))
        level="Needs Support" if score<40 else "Average" if score<60 else "Good" if score<75 else "Excellent"
        st.success(f"Estimated final score: {score:.1f}/100")
        st.info(f"Indicative performance category: {level}")
        st.progress(int(round(score)))

else:
    st.subheader("Project information")
    st.markdown("""
    **Objective:** Explore factors associated with student performance and build a regression model to estimate final scores.

    **Workflow:** Data generation → data cleaning and exploration → feature selection → train/test split → Random Forest Regression → model evaluation → Streamlit deployment.

    **Input features:** Daily study hours, attendance, assignment score, previous score and sleep hours.

    **Target:** Final score (0–100).

    **Important limitation:** The included dataset is synthetic and created for demonstration and academic evaluation. It does not represent real students. Predictions are educational estimates and should not be used for high-stakes academic decisions.
    """)
    st.markdown("**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn and Streamlit.")
    st.markdown("**Model:** RandomForestRegressor with 80/20 train-test split and fixed random state 42.")
