import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Student Academic Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Custom Styling (CSS)
# ---------------------------------------------------------
st.markdown("""
    <style>
    .main-header {
        font-size: 2.25rem;
        font-weight: 700;
        color: #1E293B;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #64748B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .card {
        background-color: #F8FAFC;
        padding: 1.25rem;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        margin-bottom: 1rem;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        background-color: #2563EB;
        color: white;
        font-weight: 600;
        font-size: 1rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #1D4ED8;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load Pickled Model
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    try:
        with open("naive_model.pkl", "rb") as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        st.error("⚠️ `naive_model.pkl` not found in the directory. Please add the file and reload.")
        return None
    except Exception as e:
        st.error(f"⚠️ Error loading model: {e}")
        return None

model = load_model()

# ---------------------------------------------------------
# Header Section
# ---------------------------------------------------------
st.markdown('<div class="main-header">🎓 Student Academic Outcome Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Predict student success (Pass/Fail) using Naive Bayes Classification</div>', unsafe_allow_html=True)

if model is not None:
    # Form Layout
    with st.form("prediction_form"):
        col1, col2 = st.columns(2, gap="large")

        # --- Column 1: Student Profile & Engagement ---
        with col1:
            st.subheader("👤 Profile & Daily Habits")
            
            age = st.number_input("Age", min_value=15, max_value=60, value=20, step=1)
            
            gender_label = st.selectbox("Gender", options=["Female", "Male", "Other"])
            # Mapping string inputs to numeric values expected by GaussianNB
            gender_map = {"Female": 0, "Male": 1, "Other": 2}
            gender = gender_map[gender_label]

            dept_label = st.selectbox(
                "Department", 
                options=["Computer Science", "Engineering", "Business", "Arts", "Science"]
            )
            dept_map = {
                "Computer Science": 0,
                "Engineering": 1,
                "Business": 2,
                "Arts": 3,
                "Science": 4
            }
            department = dept_map[dept_label]

            study_hours = st.slider("Study Hours Per Day", min_value=0.0, max_value=16.0, value=4.0, step=0.5)

        # --- Column 2: Attendance & Exam Performance ---
        with col2:
            st.subheader("📚 Academic Performance")
            
            attendance = st.slider("Attendance Percentage (%)", min_value=0.0, max_value=100.0, value=85.0, step=1.0)
            
            assignments = st.number_input("Assignments Completed", min_value=0, max_value=50, value=10, step=1)
            
            midterm_score = st.slider("Midterm Exam Score", min_value=0.0, max_value=100.0, value=70.0, step=1.0)
            
            final_score = st.slider("Final Exam Score", min_value=0.0, max_value=100.0, value=75.0, step=1.0)

        st.markdown("---")
        submit_btn = st.form_submit_button("🔍 Predict Outcome")

    # ---------------------------------------------------------
    # Inference & Prediction
    # ---------------------------------------------------------
    if submit_btn:
        # Construct dataframe with exact feature ordering expected by the model
        feature_names = [
            'Age', 'Gender', 'Department', 'Study_Hours_Per_Day',
            'Attendance_Percentage', 'Assignments_Completed',
            'Midterm_Score', 'Final_Score'
        ]
        
        input_data = pd.DataFrame([[
            age, gender, department, study_hours,
            attendance, assignments, midterm_score, final_score
        ]], columns=feature_names)

        # Predict status & probabilities
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        
        classes = list(model.classes_)
        pass_idx = classes.index('Pass') if 'Pass' in classes else 1
        fail_idx = classes.index('Fail') if 'Fail' in classes else 0

        pass_prob = probabilities[pass_idx] * 100
        fail_prob = probabilities[fail_idx] * 100

        # Display Results
        st.markdown("### 📊 Prediction Result")
        
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            if prediction == "Pass":
                st.success("### 🎉 Result: PASS")
            else:
                st.error("### ⚠️ Result: FAIL")

        with res_col2:
            st.write(f"**Confidence Scores:**")
            st.write(f"🟢 **Pass Probability:** {pass_prob:.2f}%")
            st.progress(int(pass_prob))
            
            st.write(f"🔴 **Fail Probability:** {fail_prob:.2f}%")
            st.progress(int(fail_prob))
