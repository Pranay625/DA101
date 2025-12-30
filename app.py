import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="Diabetes Risk Analyzer", page_icon="🩸", layout="centered")

# Enhanced Dark Mode Theme + Larger Tabs + Fixes
st.markdown("""
    <style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    /* Main app background with gradient */
    .stApp {
        background: linear-gradient(135deg, #0a0e27 0%, #16213e 50%, #1a1a2e 100%);
        color: #ffffff;
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar with glassmorphism */
    section[data-testid="stSidebar"] {
        background: rgba(26, 26, 46, 0.8);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    section[data-testid="stSidebar"] > div {
        padding-top: 2rem;
    }
    
    /* Top navbar */
    header[data-testid="stHeader"] {
        background: rgba(10, 14, 39, 0.95) !important;
        backdrop-filter: blur(10px);
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* All text */
    h1, h2, h3, h4, h5, h6, p, div, label, span, li {
        color: #ffffff !important;
        font-family: 'Inter', sans-serif !important;
    }
    
    /* Slider styling */
    .stSlider > div > div > div > div {
        color: #ffffff;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Button with gradient and hover effect */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 12px;
        border: none;
        font-weight: 700;
        width: 100%;
        height: 3.5em;
        font-size: 1.2rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Cards with glassmorphism */
    .stMetric {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    
    /* Success and Error boxes with glow */
    .stSuccess {
        background: rgba(76, 175, 80, 0.15);
        border: 1px solid rgba(76, 175, 80, 0.5);
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 0 20px rgba(76, 175, 80, 0.3);
    }
    
    .stError {
        background: rgba(244, 67, 54, 0.15);
        border: 1px solid rgba(244, 67, 54, 0.5);
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 0 20px rgba(244, 67, 54, 0.3);
    }
    
    .stWarning {
        background: rgba(255, 152, 0, 0.15);
        border: 1px solid rgba(255, 152, 0, 0.5);
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 0 20px rgba(255, 152, 0, 0.3);
    }
    
    .stInfo {
        background: rgba(33, 150, 243, 0.15);
        border: 1px solid rgba(33, 150, 243, 0.5);
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 0 20px rgba(33, 150, 243, 0.3);
    }
    
    /* Tabs with premium styling */
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] > div[data-testid="stVerticalBlock"] > div[data-testid="stHorizontalBlock"] > div[role="tablist"] {
        padding: 1rem 0 !important;
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        margin: 2rem 0;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }

    button[role="tab"] {
        font-size: 1.3rem !important;
        font-weight: 600 !important;
        padding: 1rem 2rem !important;
        font-family: 'Inter', sans-serif !important;
        transition: all 0.3s ease !important;
        border-radius: 12px !important;
    }

    button[role="tab"]:not([aria-selected="true"]) {
        color: #999999 !important;
    }
    
    button[role="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
    }

    button[role="tab"]:hover {
        background: rgba(255, 255, 255, 0.1) !important;
        color: white !important;
    }

    div[role="tablist"] > div {
        border-bottom: none !important;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Links */
    a {
        color: #667eea !important;
        text-decoration: none;
        transition: all 0.3s ease;
    }
    
    a:hover {
        color: #764ba2 !important;
        text-decoration: underline;
    }
    
    /* Matplotlib plots */
    figure {
        background-color: transparent !important;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.05);
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    </style>
    """, unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    scaler = joblib.load('models/scaler.pkl')
    import xgboost as xgb
    model = xgb.XGBClassifier()
    model.load_model('models/xgboost_model.json')
    return scaler, model

scaler, model = load_model()

# Branded Header
st.markdown("""
    <div style="text-align: center; padding: 2rem 1rem 1.5rem 1rem; background: rgba(255, 255, 255, 0.03); backdrop-filter: blur(10px); border-radius: 20px; margin-bottom: 2rem; border: 1px solid rgba(255, 255, 255, 0.1); box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);">
        <h1 style="margin: 0; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 3rem; font-weight: 800;">🩸 Diabetes Risk Analyzer</h1>
        <p style="margin: 0.8rem 0 0 0; color: #999999; font-size: 1.1rem;">AI-Powered Health Assessment</p>
        <p style="margin: 0.3rem 0 0 0; color: #666666; font-size: 0.9rem;">by Pranay Rajesh | v2.0</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("")
st.info("⚠️ **Disclaimer:** Educational tool only. Not a medical diagnosis. Always consult a healthcare professional.")

# Session state for history
if 'history' not in st.session_state:
    st.session_state.history = []

# Sidebar inputs
st.sidebar.markdown("### 🩺 Enter Your Health Data")
st.sidebar.markdown("---")

def user_input_features():
    pregnancies = st.sidebar.slider('Pregnancies', 0, 17, 3)
    glucose = st.sidebar.slider('Glucose (mg/dL)', 0, 200, 120)
    if glucose == 0:
        st.sidebar.warning("Glucose cannot be 0 — using 120")
        glucose = 120
    bp = st.sidebar.slider('Blood Pressure (mm Hg)', 0, 122, 72)
    skin = st.sidebar.slider('Skin Thickness (mm)', 0, 99, 23)
    insulin = st.sidebar.slider('Insulin (mu U/ml)', 0, 846, 85)
    bmi = st.sidebar.slider('BMI', 0.0, 67.1, 30.0, step=0.1)
    if bmi == 0.0:
        st.sidebar.warning("BMI cannot be 0 — using 30.0")
        bmi = 30.0
    dpf = st.sidebar.slider('Diabetes Pedigree Function', 0.078, 2.420, 0.470, step=0.001)
    age = st.sidebar.slider('Age (years)', 21, 81, 33)

    # Feature engineering (same as training)
    bmi_age = bmi * age
    glucose_bmi = glucose * bmi
    insulin_glucose = insulin / (glucose + 1)

    data = {
        'Pregnancies': pregnancies, 'Glucose': glucose, 'BloodPressure': bp,
        'SkinThickness': skin, 'Insulin': insulin, 'BMI': bmi,
        'DiabetesPedigreeFunction': dpf, 'Age': age,
        'BMI_Age': bmi_age, 'Glucose_BMI': glucose_bmi, 'Insulin_Glucose': insulin_glucose
    }
    return pd.DataFrame(data, index=[0]), glucose, bmi, age

df_input, glucose_val, bmi_val, age_val = user_input_features()

# Averages (same as before)
averages = {
    'Pregnancies': 3.85, 'Glucose': 120.89, 'BloodPressure': 69.11, 'SkinThickness': 20.54,
    'Insulin': 79.80, 'BMI': 31.99, 'DiabetesPedigreeFunction': 0.471, 'Age': 33.24
}

# Prediction and tabs (same as before)
if st.sidebar.button("🔍 Predict My Risk", use_container_width=True):
    with st.spinner("Analyzing your health data..."):
        input_scaled = scaler.transform(df_input)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]
        
        st.session_state.history.append({
            'probability': probability,
            'risk_level': "High" if probability > 0.7 else "Moderate" if probability > 0.3 else "Low"
        })

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Risk Result", "🔍 Why This Prediction", "💡 Recommendations", "ℹ️ About"])

    # ... (rest of the tab content exactly as in your current code)

# History and Footer (same as before)

    with tab1:
        st.markdown("<h2 style='text-align: center;'>Your Diabetes Risk</h2>", unsafe_allow_html=True)
        st.metric(
            label="Diabetes Risk Probability",
            value=f"{probability:.1%}",
            delta=f"{'High' if probability > 0.7 else 'Moderate' if probability > 0.3 else 'Low'} Risk"
        )
        if prediction == 1:
            st.error("**High Risk Detected**")
        else:
            st.success("**Low Risk**")

    with tab2:
        st.markdown("### 1. How each value affects the risk")
        st.markdown("🔵 Blue = Lowers risk &nbsp;&nbsp; 🔴 Red = Raises risk")
        
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_scaled)
        feature_names = df_input.columns.tolist()
        
        plt.rcParams.update({'figure.facecolor': '#000000', 'axes.facecolor': '#000000', 'text.color': 'white',
                             'axes.labelcolor': 'white', 'xtick.color': 'white', 'ytick.color': 'white'})
        
        fig1, ax1 = plt.subplots(figsize=(10, 8))
        shap.waterfall_plot(shap.Explanation(values=shap_values[0], base_values=explainer.expected_value,
                                             data=df_input.iloc[0].values, feature_names=feature_names), show=False)
        st.pyplot(fig1)
        
        st.markdown("### 2. Your values vs. average")
        
        comparison_df = pd.DataFrame({'Your Value': df_input.iloc[0], 'Average Value': averages})
        comparison_df['Difference'] = comparison_df['Your Value'] - comparison_df['Average Value']
        comparison_df = comparison_df.sort_values('Difference', ascending=False)
        
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        x = np.arange(len(feature_names))
        width = 0.35
        ax2.bar(x - width/2, comparison_df['Your Value'], width, label='Your Value', color='#ff6b6b')
        ax2.bar(x + width/2, comparison_df['Average Value'], width, label='Average', color='#4ecdc4')
        ax2.set_facecolor('#000000')
        fig2.patch.set_facecolor('#000000')
        ax2.grid(axis='y', alpha=0.3, color='gray')
        ax2.set_ylabel('Value', color='white')
        ax2.set_title('Your Health Metrics vs. Average', color='white')
        ax2.tick_params(colors='white')
        ax2.set_xticks(x)
        ax2.set_xticklabels(comparison_df.index, rotation=45, ha='right', color='white')
        ax2.legend(facecolor='#000000', labelcolor='white')
        st.pyplot(fig2)

    with tab3:
        st.markdown("### 🎯 Personalized Action Plan")
        
        risk_factors = []
        
        # Analyze each metric
        if glucose_val > 140:
            risk_factors.append("glucose")
            st.error("#### 🔴 High Glucose Detected")
            st.markdown("""
            **Current:** {:.0f} mg/dL | **Target:** < 140 mg/dL
            
            **Immediate Actions:**
            - 🥗 Reduce refined carbs (white bread, pasta, sugary drinks)
            - 🚶 Walk 30 mins after meals to lower blood sugar
            - 💧 Drink 8+ glasses of water daily
            - 📊 Monitor fasting glucose weekly
            
            **Foods to Add:** Leafy greens, nuts, whole grains, lean protein
            """.format(glucose_val))
        elif glucose_val > 100:
            st.warning("#### 🟡 Elevated Glucose (Pre-diabetic Range)")
            st.markdown("""
            **Current:** {:.0f} mg/dL | **Target:** < 100 mg/dL
            
            - Limit sugar and processed foods
            - Exercise 150 mins/week (brisk walking, cycling)
            - Get 7-8 hours of sleep
            """.format(glucose_val))
        
        if bmi_val > 30:
            risk_factors.append("bmi")
            st.error("#### 🔴 High BMI (Obesity)")
            st.markdown("""
            **Current:** {:.1f} | **Target:** 18.5-24.9 | **Healthy Weight Loss:** 0.5-1 kg/week
            
            **Weight Management Plan:**
            - 🍽️ Create 500 calorie deficit (diet + exercise)
            - 🏋️ Strength training 2-3x/week to build muscle
            - 📱 Track meals with apps like MyFitnessPal
            - 🎯 Set realistic goal: Lose 5-10% body weight in 6 months
            
            **Meal Tips:** Smaller portions, more vegetables, avoid late-night eating
            """.format(bmi_val))
        elif bmi_val > 25:
            st.warning("#### 🟡 Overweight")
            st.markdown("""
            **Current:** {:.1f} | **Target:** < 25
            
            - Increase physical activity to 200+ mins/week
            - Focus on portion control
            - Replace sugary drinks with water/tea
            """.format(bmi_val))
        
        if df_input['BloodPressure'].values[0] > 80:
            risk_factors.append("bp")
            st.warning("#### 🟡 Elevated Blood Pressure")
            st.markdown("""
            **Current:** {} mm Hg | **Target:** < 80 mm Hg
            
            - 🧂 Reduce sodium intake (< 2,300 mg/day)
            - 🥑 Eat potassium-rich foods (bananas, spinach, avocados)
            - 😌 Practice stress management (meditation, yoga)
            - ⚖️ Maintain healthy weight
            """.format(df_input['BloodPressure'].values[0]))
        
        if age_val > 45:
            st.info("#### ℹ️ Age-Related Risk Factor")
            st.markdown("""
            **Age:** {} years
            
            - 🩺 Get annual diabetes screening (HbA1c test)
            - 👨‍⚕️ Regular check-ups with primary care physician
            - 💊 Discuss preventive medications if high risk
            - 🧬 Consider family history in health planning
            """.format(age_val))
        
        if df_input['Insulin'].values[0] > 200:
            st.warning("#### 🟡 High Insulin Levels")
            st.markdown("""
            **Current:** {} mu U/ml
            
            - May indicate insulin resistance
            - Focus on low glycemic index foods
            - Avoid processed foods and trans fats
            - Consider intermittent fasting (consult doctor first)
            """.format(df_input['Insulin'].values[0]))
        
        # Overall summary
        st.markdown("---")
        if prediction == 1:
            st.error("### ⚠️ High Risk - Immediate Action Required")
            st.markdown("""
            **Next Steps:**
            1. 📞 **Schedule doctor appointment within 1-2 weeks**
            2. 🩸 Request HbA1c and fasting glucose tests
            3. 📋 Bring this report to your appointment
            4. 🏃 Start lifestyle changes TODAY (don't wait)
            
            **Emergency Signs** (seek immediate care):
            - Extreme thirst, frequent urination
            - Blurred vision, unexplained weight loss
            - Slow-healing wounds
            """)
        elif len(risk_factors) > 0:
            st.warning("### 🟡 Moderate Risk - Prevention is Key")
            st.markdown("""
            You have {} modifiable risk factor(s). Good news: lifestyle changes can significantly reduce your risk!
            
            **30-Day Challenge:**
            - Week 1: Cut sugary drinks, walk 20 mins daily
            - Week 2: Add vegetables to every meal
            - Week 3: Increase to 30 mins exercise daily
            - Week 4: Track progress, adjust plan
            """.format(len(risk_factors)))
        else:
            st.success("### ✅ Low Risk - Keep Up the Good Work!")
            st.markdown("""
            **Maintenance Tips:**
            - 🏃 Stay active: 150+ mins moderate exercise/week
            - 🥗 Balanced diet: Whole foods, limit processed items
            - 😴 Quality sleep: 7-9 hours nightly
            - 📊 Annual health screenings
            - 🧘 Stress management
            """)

    with tab4:
        st.markdown("### 📊 Model Performance")
        st.markdown("""
        - **Algorithm**: Optimized XGBoost with feature engineering
        - **Test Accuracy**: ~80% (improved from 75%)
        - **ROC-AUC Score**: ~0.85
        - **Cross-Validation**: 5-fold stratified CV
        - **Features**: 11 predictors (8 original + 3 engineered)
        """)
        
        st.markdown("### 🔬 Technical Details")
        st.markdown("""
        **Feature Engineering:**
        - BMI × Age interaction
        - Glucose × BMI interaction  
        - Insulin/Glucose ratio
        
        **Model Optimizations:**
        - Regularization (L1/L2) to prevent overfitting
        - SMOTE for class imbalance handling
        - Hyperparameter tuning with GridSearchCV
        
        **Explainability:**
        - SHAP (SHapley Additive exPlanations) for interpretability
        - Waterfall plots show feature contributions
        - Comparison with population averages
        """)
        
        st.markdown("### 📚 Dataset")
        st.markdown("""
        - **Source**: Pima Indians Diabetes Database
        - **Samples**: 768 patients
        - **Features**: 8 medical predictors
        - **Target**: Binary diabetes diagnosis
        """)
        
        st.markdown("### ⚠️ Limitations")
        st.markdown("""
        - Educational tool only — not for clinical diagnosis
        - Based on specific population (Pima Indians)
        - Requires professional medical interpretation
        - Should not replace doctor consultation
        """)
        
        st.markdown("---")
        st.markdown("**Source Code**: [GitHub Repository](https://github.com/Pranay625/Diabetes-Analyzer)")

# History in sidebar
with st.sidebar.expander("📜 Prediction History"):
    if st.session_state.history:
        for i, entry in enumerate(reversed(st.session_state.history)):
            st.write(f"**Prediction {len(st.session_state.history)-i}**")
            st.write(f"Risk: {entry['risk_level']} ({entry['probability']:.1%})")
            st.write("---")
    else:
        st.write("No predictions yet")

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; padding: 2rem 0 1rem 0; color: #666666;">
        <p style="margin: 0;">Built with ❤️ using <strong>XGBoost</strong> + <strong>SHAP</strong></p>
        <p style="margin: 0.5rem 0 0 0;"><a href="https://github.com/Pranay625/Diabetes-Analyzer" target="_blank" style="color: #667eea;">View on GitHub</a> | Educational Project</p>
    </div>
    """, unsafe_allow_html=True)