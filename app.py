import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# Add current directory to path for imports
sys.path.append('.')
from train_model_simple import SimpleRandomForest, SimpleDecisionTree, SimpleLogisticRegression
from prediction_pipeline import DropoutPredictionPipeline

# Set page config
st.set_page_config(
    page_title="Student Dropout Early Warning System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .risk-high {
        color: #ff4444;
        font-weight: bold;
    }
    .risk-medium {
        color: #ff8800;
        font-weight: bold;
    }
    .risk-low {
        color: #00c851;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_pipeline():
    """Load the prediction pipeline"""
    try:
        return DropoutPredictionPipeline()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_data
def load_predictions():
    """Load pre-generated predictions"""
    try:
        return pd.read_csv('predictions/student_predictions.csv')
    except:
        return None

@st.cache_data
def load_high_risk_students():
    """Load high-risk students data"""
    try:
        return pd.read_csv('predictions/high_risk_students.csv')
    except:
        return None

def main():
    st.markdown('<h1 class="main-header">🎓 Student Dropout Early Warning System</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Select Page", [
        "🏠 Dashboard", 
        "📊 Upload & Predict", 
        "🔍 Student Details", 
        "📈 Analytics",
        "ℹ️ About"
    ])
    
    # Load pipeline and data
    pipeline = load_pipeline()
    predictions_df = load_predictions()
    high_risk_df = load_high_risk_students()
    
    if pipeline is None:
        st.error("❌ Could not load the prediction model. Please check model files.")
        return
    
    if page == "🏠 Dashboard":
        show_dashboard(predictions_df, high_risk_df)
    
    elif page == "📊 Upload & Predict":
        show_upload_predict(pipeline)
    
    elif page == "🔍 Student Details":
        show_student_details(pipeline, predictions_df)
    
    elif page == "📈 Analytics":
        show_analytics(predictions_df)
    
    elif page == "ℹ️ About":
        show_about()

def show_dashboard(predictions_df, high_risk_df):
    st.header("📊 System Dashboard")
    
    if predictions_df is None:
        st.error("No prediction data available.")
        return
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_students = len(predictions_df)
        st.metric("Total Students", total_students)
    
    with col2:
        high_risk_count = len(predictions_df[predictions_df['risk_label'] == 'High'])
        st.metric("High Risk Students", high_risk_count)
    
    with col3:
        predicted_dropouts = predictions_df['predicted_dropout'].sum()
        dropout_rate = predicted_dropouts / total_students * 100
        st.metric("Predicted Dropouts", f"{predicted_dropouts} ({dropout_rate:.1f}%)")
    
    with col4:
        avg_risk_score = predictions_df['risk_score'].mean()
        st.metric("Average Risk Score", f"{avg_risk_score:.3f}")
    
    # Risk Distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Risk Distribution")
        risk_counts = predictions_df['risk_label'].value_counts()
        
        fig = px.pie(
            values=risk_counts.values,
            names=risk_counts.index,
            title="Students by Risk Level",
            color_discrete_map={
                'High': '#ff4444',
                'Medium': '#ff8800',
                'Low': '#00c851'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Risk Score Distribution")
        fig = px.histogram(
            predictions_df,
            x='risk_score',
            nbins=20,
            title="Distribution of Risk Scores",
            color='risk_label',
            color_discrete_map={
                'High': '#ff4444',
                'Medium': '#ff8800',
                'Low': '#00c851'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # High Risk Students Table
    st.subheader("🚨 Top High-Risk Students")
    
    if high_risk_df is not None and len(high_risk_df) > 0:
        # Display top 20 high-risk students
        display_df = high_risk_df.head(20).copy()
        
        # Add risk score styling
        def color_risk_score(val):
            if val >= 0.7:
                return 'background-color: #ff4444; color: white'
            elif val >= 0.3:
                return 'background-color: #ff8800; color: white'
            else:
                return 'background-color: #00c851; color: white'
        
        styled_df = display_df.style.applymap(color_risk_score, subset=['risk_score'])
        st.dataframe(styled_df, use_container_width=True)
    else:
        st.info("No high-risk students found.")

def show_upload_predict(pipeline):
    st.header("📊 Upload Student Data for Prediction")
    
    st.write("""
    Upload a CSV file with student data to get dropout risk predictions.
    
    **Required Columns:**
    - gender (M/F)
    - NationalITy
    - PlaceofBirth
    - StageID
    - GradeID (G-01 to G-12)
    - SectionID
    - Topic
    - Semester (F/S)
    - Relation (Father/Mum)
    - raisedhands (0-100)
    - VisITedResources (0-100)
    - AnnouncementsView (0-100)
    - Discussion (0-100)
    - ParentAnsweringSurvey (Yes/No)
    - ParentschoolSatisfaction (Good/Bad)
    - StudentAbsenceDays (Above-7/Under-7)
    """)
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            # Read uploaded file
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Successfully loaded {len(df)} students")
            
            # Show preview
            st.subheader("Data Preview")
            st.dataframe(df.head())
            
            # Make predictions
            with st.spinner("🔮 Making predictions..."):
                results, _ = pipeline.predict(df)
            
            # Display results
            st.subheader("🎯 Prediction Results")
            
            # Summary metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                high_risk = len(results[results['risk_label'] == 'High'])
                st.metric("High Risk", high_risk)
            
            with col2:
                medium_risk = len(results[results['risk_label'] == 'Medium'])
                st.metric("Medium Risk", medium_risk)
            
            with col3:
                low_risk = len(results[results['risk_label'] == 'Low'])
                st.metric("Low Risk", low_risk)
            
            # Results table
            display_results = results.copy()
            display_results['risk_score'] = display_results['risk_score'].round(3)
            
            def highlight_risk(row):
                if row['risk_label'] == 'High':
                    return ['background-color: #ff4444; color: white'] * len(row)
                elif row['risk_label'] == 'Medium':
                    return ['background-color: #ff8800; color: white'] * len(row)
                else:
                    return ['background-color: #00c851; color: white'] * len(row)
            
            styled_results = display_results.style.apply(highlight_risk, axis=1)
            st.dataframe(styled_results, use_container_width=True)
            
            # Download results
            csv = display_results.to_csv(index=False)
            st.download_button(
                label="📥 Download Predictions",
                data=csv,
                file_name="student_predictions.csv",
                mime="text/csv"
            )
            
        except Exception as e:
            st.error(f"❌ Error processing file: {e}")

def show_student_details(pipeline, predictions_df):
    st.header("🔍 Student Risk Analysis")
    
    if predictions_df is None:
        st.error("No prediction data available.")
        return
    
    # Student selection
    col1, col2 = st.columns([2, 1])
    
    with col1:
        student_id = st.selectbox(
            "Select Student ID",
            options=predictions_df['student_id'].tolist(),
            help="Choose a student to view detailed analysis"
        )
    
    with col2:
        if st.button("🎲 Random Student"):
            student_id = np.random.choice(predictions_df['student_id'].tolist())
            st.rerun()
    
    # Get student data
    student_data = predictions_df[predictions_df['student_id'] == student_id].iloc[0]
    
    # Load original data for explanation
    try:
        original_df = pd.read_csv('data/cleaned_student_data.csv')
        original_student = original_df.iloc[[student_id]]
        
        # Get explanation
        explanation = pipeline.explain_prediction(original_student)
        
        # Display student info
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Student ID", student_id)
        
        with col2:
            risk_score = student_data['risk_score']
            st.metric("Risk Score", f"{risk_score:.3f}")
        
        with col3:
            risk_label = student_data['risk_label']
            color_class = f"risk-{risk_label.lower()}"
            st.markdown(f'<div class="metric-card"><span class="{color_class}">Risk Level: {risk_label}</span></div>', 
                       unsafe_allow_html=True)
        
        # Risk gauge
        st.subheader("📊 Risk Assessment")
        
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = risk_score,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Dropout Risk Score"},
            delta = {'reference': 0.5},
            gauge = {
                'axis': {'range': [None, 1]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 0.3], 'color': "lightgreen"},
                    {'range': [0.3, 0.7], 'color': "yellow"},
                    {'range': [0.7, 1], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 0.8
                }
            }
        ))
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Top reasons
        st.subheader("🔍 Key Risk Factors")
        
        for i, reason in enumerate(explanation['top_reasons'][:5], 1):
            st.write(f"**{i}. {reason['description']}**")
            
            # Progress bar for feature importance
            importance_normalized = min(reason['importance'] * 100, 100)
            st.progress(importance_normalized / 100)
            st.write("")
        
        # Recommendations
        st.subheader("💡 Recommendations")
        
        if risk_label == 'High':
            st.warning("""
            **Immediate Action Required:**
            - Schedule counseling session within 48 hours
            - Contact parents/guardians immediately
            - Develop personalized intervention plan
            - Monitor daily engagement and attendance
            """)
        elif risk_label == 'Medium':
            st.info("""
            **Preventive Actions:**
            - Schedule weekly check-ins
            - Encourage participation in school activities
            - Monitor academic progress closely
            - Consider tutoring support if needed
            """)
        else:
            st.success("""
            **Maintain Engagement:**
            - Continue regular monitoring
            - Encourage continued participation
            - Recognize achievements and progress
            - Consider peer mentoring opportunities
            """)
            
    except Exception as e:
        st.error(f"Error loading student details: {e}")

def show_analytics(predictions_df):
    st.header("📈 System Analytics")
    
    if predictions_df is None:
        st.error("No prediction data available.")
        return
    
    # Load insights
    try:
        insights_df = pd.read_csv('predictions/actionable_insights.csv')
        summary_df = pd.read_json('predictions/prediction_summary.json', typ='series')
    except:
        st.error("Analytics data not available.")
        return
    
    # Key Statistics
    st.subheader("📊 System Performance")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Students", summary_df['total_students'])
    
    with col2:
        st.metric("High Risk %", f"{summary_df['high_risk_percentage']:.1f}%")
    
    with col3:
        st.metric("Dropout Rate", f"{summary_df['dropout_rate']:.1%}")
    
    with col4:
        st.metric("Avg Risk Score", f"{summary_df['average_risk_score']:.3f}")
    
    # Actionable Insights
    st.subheader("💡 Actionable Insights")
    
    for _, insight in insights_df.iterrows():
        with st.expander(f"🔍 {insight['insight']}"):
            st.write(f"**Description:** {insight['description']}")
            st.write(f"**Affected Students:** {insight['affected_students']}")
            st.write(f"**Recommendation:** {insight['recommendation']}")
    
    # Risk trends by grade level
    st.subheader("📈 Risk Analysis by Grade Level")
    
    try:
        # Load original data for grade analysis
        original_df = pd.read_csv('data/cleaned_student_data.csv')
        analysis_df = original_df.copy()
        analysis_df['risk_score'] = predictions_df['risk_score']
        analysis_df['risk_label'] = predictions_df['risk_label']
        analysis_df['grade_level'] = analysis_df['GradeID'].str.extract(r'G-(\d+)').astype(int)
        
        # Risk by grade level
        grade_risk = analysis_df.groupby('grade_level')['risk_score'].mean().reset_index()
        
        fig = px.line(
            grade_risk,
            x='grade_level',
            y='risk_score',
            title='Average Risk Score by Grade Level',
            markers=True
        )
        fig.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="Risk Threshold")
        st.plotly_chart(fig, use_container_width=True)
        
        # Risk distribution by grade
        grade_risk_dist = analysis_df.groupby(['grade_level', 'risk_label']).size().reset_index(name='count')
        
        fig = px.bar(
            grade_risk_dist,
            x='grade_level',
            y='count',
            color='risk_label',
            title='Risk Distribution by Grade Level',
            color_discrete_map={
                'High': '#ff4444',
                'Medium': '#ff8800',
                'Low': '#00c851'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.error(f"Error generating grade analysis: {e}")

def show_about():
    st.header("ℹ️ About the Student Dropout Early Warning System")
    
    st.markdown("""
    ## 🎯 System Overview
    
    This Student Dropout Early Warning System uses machine learning to identify students at risk of dropping out, 
    enabling early intervention and support.
    
    ## 🔧 How It Works
    
    1. **Data Collection**: The system analyzes student engagement data including:
       - Class participation (raised hands)
       - Resource usage patterns
       - Announcement views
       - Discussion participation
       - Attendance records
       - Parent involvement
       - Demographic information
    
    2. **Risk Assessment**: Our Random Forest model calculates a risk score (0-1) for each student:
       - **Low Risk (0-0.3)**: Students showing good engagement and progress
       - **Medium Risk (0.3-0.7)**: Students showing some warning signs
       - **High Risk (0.7-1.0)**: Students requiring immediate intervention
    
    3. **Early Intervention**: Advisors receive:
       - Risk scores and classifications
       - Key factors contributing to risk
       - Actionable recommendations
       - High-priority student lists
    
    ## 📊 Model Performance
    
    - **Accuracy**: 93.1%
    - **Precision**: 94.4%
    - **Recall**: 73.9%
    - **F1-Score**: 82.9%
    - **AUC-ROC**: 92.1%
    
    ## 🎯 Key Features
    
    - **Real-time Risk Assessment**: Get immediate risk scores for students
    - **Explainable AI**: Understand why students are flagged as at-risk
    - **Actionable Insights**: Receive specific recommendations for interventions
    - **Batch Processing**: Upload entire classes for analysis
    - **Interactive Dashboard**: Monitor trends and patterns
    
    ## 🚀 Getting Started
    
    1. **Dashboard**: View overall system statistics and high-risk students
    2. **Upload & Predict**: Upload CSV files to get predictions for new students
    3. **Student Details**: Analyze individual students and get intervention recommendations
    4. **Analytics**: Explore trends and patterns across the student population
    
    ## 📞 Support
    
    For technical support or questions about the system, please contact the development team.
    
    ---
    
    **Version**: 1.0.0  
    **Last Updated**: 2024  
    **Developed by**: Data Science Team
    """)

if __name__ == "__main__":
    main()
