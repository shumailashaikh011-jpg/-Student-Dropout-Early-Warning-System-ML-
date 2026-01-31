# Student Dropout Early Warning System

A comprehensive machine learning system that predicts student dropout risk and provides early intervention recommendations for academic advisors.

## 🎯 Project Overview

This system addresses the critical problem of student retention in educational institutions by using machine learning to identify at-risk students early in the semester, allowing advisors to provide timely support and interventions.

### Key Features
- **Early Detection**: Predicts dropout risk using academic engagement data
- **Risk Scoring**: Provides continuous risk scores (0-1) for all students
- **Explainable AI**: Shows key factors contributing to each student's risk
- **Actionable Insights**: Delivers specific recommendations for interventions
- **Interactive Dashboard**: Real-time monitoring and analysis tools
- **Batch Processing**: Upload entire classes for risk assessment

## 📊 System Performance

Our Random Forest model achieves excellent performance metrics:
- **Accuracy**: 93.1%
- **Precision**: 94.4% (Low false positive rate)
- **Recall**: 73.9% (Catches most at-risk students)
- **F1-Score**: 82.9% (Balanced performance)
- **AUC-ROC**: 92.1% (Excellent discrimination)

## 🚀 Quick Start

### Prerequisites
- Python 3.7+
- pip package manager

### Installation

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the data processing and model training**
   ```bash
   python data/create_sample_dataset.py
   python data_exploration.py
   python feature_engineering_simple.py
   python train_model_simple.py
   python generate_predictions.py
   ```

3. **Launch the Streamlit application**
   ```bash
   streamlit run app.py
   ```

4. **Open your browser** and navigate to `http://localhost:8501`

## 📊 Data Understanding

### Dataset Features

**Engagement Metrics:**
- `raisedhands`: Number of times student raised hands (0-100)
- `VisITedResources`: Number of course materials visited (0-100)
- `AnnouncementsView`: Number of announcements viewed (0-100)
- `Discussion`: Discussion participation score (0-100)

**Student Information:**
- `gender`: Student gender (M/F)
- `NationalITy`: Student nationality
- `PlaceofBirth`: Place of birth
- `StageID`: Educational stage (lowerlevel/MiddleSchool/HighSchool)
- `GradeID`: Grade level (G-01 to G-12)

**Behavioral Factors:**
- `ParentAnsweringSurvey`: Parent survey participation (Yes/No)
- `ParentschoolSatisfaction`: Parent satisfaction level (Good/Bad)
- `StudentAbsenceDays`: Absence pattern (Above-7/Under-7)

## 🔧 Feature Engineering

Our system creates powerful engineered features:

1. **Engagement Features**
   - Total engagement score (sum of all activities)
   - Average engagement score
   - Engagement consistency (standard deviation)

2. **Risk Ratios**
   - Discussion to raised hands ratio
   - Resource usage to announcements ratio

3. **Risk Flags**
   - Low engagement flag (below 25th percentile)
   - High-risk combination (high absence + low engagement)

## 🤖 Model Selection

We evaluated three models and selected Random Forest as the best performer:

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 86.1% | 90.9% | 43.5% | 58.8% | 86.8% |
| Decision Tree | 91.1% | 81.8% | 78.3% | 80.0% | 86.6% |
| **Random Forest** | **93.1%** | **94.4%** | **73.9%** | **82.9%** | **92.1%** |

## 📈 Risk Classification

Risk scores are classified into three levels:

- **Low Risk (0.0 - 0.3)**: Students showing good engagement and academic progress
- **Medium Risk (0.3 - 0.7)**: Students showing some warning signs that merit monitoring
- **High Risk (0.7 - 1.0)**: Students requiring immediate intervention

## 💡 Key Findings & Insights

### 1. High Absence + Low Engagement = 100% Dropout Rate
Students with both high absence (>7 days) and low engagement have a 100% dropout rate.

**Recommendation**: Immediate intervention required for this combination.

### 2. Parent Involvement Impact
- Students whose parents don't respond to surveys: 21.1% dropout rate
- Students with involved parents: 13.1% dropout rate

**Recommendation**: Increase parent engagement through regular communication.

### 3. Grade Level Patterns
Grade 2 shows the highest dropout rate at 22.7%, suggesting early intervention is crucial.

**Recommendation**: Focus additional support resources on early grade levels.

### 4. Engagement Threshold
Students with average engagement below 36.5 have a 31.6% dropout rate.

**Recommendation**: Implement early warning system for engagement metrics.

## 🎯 Intervention Strategies

### High Risk Students (Score ≥ 0.7)
- **Immediate Action**: Schedule counseling within 48 hours
- **Parent Contact**: Immediate notification of parents/guardians
- **Personalized Plan**: Develop individualized intervention strategy
- **Daily Monitoring**: Track attendance and engagement daily

### Medium Risk Students (0.3 ≤ Score < 0.7)
- **Weekly Check-ins**: Regular monitoring and support
- **Activity Encouragement**: Promote participation in school activities
- **Academic Support**: Consider tutoring if needed
- **Progress Tracking**: Close monitoring of academic performance

### Low Risk Students (Score < 0.3)
- **Maintain Engagement**: Continue regular monitoring
- **Recognition**: Acknowledge achievements and progress
- **Peer Support**: Consider mentoring opportunities
- **Preventive Focus**: Maintain positive engagement patterns

## 📱 Using the Streamlit Application

### Dashboard Page
- View system-wide statistics
- Monitor risk distribution
- Access top high-risk students list
- Track overall system performance

### Upload & Predict Page
- Upload CSV files with student data
- Get instant risk predictions
- Download prediction results
- Batch processing capabilities

### Student Details Page
- Analyze individual students
- View risk assessment with visual gauge
- Understand key risk factors
- Get personalized recommendations

### Analytics Page
- Explore system performance metrics
- View actionable insights
- Analyze trends by grade level
- Monitor risk patterns over time

## 📋 File Formats

### Input CSV Format
```csv
gender,NationalITy,PlaceofBirth,StageID,GradeID,SectionID,Topic,Semester,Relation,raisedhands,VisITedResources,AnnouncementsView,Discussion,ParentAnsweringSurvey,ParentschoolSatisfaction,StudentAbsenceDays
M,Kuwait,Kuwait,HighSchool,G-12,A,Math,F,Father,65,80,45,70,Yes,Yes,Above-7
```

### Output Prediction Format
```csv
student_id,risk_score,risk_label,predicted_dropout
0,0.856,High,1
1,0.234,Low,0
2,0.567,Medium,0
```

## 🛠️ Technical Implementation

### Core Technologies
- **Python**: Primary programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Streamlit**: Web application framework
- **Plotly**: Interactive visualizations
- **Pickle**: Model serialization

### Model Architecture
- **Algorithm**: Random Forest Classifier
- **Features**: 27 engineered features
- **Training**: 80% train, 20% test split
- **Cross-validation**: Stratified sampling
- **Hyperparameters**: 15 estimators, max depth 5

## 📁 Project Structure

```
student-dropout-warning-system/
├── data/                          # Data files
├── models/                        # Trained models
├── predictions/                   # Prediction results
├── app.py                         # Streamlit web application
├── prediction_pipeline.py         # Main prediction pipeline
├── train_model_simple.py          # Model training script
├── feature_engineering_simple.py  # Feature engineering
├── data_exploration.py            # Data analysis
├── generate_predictions.py        # Generate all predictions
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🏆 Success Criteria Met

✅ **Catch as many dropout students as possible**: 73.9% recall rate
✅ **Keep false alarms reasonable**: 94.4% precision rate  
✅ **Model easy to explain**: Feature importance and explanations provided
✅ **Early detection**: Uses early semester engagement data
✅ **Real-world constraints**: Handles noisy and incomplete data
✅ **Advisor-friendly**: Streamlit interface for non-technical users

## 📞 Support

For technical support or questions about the system, please refer to the comprehensive documentation in the code files and comments throughout the project.

---

**Version**: 1.0.0  
**Last Updated**: 2024  
**Developed by**: Data Science Team
