import pandas as pd
import numpy as np
from pathlib import Path

# Import model classes to ensure they're available when unpickling
import sys
sys.path.append('.')
from train_model_simple import SimpleRandomForest, SimpleDecisionTree, SimpleLogisticRegression
from prediction_pipeline import DropoutPredictionPipeline

def generate_full_predictions():
    """Generate predictions for all students in the dataset"""
    
    print("Generating predictions for all students...")
    
    # Load the full cleaned dataset
    df_full = pd.read_csv('data/cleaned_student_data.csv')
    
    # Initialize pipeline
    pipeline = DropoutPredictionPipeline()
    
    # Make predictions for all students
    results, df_feat = pipeline.predict(df_full)
    
    print(f"Generated predictions for {len(results)} students")
    print(f"Risk score distribution:")
    print(results['risk_score'].describe())
    print(f"\nRisk label distribution:")
    print(results['risk_label'].value_counts())
    print(f"\nPredicted dropout distribution:")
    print(results['predicted_dropout'].value_counts())
    
    # Save predictions
    results.to_csv('predictions/student_predictions.csv', index=False)
    print(f"\nPredictions saved to predictions/student_predictions.csv")
    
    # Generate high-risk students list (top 20)
    high_risk_students = results[results['risk_label'] == 'High'].sort_values('risk_score', ascending=False).head(20)
    high_risk_students.to_csv('predictions/high_risk_students.csv', index=False)
    print(f"High-risk students saved to predictions/high_risk_students.csv")
    
    # Add explanations for high-risk students
    explanations = []
    for idx, row in high_risk_students.iterrows():
        student_idx = row['student_id']
        student_data = df_full.iloc[[student_idx]]
        explanation = pipeline.explain_prediction(student_data)
        explanations.append(explanation)
    
    # Save explanations
    explanations_df = pd.DataFrame(explanations)
    explanations_df.to_csv('predictions/high_risk_explanations.csv', index=False)
    print(f"High-risk explanations saved to predictions/high_risk_explanations.csv")
    
    return results, high_risk_students, explanations_df

def create_summary_report():
    """Create a summary report of predictions"""
    
    print("Creating summary report...")
    
    # Load predictions
    results = pd.read_csv('predictions/student_predictions.csv')
    
    # Calculate statistics
    total_students = len(results)
    high_risk_count = len(results[results['risk_label'] == 'High'])
    medium_risk_count = len(results[results['risk_label'] == 'Medium'])
    low_risk_count = len(results[results['risk_label'] == 'Low'])
    predicted_dropouts = results['predicted_dropout'].sum()
    
    # Create summary
    summary = {
        'total_students': int(total_students),
        'high_risk_students': int(high_risk_count),
        'medium_risk_students': int(medium_risk_count),
        'low_risk_students': int(low_risk_count),
        'predicted_dropouts': int(predicted_dropouts),
        'dropout_rate': float(predicted_dropouts / total_students),
        'high_risk_percentage': float(high_risk_count / total_students * 100),
        'average_risk_score': float(results['risk_score'].mean()),
        'max_risk_score': float(results['risk_score'].max()),
        'min_risk_score': float(results['risk_score'].min())
    }
    
    # Save summary
    import json
    with open('predictions/prediction_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("Summary Report:")
    print(f"Total Students: {summary['total_students']}")
    print(f"High Risk Students: {summary['high_risk_students']} ({summary['high_risk_percentage']:.1f}%)")
    print(f"Medium Risk Students: {summary['medium_risk_students']}")
    print(f"Low Risk Students: {summary['low_risk_students']}")
    print(f"Predicted Dropouts: {summary['predicted_dropouts']} ({summary['dropout_rate']:.1%})")
    print(f"Average Risk Score: {summary['average_risk_score']:.3f}")
    
    return summary

def generate_actionable_insights():
    """Generate actionable insights for advisors"""
    
    print("Generating actionable insights...")
    
    # Load data and predictions
    df_full = pd.read_csv('data/cleaned_student_data.csv')
    results = pd.read_csv('predictions/student_predictions.csv')
    
    # Merge for analysis
    analysis_df = df_full.copy()
    analysis_df['risk_score'] = results['risk_score']
    analysis_df['risk_label'] = results['risk_label']
    analysis_df['predicted_dropout'] = results['predicted_dropout']
    
    # Add engagement features
    numerical_cols = ['raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion']
    analysis_df['avg_engagement'] = analysis_df[numerical_cols].mean(axis=1)
    
    # Add grade level feature
    analysis_df['grade_level'] = analysis_df['GradeID'].str.extract(r'G-(\d+)').astype(int)
    
    insights = []
    
    # Insight 1: High absence + low engagement correlation
    high_absence_low_engagement = analysis_df[
        (analysis_df['StudentAbsenceDays'] == 'Above-7') & 
        (analysis_df['avg_engagement'] < analysis_df['avg_engagement'].quantile(0.25))
    ]
    
    insights.append({
        'insight': 'High Absence + Low Engagement',
        'description': f'Students with high absence (>7 days) and low engagement have {high_absence_low_engagement["predicted_dropout"].mean():.1%} dropout rate',
        'affected_students': len(high_absence_low_engagement),
        'recommendation': 'Immediate intervention required - schedule counseling sessions'
    })
    
    # Insight 2: Parent involvement impact
    parent_no_survey = analysis_df[analysis_df['ParentAnsweringSurvey'] == 'No']
    parent_yes_survey = analysis_df[analysis_df['ParentAnsweringSurvey'] == 'Yes']
    
    insights.append({
        'insight': 'Parent Involvement Impact',
        'description': f'Students whose parents didn\'t respond to surveys have {parent_no_survey["predicted_dropout"].mean():.1%} dropout rate vs {parent_yes_survey["predicted_dropout"].mean():.1%} for involved parents',
        'affected_students': len(parent_no_survey),
        'recommendation': 'Increase parent engagement through regular communication'
    })
    
    # Insight 3: Grade level patterns
    grade_risk = analysis_df.groupby('grade_level')['predicted_dropout'].mean().sort_values(ascending=False)
    highest_risk_grade = grade_risk.index[0]
    
    insights.append({
        'insight': 'Grade Level Risk Patterns',
        'description': f'Grade {highest_risk_grade} has the highest dropout rate at {grade_risk.iloc[0]:.1%}',
        'affected_students': len(analysis_df[analysis_df['grade_level'] == highest_risk_grade]),
        'recommendation': 'Focus additional support resources on this grade level'
    })
    
    # Insight 4: Engagement thresholds
    low_engagement_threshold = analysis_df['avg_engagement'].quantile(0.2)
    low_engagement_students = analysis_df[analysis_df['avg_engagement'] < low_engagement_threshold]
    
    insights.append({
        'insight': 'Engagement Threshold Alert',
        'description': f'Students with average engagement below {low_engagement_threshold:.1f} have {low_engagement_students["predicted_dropout"].mean():.1%} dropout rate',
        'affected_students': len(low_engagement_students),
        'recommendation': 'Implement early warning system for engagement metrics'
    })
    
    # Save insights
    insights_df = pd.DataFrame(insights)
    insights_df.to_csv('predictions/actionable_insights.csv', index=False)
    
    print("Actionable Insights:")
    for i, insight in enumerate(insights):
        print(f"\n{i+1}. {insight['insight']}")
        print(f"   {insight['description']}")
        print(f"   Affected Students: {insight['affected_students']}")
        print(f"   Recommendation: {insight['recommendation']}")
    
    return insights_df

if __name__ == "__main__":
    # Create predictions directory if it doesn't exist
    Path('predictions').mkdir(exist_ok=True)
    
    # Generate predictions
    results, high_risk, explanations = generate_full_predictions()
    
    # Create summary report
    summary = create_summary_report()
    
    # Generate actionable insights
    insights = generate_actionable_insights()
    
    print("\n" + "="*50)
    print("PREDICTION GENERATION COMPLETE")
    print("="*50)
    print("Files generated:")
    print("- predictions/student_predictions.csv")
    print("- predictions/high_risk_students.csv")
    print("- predictions/high_risk_explanations.csv")
    print("- predictions/prediction_summary.json")
    print("- predictions/actionable_insights.csv")
