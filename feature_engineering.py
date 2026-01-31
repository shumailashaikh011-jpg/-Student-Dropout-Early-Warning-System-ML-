import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

def create_features(df):
    """Create engineered features for the dropout prediction model"""
    
    # Make a copy to avoid modifying original data
    df_feat = df.copy()
    
    # 1. Engagement Features
    numerical_cols = ['raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion']
    
    # Total engagement score
    df_feat['total_engagement'] = df_feat[numerical_cols].sum(axis=1)
    
    # Average engagement score
    df_feat['avg_engagement'] = df_feat[numerical_cols].mean(axis=1)
    
    # Engagement consistency (standard deviation across activities)
    df_feat['engagement_consistency'] = df_feat[numerical_cols].std(axis=1)
    
    # 2. Binary Encodings
    df_feat['is_male'] = (df_feat['gender'] == 'M').astype(int)
    df_feat['parent_survey_yes'] = (df_feat['ParentAnsweringSurvey'] == 'Yes').astype(int)
    df_feat['parent_satisfaction_good'] = (df_feat['ParentschoolSatisfaction'] == 'Good').astype(int)
    df_feat['high_absence'] = (df_feat['StudentAbsenceDays'] == 'Above-7').astype(int)
    df_feat['first_semester'] = (df_feat['Semester'] == 'F').astype(int)
    
    # 3. Risk Ratios
    # Discussion to raised hands ratio (participation vs initiative)
    df_feat['discussion_ratio'] = df_feat['Discussion'] / (df_feat['raisedhands'] + 1)
    
    # Resource usage to announcements ratio
    df_feat['resource_announcement_ratio'] = df_feat['VisITedResources'] / (df_feat['AnnouncementsView'] + 1)
    
    # 4. Categorical Encodings
    le_dict = {}
    
    # Encode categorical variables
    categorical_cols = ['NationalITy', 'PlaceofBirth', 'StageID', 'GradeID', 
                       'SectionID', 'Topic', 'Relation']
    
    for col in categorical_cols:
        le = LabelEncoder()
        df_feat[f'{col}_encoded'] = le.fit_transform(df_feat[col])
        le_dict[col] = le
    
    # 5. Risk Features
    # Low engagement flag (below 25th percentile)
    engagement_threshold = df_feat['avg_engagement'].quantile(0.25)
    df_feat['low_engagement'] = (df_feat['avg_engagement'] < engagement_threshold).astype(int)
    
    # High absence + low engagement (high risk combination)
    df_feat['high_risk_combo'] = ((df_feat['high_absence'] == 1) & 
                                 (df_feat['low_engagement'] == 1)).astype(int)
    
    # 6. Grade Level Features
    # Extract numeric grade from GradeID
    df_feat['grade_level'] = df_feat['GradeID'].str.extract('G-(\d+)').astype(int)
    
    # Grade level categories
    df_feat['elementary'] = (df_feat['grade_level'] <= 6).astype(int)
    df_feat['middle_school'] = ((df_feat['grade_level'] >= 7) & (df_feat['grade_level'] <= 9)).astype(int)
    df_feat['high_school'] = (df_feat['grade_level'] >= 10).astype(int)
    
    return df_feat, le_dict

def prepare_data_for_modeling(df_path):
    """Prepare data for machine learning modeling"""
    
    # Load cleaned data
    df = pd.read_csv(df_path)
    
    # Create features
    df_feat, le_dict = create_features(df)
    
    # Define feature columns for modeling
    feature_cols = [
        # Numerical engagement features
        'raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion',
        'total_engagement', 'avg_engagement', 'engagement_consistency',
        
        # Binary features
        'is_male', 'parent_survey_yes', 'parent_satisfaction_good', 
        'high_absence', 'first_semester',
        
        # Risk ratios
        'discussion_ratio', 'resource_announcement_ratio',
        
        # Encoded categorical features
        'NationalITy_encoded', 'PlaceofBirth_encoded', 'StageID_encoded',
        'GradeID_encoded', 'SectionID_encoded', 'Topic_encoded', 'Relation_encoded',
        
        # Grade level features
        'grade_level', 'elementary', 'middle_school', 'high_school',
        
        # Risk flags
        'low_engagement', 'high_risk_combo'
    ]
    
    # Prepare X and y
    X = df_feat[feature_cols]
    y = df_feat['is_dropout']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale numerical features
    scaler = StandardScaler()
    
    # Identify numerical columns for scaling
    numerical_for_scaling = [
        'raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion',
        'total_engagement', 'avg_engagement', 'engagement_consistency',
        'discussion_ratio', 'resource_announcement_ratio', 'grade_level'
    ]
    
    X_train[numerical_for_scaling] = scaler.fit_transform(X_train[numerical_for_scaling])
    X_test[numerical_for_scaling] = scaler.transform(X_test[numerical_for_scaling])
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Dropout rate - Train: {y_train.mean():.2%}, Test: {y_test.mean():.2%}")
    
    return X_train, X_test, y_train, y_test, feature_cols, scaler, le_dict

if __name__ == "__main__":
    # Prepare data
    X_train, X_test, y_train, y_test, feature_cols, scaler, le_dict = prepare_data_for_modeling(
        'data/cleaned_student_data.csv'
    )
    
    print("\nFeature columns for modeling:")
    for i, col in enumerate(feature_cols, 1):
        print(f"{i:2d}. {col}")
    
    print(f"\nTotal features: {len(feature_cols)}")
    
    # Save feature columns for later use
    with open('data/feature_columns.txt', 'w') as f:
        for col in feature_cols:
            f.write(f"{col}\n")
    
    print("Feature columns saved to data/feature_columns.txt")
