import pandas as pd
import numpy as np
from pathlib import Path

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
    
    # 4. Simple Categorical Encodings (using pandas factorize)
    categorical_cols = ['NationalITy', 'PlaceofBirth', 'StageID', 'GradeID', 
                       'SectionID', 'Topic', 'Relation']
    
    for col in categorical_cols:
        df_feat[f'{col}_encoded'], _ = pd.factorize(df_feat[col])
    
    # 5. Risk Features
    # Low engagement flag (below 25th percentile)
    engagement_threshold = df_feat['avg_engagement'].quantile(0.25)
    df_feat['low_engagement'] = (df_feat['avg_engagement'] < engagement_threshold).astype(int)
    
    # High absence + low engagement (high risk combination)
    df_feat['high_risk_combo'] = ((df_feat['high_absence'] == 1) & 
                                 (df_feat['low_engagement'] == 1)).astype(int)
    
    # 6. Grade Level Features
    # Extract numeric grade from GradeID
    df_feat['grade_level'] = df_feat['GradeID'].str.extract(r'G-(\d+)').astype(int)
    
    # Grade level categories
    df_feat['elementary'] = (df_feat['grade_level'] <= 6).astype(int)
    df_feat['middle_school'] = ((df_feat['grade_level'] >= 7) & (df_feat['grade_level'] <= 9)).astype(int)
    df_feat['high_school'] = (df_feat['grade_level'] >= 10).astype(int)
    
    return df_feat

def prepare_data_for_modeling(df_path):
    """Prepare data for machine learning modeling"""
    
    # Load cleaned data
    df = pd.read_csv(df_path)
    
    # Create features
    df_feat = create_features(df)
    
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
    
    # Simple train-test split (80-20)
    np.random.seed(42)
    mask = np.random.rand(len(df)) < 0.8
    
    X_train = X[mask]
    X_test = X[~mask]
    y_train = y[mask]
    y_test = y[~mask]
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Dropout rate - Train: {y_train.mean():.2%}, Test: {y_test.mean():.2%}")
    
    # Simple normalization (manual z-score)
    numerical_for_scaling = [
        'raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion',
        'total_engagement', 'avg_engagement', 'engagement_consistency',
        'discussion_ratio', 'resource_announcement_ratio', 'grade_level'
    ]
    
    # Calculate mean and std from training data
    means = X_train[numerical_for_scaling].mean()
    stds = X_train[numerical_for_scaling].std()
    
    # Apply normalization
    X_train[numerical_for_scaling] = (X_train[numerical_for_scaling] - means) / stds
    X_test[numerical_for_scaling] = (X_test[numerical_for_scaling] - means) / stds
    
    # Save normalization parameters
    normalization_params = {'means': means, 'stds': stds}
    
    return X_train, X_test, y_train, y_test, feature_cols, normalization_params

if __name__ == "__main__":
    # Prepare data
    X_train, X_test, y_train, y_test, feature_cols, norm_params = prepare_data_for_modeling(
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
    
    # Save processed data
    X_train.to_csv('data/X_train.csv', index=False)
    X_test.to_csv('data/X_test.csv', index=False)
    y_train.to_csv('data/y_train.csv', index=False)
    y_test.to_csv('data/y_test.csv', index=False)
    
    # Save normalization parameters
    import json
    with open('data/normalization_params.json', 'w') as f:
        json.dump({k: v.to_dict() for k, v in norm_params.items()}, f)
    
    print("Feature columns saved to data/feature_columns.txt")
    print("Processed data saved to CSV files")
    print("Normalization parameters saved to data/normalization_params.json")
