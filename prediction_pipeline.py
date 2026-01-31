import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path

# Import model classes to ensure they're available when unpickling
import sys
sys.path.append('.')
from train_model_simple import SimpleRandomForest, SimpleDecisionTree, SimpleLogisticRegression

class DropoutPredictionPipeline:
    def __init__(self, model_path='models/dropout_model.pkl', 
                 model_info_path='models/model_info.json',
                 norm_params_path='data/normalization_params.json',
                 feature_columns_path='data/feature_columns.txt'):
        """
        Initialize the prediction pipeline with saved model and parameters
        """
        self.model = self.load_model(model_path)
        self.model_info = self.load_json(model_info_path)
        self.norm_params = self.load_json(norm_params_path)
        self.feature_columns = self.load_feature_columns(feature_columns_path)
        
        # Convert normalization parameters back to pandas Series
        self.norm_means = pd.Series(self.norm_params['means'])
        self.norm_stds = pd.Series(self.norm_params['stds'])
    
    def load_model(self, path):
        """Load the trained model"""
        with open(path, 'rb') as f:
            return pickle.load(f)
    
    def load_json(self, path):
        """Load JSON configuration"""
        with open(path, 'r') as f:
            return json.load(f)
    
    def load_feature_columns(self, path):
        """Load feature column names"""
        with open(path, 'r') as f:
            return [line.strip() for line in f.readlines()]
    
    def create_features(self, df):
        """Create engineered features for prediction"""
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
        
        # 4. Categorical Encodings (using pandas factorize)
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
    
    def normalize_features(self, df):
        """Normalize numerical features using saved parameters"""
        df_norm = df.copy()
        
        numerical_for_scaling = [
            'raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion',
            'total_engagement', 'avg_engagement', 'engagement_consistency',
            'discussion_ratio', 'resource_announcement_ratio', 'grade_level'
        ]
        
        # Apply normalization
        for col in numerical_for_scaling:
            if col in df_norm.columns:
                df_norm[col] = (df_norm[col] - self.norm_means[col]) / self.norm_stds[col]
        
        return df_norm
    
    def predict(self, df):
        """
        Make predictions on new data
        
        Args:
            df: DataFrame with student data
            
        Returns:
            DataFrame with predictions and risk scores
        """
        # Create features
        df_feat = self.create_features(df)
        
        # Normalize features
        df_norm = self.normalize_features(df_feat)
        
        # Select features for prediction
        X = df_norm[self.feature_columns]
        
        # Make predictions
        probabilities = self.model.predict_proba(X.values)
        predictions = self.model.predict(X.values)
        
        # Create results DataFrame
        results = pd.DataFrame({
            'student_id': df.index if 'student_id' not in df.columns else df['student_id'],
            'risk_score': probabilities[:, 1],
            'predicted_dropout': predictions
        })
        
        # Add risk labels
        results['risk_label'] = pd.cut(
            results['risk_score'],
            bins=[0, 0.3, 0.7, 1.0],
            labels=['Low', 'Medium', 'High']
        )
        
        return results, df_feat
    
    def get_feature_importance(self, df, top_n=10):
        """
        Get feature importance for a specific student or group
        
        Args:
            df: DataFrame with student data
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        # Create features and normalize
        df_feat = self.create_features(df)
        df_norm = self.normalize_features(df_feat)
        X = df_norm[self.feature_columns]
        
        # For Random Forest, get feature importance from trees
        if hasattr(self.model, 'trees'):
            # Simple feature importance based on how often features are used in splits
            feature_importance = np.zeros(len(self.feature_columns))
            
            for tree in self.model.trees:
                importance = self._get_tree_feature_importance(tree.tree, len(self.feature_columns))
                feature_importance += importance
            
            feature_importance /= len(self.model.trees)
        else:
            # For other models, use absolute weights as importance
            if hasattr(self.model, 'weights'):
                feature_importance = np.abs(self.model.weights)
            else:
                feature_importance = np.ones(len(self.feature_columns))
        
        # Create importance DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def _get_tree_feature_importance(self, node, n_features, importance=None):
        """Recursively calculate feature importance for a single tree"""
        if importance is None:
            importance = np.zeros(n_features)
        
        if not node.get('is_leaf', True):
            feature_idx = node['feature']
            importance[feature_idx] += 1
            
            # Recursively process children
            if 'left' in node:
                self._get_tree_feature_importance(node['left'], n_features, importance)
            if 'right' in node:
                self._get_tree_feature_importance(node['right'], n_features, importance)
        
        return importance
    
    def explain_prediction(self, student_data, top_n=5):
        """
        Explain why a specific student is predicted as dropout risk
        
        Args:
            student_data: DataFrame with single student data
            top_n: Number of top reasons to return
            
        Returns:
            Dictionary with explanation
        """
        # Make prediction
        results, df_feat = self.predict(student_data)
        
        # Get feature importance
        importance = self.get_feature_importance(student_data, top_n)
        
        # Get student's actual feature values
        student_features = df_feat[self.feature_columns].iloc[0]
        
        # Create explanation
        explanation = {
            'student_id': results['student_id'].iloc[0],
            'risk_score': results['risk_score'].iloc[0],
            'risk_label': results['risk_label'].iloc[0],
            'predicted_dropout': results['predicted_dropout'].iloc[0],
            'top_reasons': []
        }
        
        for _, row in importance.iterrows():
            feature = row['feature']
            importance_score = row['importance']
            feature_value = student_features[feature]
            
            explanation['top_reasons'].append({
                'feature': feature,
                'value': feature_value,
                'importance': importance_score,
                'description': self._get_feature_description(feature, feature_value)
            })
        
        return explanation
    
    def _get_feature_description(self, feature, value):
        """Get human-readable description of feature value"""
        descriptions = {
            'avg_engagement': f"Average engagement score: {value:.1f}",
            'high_absence': "High absence" if value == 1 else "Low absence",
            'parent_survey_yes': "Parents responded to survey" if value == 1 else "Parents didn't respond to survey",
            'parent_satisfaction_good': "Parents satisfied with school" if value == 1 else "Parents not satisfied with school",
            'low_engagement': "Low engagement" if value == 1 else "Normal/high engagement",
            'high_risk_combo': "High risk combination (high absence + low engagement)" if value == 1 else "Normal risk profile",
            'raisedhands': f"Raised hands count: {value:.0f}",
            'VisITedResources': f"Resources visited: {value:.0f}",
            'AnnouncementsView': f"Announcements viewed: {value:.0f}",
            'Discussion': f"Discussion participation: {value:.0f}"
        }
        
        return descriptions.get(feature, f"{feature}: {value}")

def test_pipeline():
    """Test the prediction pipeline"""
    print("Testing Dropout Prediction Pipeline...")
    
    # Initialize pipeline
    pipeline = DropoutPredictionPipeline()
    
    # Load test data
    df_test = pd.read_csv('data/X_test.csv')
    y_test = pd.read_csv('data/y_test.csv').values.flatten()
    
    # Load original test data for feature creation
    df_original = pd.read_csv('data/cleaned_student_data.csv').iloc[len(df_test):]
    
    print(f"Testing on {len(df_original)} samples...")
    
    # Make predictions
    results, df_feat = pipeline.predict(df_original)
    
    print(f"Predictions shape: {results.shape}")
    print(f"Risk score distribution:")
    print(results['risk_score'].describe())
    print(f"Risk label distribution:")
    print(results['risk_label'].value_counts())
    
    # Test explanation for first student
    if len(df_original) > 0:
        first_student = df_original.iloc[[0]]
        explanation = pipeline.explain_prediction(first_student)
        
        print(f"\nExplanation for student {explanation['student_id']}:")
        print(f"Risk Score: {explanation['risk_score']:.3f}")
        print(f"Risk Label: {explanation['risk_label']}")
        print(f"Predicted Dropout: {explanation['predicted_dropout']}")
        print("Top reasons:")
        for i, reason in enumerate(explanation['top_reasons'], 1):
            print(f"{i}. {reason['description']}")
    
    return pipeline, results

if __name__ == "__main__":
    # Test the pipeline
    pipeline, results = test_pipeline()
    
    # Save sample predictions
    results.to_csv('predictions/sample_predictions.csv', index=False)
    print("\nSample predictions saved to predictions/sample_predictions.csv")
