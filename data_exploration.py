import pandas as pd
import numpy as np
from pathlib import Path

# Load data
data_path = Path("data/xAPI-Edu-Data.csv")
df = pd.read_csv(data_path)

print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nFirst few rows:")
print(df.head())

print("\nDataset Info:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nClass distribution:")
print(df['Class'].value_counts())

# Create dropout target (L = Low performance = potential dropout)
df['is_dropout'] = (df['Class'] == 'L').astype(int)
print("\nDropout distribution:")
print(df['is_dropout'].value_counts())
print(f"Dropout rate: {df['is_dropout'].mean():.2%}")

# Numerical features analysis
numerical_cols = ['raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion']
print("\nNumerical features statistics:")
print(df[numerical_cols].describe())

# Engagement score
df['engagement_score'] = df[numerical_cols].mean(axis=1)
print("\nEngagement score by class:")
print(df.groupby('Class')['engagement_score'].describe())

# Save cleaned dataset
df.to_csv('data/cleaned_student_data.csv', index=False)
print("\nCleaned dataset saved to data/cleaned_student_data.csv")
print(f"Final dataset shape: {df.shape}")
