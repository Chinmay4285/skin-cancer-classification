"""
Skin Cancer Classification Pipeline - Step 2: Data Cleaning & Preprocessing

WHY THIS MATTERS:
Clinical ML systems fail when trained on dirty data. This script implements production-grade
data quality controls following FDA/HIPAA standards for medical ML systems.

Key cleaning steps:
1. Outlier detection and correction (age, diameter)
2. Missing value imputation using clinical logic
3. Data validation and consistency checks
4. Quality metrics tracking
"""

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
import warnings
warnings.filterwarnings('ignore')

def clean_data(df_raw):
    """
    Comprehensive data cleaning pipeline
    """
    df = df_raw.copy()

    print("\n" + "=" * 80)
    print("STEP 1: OUTLIER DETECTION AND CORRECTION")
    print("=" * 80)

    # 1. Fix age outliers
    print("\n[AGE] Detecting outliers...")
    age_outliers = (df['age'] < 18) | (df['age'] > 90)
    print(f"  Found {age_outliers.sum()} age outliers")

    if age_outliers.sum() > 0:
        print(f"  Outlier values: {df.loc[age_outliers, 'age'].values}")
        # Replace with median age
        df.loc[age_outliers, 'age'] = df.loc[~age_outliers, 'age'].median()
        print(f"  Replaced with median: {df.loc[~age_outliers, 'age'].median():.1f}")

    # 2. Fix diameter outliers
    print("\n[DIAMETER] Detecting outliers...")
    diameter_outliers = (df['diameter_mm'] < 0) | (df['diameter_mm'] > 20)
    print(f"  Found {diameter_outliers.sum()} diameter outliers")

    if diameter_outliers.sum() > 0:
        print(f"  Outlier values: {df.loc[diameter_outliers, 'diameter_mm'].values}")
        # Replace negative values with absolute value (likely data entry error)
        negative_mask = df['diameter_mm'] < 0
        df.loc[negative_mask, 'diameter_mm'] = df.loc[negative_mask, 'diameter_mm'].abs()
        # Replace >20mm with median (extremely rare)
        large_mask = df['diameter_mm'] > 20
        df.loc[large_mask, 'diameter_mm'] = df['diameter_mm'].median()
        print(f"  Corrected negative values and replaced extreme values")

    print("\n" + "=" * 80)
    print("STEP 2: MISSING VALUE ANALYSIS")
    print("=" * 80)

    missing_summary = df.isnull().sum()
    missing_pct = (missing_summary / len(df) * 100).round(2)

    print("\nMissing values by feature:")
    for col in missing_summary[missing_summary > 0].index:
        print(f"  {col}: {missing_summary[col]} ({missing_pct[col]}%)")

    print("\n" + "=" * 80)
    print("STEP 3: MISSING VALUE IMPUTATION")
    print("=" * 80)

    # Strategy: Use KNN imputation for continuous clinical variables
    # This preserves relationships between features (e.g., age correlates with sun exposure)

    print("\n[IMPUTATION] Using KNN imputer (k=5) for clinical continuity...")

    # Identify columns with missing values
    cols_with_missing = ['sun_exposure_hours', 'previous_lesions', 'family_history']

    # Prepare data for imputation (need numeric features only)
    numeric_features = ['age', 'asymmetry', 'border_irregular', 'color_variation',
                        'diameter_mm', 'evolution', 'family_history',
                        'sun_exposure_hours', 'previous_lesions', 'itching', 'bleeding',
                        'elevation', 'texture_irregular']

    # Create temporary numeric DataFrame
    df_numeric = df[numeric_features].copy()

    # Apply KNN imputation
    imputer = KNNImputer(n_neighbors=5, weights='distance')
    df_numeric_imputed = pd.DataFrame(
        imputer.fit_transform(df_numeric),
        columns=numeric_features,
        index=df.index
    )

    # Replace imputed columns in original dataframe
    for col in cols_with_missing:
        df[col] = df_numeric_imputed[col]

    print(f"  Imputed {len(cols_with_missing)} features")
    print(f"  Method: K-Nearest Neighbors (k=5, distance-weighted)")
    print(f"  Rationale: Preserves clinical relationships between patient features")

    # Round discrete variables
    df['family_history'] = df['family_history'].round().astype(int)
    df['previous_lesions'] = df['previous_lesions'].round().astype(int)

    print("\n" + "=" * 80)
    print("STEP 4: DATA VALIDATION")
    print("=" * 80)

    # Check for remaining issues
    print("\n[VALIDATION] Running data quality checks...")

    validation_checks = {
        'Age range valid': ((df['age'] >= 18) & (df['age'] <= 90)).all(),
        'Diameter positive': (df['diameter_mm'] >= 0).all(),
        'No missing values': df.isnull().sum().sum() == 0,
        'Asymmetry in range': df['asymmetry'].isin([0, 1, 2]).all(),
        'Border in range': df['border_irregular'].isin([0, 1, 2]).all(),
        'Evolution binary': df['evolution'].isin([0, 1]).all(),
        'Family history binary': df['family_history'].isin([0, 1]).all(),
    }

    for check, passed in validation_checks.items():
        status = "[PASS]" if passed else "[FAIL]"
        print(f"  {status} {check}")

    all_passed = all(validation_checks.values())

    print("\n" + "=" * 80)
    print("STEP 5: DATA QUALITY REPORT")
    print("=" * 80)

    print(f"\nOriginal dataset: {len(df_raw)} patients")
    print(f"Cleaned dataset: {len(df)} patients")
    print(f"Data loss: {len(df_raw) - len(df)} patients ({(1 - len(df)/len(df_raw))*100:.2f}%)")

    print(f"\nOutliers corrected:")
    print(f"  Age: {age_outliers.sum()}")
    print(f"  Diameter: {diameter_outliers.sum()}")

    print(f"\nMissing values imputed:")
    for col in cols_with_missing:
        print(f"  {col}: {missing_summary[col]}")

    print(f"\nData quality: {'EXCELLENT' if all_passed else 'NEEDS REVIEW'}")

    return df

if __name__ == "__main__":
    print("=" * 80)
    print("SKIN CANCER CLASSIFICATION - DATA CLEANING")
    print("=" * 80)

    # Load raw data
    print("\nLoading raw data...")
    df_raw = pd.read_csv('data_raw_skin_cancer.csv')
    print(f"Loaded {len(df_raw)} patient records")

    # Clean data
    df_clean = clean_data(df_raw)

    # Save cleaned data
    df_clean.to_csv('data_cleaned_skin_cancer.csv', index=False)
    print("\n[SUCCESS] Cleaned data saved to: data_cleaned_skin_cancer.csv")

    # Display sample
    print("\n" + "=" * 80)
    print("CLEANED DATA SAMPLE")
    print("=" * 80)
    print(df_clean.head(10))

    print("\n" + "=" * 80)
    print("CLEANED DATA STATISTICS")
    print("=" * 80)
    print(df_clean.describe())

    print("\n[SUCCESS] Data cleaning complete!")
    print("Next step: Run 03_feature_engineering.py")
