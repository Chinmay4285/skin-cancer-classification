"""
Skin Cancer Classification Pipeline - Step 3: Feature Engineering

WHY THIS MATTERS:
Feature engineering bridges the gap between raw clinical data and ML model performance.
For medical data, domain-informed features capture clinical knowledge (e.g., ABCDE criteria)
and improve both accuracy and interpretability.

APPROACH:
1. Clinical domain features (ABCDE score, risk indices)
2. Interaction features (age × sun exposure, diameter × asymmetry)
3. Statistical transformations (log, polynomial, binning)
4. Encoding categorical variables
5. Feature scaling for model compatibility

These features serve different purposes:
- Logistic Regression: Benefits from linear combinations and polynomial terms
- XGBoost: Benefits from raw features + domain features (handles interactions automatically)
- RNN: Needs sequential representation of patient timeline/feature evolution
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def engineer_features(df):
    """
    Create clinical and statistical features for multi-model pipeline
    """
    df_engineered = df.copy()

    print("\n" + "=" * 80)
    print("STEP 1: CLINICAL DOMAIN FEATURES")
    print("=" * 80)

    # 1. ABCDE Melanoma Risk Score (0-100 scale)
    # Weighted sum of ABCDE criteria following dermatology guidelines
    df_engineered['abcde_score'] = (
        df['asymmetry'] * 15 +
        df['border_irregular'] * 15 +
        df['color_variation'] * 10 +
        (df['diameter_mm'] > 6).astype(int) * 25 +
        df['evolution'] * 35
    )
    print(f"[CREATED] abcde_score: Weighted melanoma risk (0-100)")
    print(f"  Mean: {df_engineered['abcde_score'].mean():.2f}, Std: {df_engineered['abcde_score'].std():.2f}")

    # 2. High-risk lesion flag (ABCDE score > 50)
    df_engineered['high_risk_lesion'] = (df_engineered['abcde_score'] > 50).astype(int)
    print(f"[CREATED] high_risk_lesion: Binary flag for ABCDE > 50")
    print(f"  High risk cases: {df_engineered['high_risk_lesion'].sum()} ({df_engineered['high_risk_lesion'].sum()/len(df)*100:.1f}%)")

    # 3. Diameter category (clinical guideline: <6mm, 6-10mm, >10mm)
    df_engineered['diameter_category'] = pd.cut(
        df['diameter_mm'],
        bins=[0, 6, 10, 100],
        labels=[0, 1, 2]  # 0=small, 1=medium, 2=large
    ).astype(int)
    print(f"[CREATED] diameter_category: Lesion size categories (0=<6mm, 1=6-10mm, 2=>10mm)")

    # 4. Age risk category (melanoma risk increases with age)
    df_engineered['age_category'] = pd.cut(
        df['age'],
        bins=[0, 40, 60, 100],
        labels=[0, 1, 2]  # 0=young, 1=middle, 2=elderly
    ).astype(int)
    print(f"[CREATED] age_category: Age-based risk (0=<40, 1=40-60, 2=>60)")

    # 5. Sun exposure risk (high > 2000 hours lifetime)
    df_engineered['high_sun_exposure'] = (df['sun_exposure_hours'] > 2000).astype(int)
    print(f"[CREATED] high_sun_exposure: Lifetime UV exposure flag")

    # 6. Combined genetic + environmental risk
    df_engineered['genetic_env_risk'] = (
        df['family_history'] + df_engineered['high_sun_exposure']
    )
    print(f"[CREATED] genetic_env_risk: Family history + sun exposure combo")

    print("\n" + "=" * 80)
    print("STEP 2: INTERACTION FEATURES")
    print("=" * 80)

    # Capture non-linear relationships between features
    # These are especially important for logistic regression

    # 7. Age × Sun exposure (cumulative damage over time)
    df_engineered['age_sun_interaction'] = (
        df['age'] * np.log1p(df['sun_exposure_hours'])
    )
    print(f"[CREATED] age_sun_interaction: Age × log(sun exposure)")

    # 8. Diameter × Asymmetry (larger asymmetric lesions are higher risk)
    df_engineered['diameter_asymmetry'] = df['diameter_mm'] * df['asymmetry']
    print(f"[CREATED] diameter_asymmetry: Size × asymmetry interaction")

    # 9. Color × Border (irregular borders with multiple colors)
    df_engineered['color_border'] = df['color_variation'] * df['border_irregular']
    print(f"[CREATED] color_border: Color variety × border irregularity")

    # 10. Symptom severity (bleeding is more serious than itching)
    df_engineered['symptom_severity'] = df['bleeding'] * 2 + df['itching']
    print(f"[CREATED] symptom_severity: Weighted symptom score")

    print("\n" + "=" * 80)
    print("STEP 3: STATISTICAL TRANSFORMATIONS")
    print("=" * 80)

    # 11. Log-transformed sun exposure (right-skewed distribution)
    df_engineered['log_sun_exposure'] = np.log1p(df['sun_exposure_hours'])
    print(f"[CREATED] log_sun_exposure: Log transform for skewed distribution")

    # 12. Age squared (non-linear age effects)
    df_engineered['age_squared'] = df['age'] ** 2
    print(f"[CREATED] age_squared: Quadratic age term")

    # 13. Diameter squared
    df_engineered['diameter_squared'] = df['diameter_mm'] ** 2
    print(f"[CREATED] diameter_squared: Quadratic size term")

    # 14. Total clinical features (count of concerning features)
    df_engineered['total_risk_factors'] = (
        (df['asymmetry'] > 0).astype(int) +
        (df['border_irregular'] > 0).astype(int) +
        (df['color_variation'] > 2).astype(int) +
        (df['diameter_mm'] > 6).astype(int) +
        df['evolution'] +
        df['family_history'] +
        df['bleeding'] +
        (df_engineered['high_sun_exposure'])
    )
    print(f"[CREATED] total_risk_factors: Count of risk flags (0-8)")

    print("\n" + "=" * 80)
    print("STEP 4: ENCODE CATEGORICAL VARIABLES")
    print("=" * 80)

    # Encode categorical variables
    # Sex
    df_engineered['sex_encoded'] = LabelEncoder().fit_transform(df['sex'])
    print(f"[ENCODED] sex: M/F -> 0/1")

    # Skin type (Fitzpatrick scale I-VI)
    skin_type_map = {'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6}
    df_engineered['skin_type_encoded'] = df['skin_type'].map(skin_type_map)
    print(f"[ENCODED] skin_type: I-VI -> 1-6 (ordered)")

    # Location - one-hot encoding (nominal variable)
    location_dummies = pd.get_dummies(df['location'], prefix='location')
    df_engineered = pd.concat([df_engineered, location_dummies], axis=1)
    print(f"[ENCODED] location: One-hot encoding for {len(location_dummies.columns)} categories")

    print("\n" + "=" * 80)
    print("STEP 5: CREATE MODEL-SPECIFIC FEATURE SETS")
    print("=" * 80)

    # Define feature groups for different models
    # Keep original features
    original_features = [
        'age', 'sex_encoded', 'skin_type_encoded', 'asymmetry', 'border_irregular',
        'color_variation', 'diameter_mm', 'evolution', 'family_history',
        'sun_exposure_hours', 'previous_lesions', 'itching', 'bleeding',
        'elevation', 'texture_irregular'
    ]

    # Engineered features
    engineered_features = [
        'abcde_score', 'high_risk_lesion', 'diameter_category', 'age_category',
        'high_sun_exposure', 'genetic_env_risk', 'age_sun_interaction',
        'diameter_asymmetry', 'color_border', 'symptom_severity',
        'log_sun_exposure', 'age_squared', 'diameter_squared', 'total_risk_factors'
    ]

    # Location features
    location_features = [col for col in df_engineered.columns if col.startswith('location_')]

    # All features combined
    all_features = original_features + engineered_features + location_features

    print(f"\n[FEATURE GROUPS]")
    print(f"  Original features: {len(original_features)}")
    print(f"  Engineered features: {len(engineered_features)}")
    print(f"  Location features: {len(location_features)}")
    print(f"  Total features: {len(all_features)}")

    # Store feature names as metadata
    df_engineered.attrs['original_features'] = original_features
    df_engineered.attrs['engineered_features'] = engineered_features
    df_engineered.attrs['location_features'] = location_features
    df_engineered.attrs['all_features'] = all_features

    print("\n" + "=" * 80)
    print("STEP 6: FEATURE SCALING")
    print("=" * 80)

    # Scale numerical features for models that require it (Logistic Regression, Neural Networks)
    # XGBoost doesn't require scaling, but we'll create scaled versions for consistency

    scaler = StandardScaler()

    # Create scaled version of features
    df_scaled = df_engineered.copy()
    df_scaled[all_features] = scaler.fit_transform(df_engineered[all_features])

    print(f"[SCALED] All {len(all_features)} features using StandardScaler")
    print(f"  Method: z-score normalization (mean=0, std=1)")

    # Save scaler for later use
    import joblib
    joblib.dump(scaler, 'scaler.pkl')
    print(f"  Saved scaler to: scaler.pkl")

    print("\n" + "=" * 80)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 80)

    print(f"\nTotal features created: {len(all_features)}")
    print(f"Dataset shape: {df_engineered.shape}")

    print(f"\nFeature statistics (engineered features):")
    for feat in engineered_features[:5]:  # Show first 5
        print(f"  {feat}: mean={df_engineered[feat].mean():.3f}, std={df_engineered[feat].std():.3f}")

    return df_engineered, df_scaled, scaler

if __name__ == "__main__":
    print("=" * 80)
    print("SKIN CANCER CLASSIFICATION - FEATURE ENGINEERING")
    print("=" * 80)

    # Load cleaned data
    print("\nLoading cleaned data...")
    df_clean = pd.read_csv('data_cleaned_skin_cancer.csv')
    print(f"Loaded {len(df_clean)} patient records with {df_clean.shape[1]} features")

    # Engineer features
    df_engineered, df_scaled, scaler = engineer_features(df_clean)

    # Save engineered data
    df_engineered.to_csv('data_engineered_skin_cancer.csv', index=False)
    df_scaled.to_csv('data_scaled_skin_cancer.csv', index=False)

    print("\n[SUCCESS] Feature-engineered data saved to: data_engineered_skin_cancer.csv")
    print("[SUCCESS] Scaled data saved to: data_scaled_skin_cancer.csv")

    # Display sample
    print("\n" + "=" * 80)
    print("ENGINEERED DATA SAMPLE (first 5 rows, selected features)")
    print("=" * 80)

    sample_cols = ['patient_id', 'age', 'abcde_score', 'high_risk_lesion',
                   'total_risk_factors', 'age_sun_interaction', 'diagnosis']
    print(df_engineered[sample_cols].head())

    print("\n[SUCCESS] Feature engineering complete!")
    print("Next step: Run 04_model_logistic_regression.py")
