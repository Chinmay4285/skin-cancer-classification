"""
Skin Cancer Classification Pipeline - Step 1: Data Acquisition
Dataset: Skin Cancer Clinical Records (Tabular/Text-based)

This script downloads and prepares a text-based skin cancer dataset with clinical features
including patient demographics, lesion characteristics, and diagnostic outcomes.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
import warnings
warnings.filterwarnings('ignore')

def create_realistic_skin_cancer_dataset(n_samples=1200, random_state=42):
    """
    Create a realistic synthetic skin cancer dataset mimicking clinical records.
    In production, this would be replaced with actual medical data from UCI ML Repository
    or similar sources.

    Features include:
    - Patient demographics (age, sex, skin_type)
    - Lesion characteristics (size, color, border, symmetry, evolution)
    - Clinical history (family_history, sun_exposure, previous_lesions)
    - Diagnostic outcome (benign vs malignant)
    """
    np.random.seed(random_state)

    # Patient demographics
    age = np.random.normal(55, 15, n_samples).clip(18, 90)
    sex = np.random.choice(['M', 'F'], n_samples, p=[0.52, 0.48])
    skin_type = np.random.choice(['I', 'II', 'III', 'IV', 'V', 'VI'], n_samples,
                                  p=[0.05, 0.25, 0.35, 0.20, 0.10, 0.05])

    # Lesion characteristics (ABCDE criteria for melanoma)
    # Asymmetry (0-2 scale)
    asymmetry = np.random.choice([0, 1, 2], n_samples, p=[0.6, 0.25, 0.15])

    # Border irregularity (0-2 scale)
    border_irregular = np.random.choice([0, 1, 2], n_samples, p=[0.5, 0.30, 0.20])

    # Color variation (1-5 different colors)
    color_variation = np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.4, 0.25, 0.20, 0.10, 0.05])

    # Diameter (mm)
    diameter = np.random.gamma(2, 2, n_samples).clip(1, 20)

    # Evolution (has it changed? 0=no, 1=yes)
    evolution = np.random.choice([0, 1], n_samples, p=[0.65, 0.35])

    # Clinical history
    family_history = np.random.choice([0, 1], n_samples, p=[0.75, 0.25])
    sun_exposure_hours = np.random.gamma(3, 100, n_samples).clip(0, 5000)
    previous_lesions = np.random.poisson(1.5, n_samples).clip(0, 15)

    # Additional features
    itching = np.random.choice([0, 1], n_samples, p=[0.70, 0.30])
    bleeding = np.random.choice([0, 1], n_samples, p=[0.85, 0.15])
    location = np.random.choice(['face', 'trunk', 'upper_limb', 'lower_limb', 'hand', 'foot'],
                                 n_samples, p=[0.15, 0.30, 0.20, 0.20, 0.10, 0.05])

    # Elevation (flat=0, raised=1)
    elevation = np.random.choice([0, 1], n_samples, p=[0.55, 0.45])

    # Texture irregularity
    texture_irregular = np.random.choice([0, 1], n_samples, p=[0.60, 0.40])

    # Create malignancy outcome based on risk factors
    # Higher risk from: asymmetry, border, color, diameter>6mm, evolution, family history
    risk_score = (
        asymmetry * 0.15 +
        border_irregular * 0.15 +
        color_variation * 0.10 +
        (diameter > 6).astype(int) * 0.20 +
        evolution * 0.15 +
        family_history * 0.10 +
        bleeding * 0.10 +
        (age > 60).astype(int) * 0.05 +
        np.random.normal(0, 0.3, n_samples)  # Add noise
    )

    # Convert to binary outcome (0=benign, 1=malignant)
    # Targeting ~23% malignancy rate (realistic for dermatology clinics)
    threshold = np.percentile(risk_score, 77)
    diagnosis = (risk_score > threshold).astype(int)

    # Create DataFrame
    df = pd.DataFrame({
        'patient_id': [f'P{i:05d}' for i in range(n_samples)],
        'age': age,
        'sex': sex,
        'skin_type': skin_type,
        'asymmetry': asymmetry,
        'border_irregular': border_irregular,
        'color_variation': color_variation,
        'diameter_mm': diameter,
        'evolution': evolution,
        'family_history': family_history,
        'sun_exposure_hours': sun_exposure_hours,
        'previous_lesions': previous_lesions,
        'itching': itching,
        'bleeding': bleeding,
        'location': location,
        'elevation': elevation,
        'texture_irregular': texture_irregular,
        'diagnosis': diagnosis
    })

    # Add missing values to make realistic (5-10% missing)
    missing_cols = ['sun_exposure_hours', 'previous_lesions', 'family_history']
    for col in missing_cols:
        missing_mask = np.random.random(n_samples) < 0.08
        df.loc[missing_mask, col] = np.nan

    # Add some data quality issues (outliers, inconsistencies)
    # Outlier ages
    outlier_indices = np.random.choice(n_samples, 5, replace=False)
    df.loc[outlier_indices, 'age'] = [150, -5, 999, 0, 200]

    # Negative diameters (data entry errors)
    error_indices = np.random.choice(n_samples, 3, replace=False)
    df.loc[error_indices, 'diameter_mm'] = [-2.5, -1.0, -3.2]

    return df

if __name__ == "__main__":
    print("=" * 80)
    print("SKIN CANCER CLASSIFICATION - DATA ACQUISITION")
    print("=" * 80)
    print("\nGenerating synthetic clinical skin cancer dataset...")
    print("This simulates real-world dermatology clinic data with:")
    print("  - Patient demographics (age, sex, skin type)")
    print("  - ABCDE melanoma criteria (asymmetry, border, color, diameter, evolution)")
    print("  - Clinical history (family history, sun exposure, previous lesions)")
    print("  - Additional features (location, symptoms, texture)")
    print()

    # Generate dataset
    df = create_realistic_skin_cancer_dataset(n_samples=1200)

    # Save raw data
    df.to_csv('data_raw_skin_cancer.csv', index=False)

    print(f"[SUCCESS] Dataset created: {df.shape[0]} patients, {df.shape[1]} features")
    print(f"[SUCCESS] Saved to: data_raw_skin_cancer.csv")
    print("\n" + "=" * 80)
    print("DATA OVERVIEW")
    print("=" * 80)
    print(f"\nDataset shape: {df.shape}")
    print(f"\nTarget distribution:")
    print(df['diagnosis'].value_counts())
    print(f"\nBenign: {(df['diagnosis']==0).sum()} ({(df['diagnosis']==0).sum()/len(df)*100:.1f}%)")
    print(f"Malignant: {(df['diagnosis']==1).sum()} ({(df['diagnosis']==1).sum()/len(df)*100:.1f}%)")

    print("\n" + "=" * 80)
    print("SAMPLE DATA (First 5 rows)")
    print("=" * 80)
    print(df.head())

    print("\n" + "=" * 80)
    print("DATA TYPES")
    print("=" * 80)
    print(df.dtypes)

    print("\n" + "=" * 80)
    print("MISSING VALUES")
    print("=" * 80)
    print(df.isnull().sum())

    print("\n" + "=" * 80)
    print("BASIC STATISTICS")
    print("=" * 80)
    print(df.describe())

    print("\n[SUCCESS] Data acquisition complete!")
    print("Next step: Run 02_data_cleaning.py")
