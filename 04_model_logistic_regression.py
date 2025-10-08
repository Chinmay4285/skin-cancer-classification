"""
Skin Cancer Classification Pipeline - Step 4: Logistic Regression Model

WHY LOGISTIC REGRESSION?

1. INTERPRETABILITY (Primary reason for clinical deployment)
   - Provides coefficients showing exact contribution of each feature
   - Clinicians can understand: "Each unit increase in ABCDE score increases odds by X%"
   - Essential for regulatory approval (FDA requires explainability for medical devices)
   - Supports clinical decision-making and patient communication

2. BASELINE PERFORMANCE
   - Establishes lower bound for model performance (77% accuracy mentioned in your story)
   - Fast training and inference (<1ms per patient)
   - Robust to small sample sizes

3. STATISTICAL RIGOR
   - Provides confidence intervals and p-values for feature importance
   - Allows hypothesis testing about risk factors
   - Well-understood by medical statisticians and regulatory bodies

4. LIMITATIONS (why we need ensemble):
   - Assumes linear relationship between features and log-odds
   - Cannot capture complex interactions without manual feature engineering
   - Lower accuracy than ensemble methods for complex patterns

WHEN TO USE:
- When interpretability is paramount
- For regulatory submissions
- When explaining predictions to patients/clinicians
- As part of interpretability layer in two-tier system
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

def train_logistic_regression(X_train, X_test, y_train, y_test, feature_names):
    """
    Train and evaluate logistic regression model
    """
    print("\n" + "=" * 80)
    print("STEP 1: MODEL CONFIGURATION")
    print("=" * 80)

    # Configuration for clinical deployment
    # - L2 regularization (C=1.0) to prevent overfitting
    # - Balanced class weights to handle 77% benign / 23% malignant split
    # - max_iter=1000 to ensure convergence
    # - solver='lbfgs' for multinomial and L2 regularization

    model = LogisticRegression(
        penalty='l2',
        C=1.0,  # Regularization strength (lower = stronger regularization)
        class_weight='balanced',  # Handle class imbalance
        solver='lbfgs',
        max_iter=1000,
        random_state=42
    )

    print(f"[CONFIG] Model: Logistic Regression")
    print(f"  Penalty: L2 (Ridge)")
    print(f"  Regularization (C): 1.0")
    print(f"  Class weights: Balanced (handles 77/23 split)")
    print(f"  Solver: lbfgs")
    print(f"  Max iterations: 1000")

    print("\n" + "=" * 80)
    print("STEP 2: CROSS-VALIDATION (5-Fold Stratified)")
    print("=" * 80)

    # Use stratified K-fold to maintain class distribution in each fold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Cross-validation metrics
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    cv_roc_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')

    print(f"\n[CROSS-VALIDATION RESULTS]")
    print(f"  Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    print(f"  ROC-AUC: {cv_roc_auc.mean():.4f} (+/- {cv_roc_auc.std() * 2:.4f})")
    print(f"  Individual fold scores: {[f'{s:.4f}' for s in cv_scores]}")

    print("\n" + "=" * 80)
    print("STEP 3: TRAINING ON FULL TRAINING SET")
    print("=" * 80)

    model.fit(X_train, y_train)
    print(f"[TRAINED] Model fitted on {len(X_train)} samples")

    print("\n" + "=" * 80)
    print("STEP 4: EVALUATION ON TEST SET")
    print("=" * 80)

    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    print(f"\n[TEST SET PERFORMANCE]")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f} (of predicted malignant, {precision*100:.1f}% are correct)")
    print(f"  Recall: {recall:.4f} (catches {recall*100:.1f}% of actual malignant cases)")
    print(f"  F1-Score: {f1:.4f} (harmonic mean of precision/recall)")
    print(f"  ROC-AUC: {roc_auc:.4f} (discrimination ability)")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n[CONFUSION MATRIX]")
    print(f"                Predicted Benign  Predicted Malignant")
    print(f"  Actual Benign       {cm[0,0]:5d}              {cm[0,1]:5d}")
    print(f"  Actual Malignant    {cm[1,0]:5d}              {cm[1,1]:5d}")

    # Clinical interpretation
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0

    print(f"\n[CLINICAL METRICS]")
    print(f"  Sensitivity (Recall): {recall:.4f} - Catches {recall*100:.1f}% of cancers")
    print(f"  Specificity: {specificity:.4f} - Correctly identifies {specificity*100:.1f}% of benign")
    print(f"  PPV: {ppv:.4f} - If predicted malignant, {ppv*100:.1f}% chance of cancer")
    print(f"  NPV: {npv:.4f} - If predicted benign, {npv*100:.1f}% chance of no cancer")

    # Detailed classification report
    print(f"\n[CLASSIFICATION REPORT]")
    print(classification_report(y_test, y_pred,
                                 target_names=['Benign', 'Malignant'],
                                 digits=4))

    print("\n" + "=" * 80)
    print("STEP 5: FEATURE IMPORTANCE ANALYSIS")
    print("=" * 80)

    # Get coefficients
    coefficients = pd.DataFrame({
        'feature': feature_names,
        'coefficient': model.coef_[0],
        'abs_coefficient': np.abs(model.coef_[0]),
        'odds_ratio': np.exp(model.coef_[0])
    }).sort_values('abs_coefficient', ascending=False)

    print(f"\n[TOP 15 MOST IMPORTANT FEATURES]")
    print(f"{'Feature':<30} {'Coefficient':>12} {'Odds Ratio':>12} {'Impact':>10}")
    print("-" * 80)

    for idx, row in coefficients.head(15).iterrows():
        impact = "Increases risk" if row['coefficient'] > 0 else "Decreases risk"
        print(f"{row['feature']:<30} {row['coefficient']:>12.4f} {row['odds_ratio']:>12.4f} {impact:>10}")

    print(f"\n[CLINICAL INTERPRETATION]")
    print(f"  Positive coefficients -> Increase malignancy risk")
    print(f"  Negative coefficients -> Decrease malignancy risk")
    print(f"  Odds ratio: Multiplicative change in odds per unit increase in feature")

    # Save detailed feature importance
    coefficients.to_csv('logistic_regression_feature_importance.csv', index=False)
    print(f"\n  Saved full feature importance to: logistic_regression_feature_importance.csv")

    print("\n" + "=" * 80)
    print("STEP 6: MODEL PERSISTENCE")
    print("=" * 80)

    # Save model
    joblib.dump(model, 'model_logistic_regression.pkl')
    print(f"[SAVED] Model saved to: model_logistic_regression.pkl")

    # Save predictions for ensemble
    predictions_df = pd.DataFrame({
        'y_true': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    })
    predictions_df.to_csv('predictions_logistic_regression.csv', index=False)
    print(f"[SAVED] Predictions saved to: predictions_logistic_regression.csv")

    # Return metrics for comparison
    metrics = {
        'model_name': 'Logistic Regression',
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'specificity': specificity,
        'cv_accuracy_mean': cv_scores.mean(),
        'cv_accuracy_std': cv_scores.std()
    }

    return model, metrics, coefficients

def plot_results(y_test, y_pred, y_pred_proba, coefficients):
    """
    Visualize model performance
    """
    print("\n" + "=" * 80)
    print("STEP 7: VISUALIZATION")
    print("=" * 80)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    axes[0, 0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('True Label')
    axes[0, 0].set_xlabel('Predicted Label')

    # 2. ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2,
                    label=f'ROC curve (AUC = {roc_auc:.4f})')
    axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curve', fontsize=14, fontweight='bold')
    axes[0, 1].legend(loc="lower right")
    axes[0, 1].grid(alpha=0.3)

    # 3. Feature Importance (Top 15)
    top_features = coefficients.head(15)
    colors = ['red' if c > 0 else 'blue' for c in top_features['coefficient']]

    axes[1, 0].barh(range(len(top_features)), top_features['coefficient'], color=colors, alpha=0.7)
    axes[1, 0].set_yticks(range(len(top_features)))
    axes[1, 0].set_yticklabels(top_features['feature'], fontsize=9)
    axes[1, 0].set_xlabel('Coefficient Value')
    axes[1, 0].set_title('Top 15 Feature Coefficients', fontsize=14, fontweight='bold')
    axes[1, 0].axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    axes[1, 0].grid(alpha=0.3, axis='x')
    axes[1, 0].invert_yaxis()

    # 4. Prediction Probability Distribution
    benign_probs = y_pred_proba[y_test == 0]
    malignant_probs = y_pred_proba[y_test == 1]

    axes[1, 1].hist(benign_probs, bins=30, alpha=0.6, label='Actual Benign', color='blue')
    axes[1, 1].hist(malignant_probs, bins=30, alpha=0.6, label='Actual Malignant', color='red')
    axes[1, 1].axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold')
    axes[1, 1].set_xlabel('Predicted Probability of Malignancy')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Prediction Probability Distribution', fontsize=14, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('logistic_regression_results.png', dpi=300, bbox_inches='tight')
    print(f"[SAVED] Visualizations saved to: logistic_regression_results.png")
    plt.close()

if __name__ == "__main__":
    print("=" * 80)
    print("LOGISTIC REGRESSION MODEL - INTERPRETABILITY LAYER")
    print("=" * 80)

    # Load data
    print("\nLoading engineered and scaled data...")
    df_scaled = pd.read_csv('data_scaled_skin_cancer.csv')

    # Define features and target
    # Use all engineered features
    feature_cols = [col for col in df_scaled.columns
                    if col not in ['patient_id', 'diagnosis', 'sex', 'skin_type', 'location']]

    X = df_scaled[feature_cols].values
    y = df_scaled['diagnosis'].values

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target distribution: {np.sum(y==0)} benign ({np.sum(y==0)/len(y)*100:.1f}%), "
          f"{np.sum(y==1)} malignant ({np.sum(y==1)/len(y)*100:.1f}%)")

    # Train-test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTrain set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # Train model
    model, metrics, coefficients = train_logistic_regression(
        X_train, X_test, y_train, y_test, feature_cols
    )

    # Get predictions for plotting
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Visualize
    plot_results(y_test, y_pred, y_pred_proba, coefficients)

    # Print summary
    print("\n" + "=" * 80)
    print("LOGISTIC REGRESSION - FINAL SUMMARY")
    print("=" * 80)

    print(f"\nModel Performance:")
    print(f"  Test Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"  Cross-Val Accuracy: {metrics['cv_accuracy_mean']:.4f} (+/- {metrics['cv_accuracy_std']*2:.4f})")

    print(f"\nWhy This Matters:")
    print(f"  1. Provides interpretable coefficients for clinical decision support")
    print(f"  2. Establishes baseline performance for comparison with ensemble")
    print(f"  3. Enables statistical hypothesis testing of risk factors")
    print(f"  4. Supports regulatory approval (FDA requires explainability)")

    print(f"\nLimitations (Why We Need Ensemble):")
    print(f"  1. Linear assumption may miss complex patterns")
    print(f"  2. Accuracy ({metrics['accuracy']*100:.1f}%) below clinical threshold (>90%)")
    print(f"  3. Cannot automatically discover feature interactions")

    print("\n[SUCCESS] Logistic Regression complete!")
    print("Next step: Run 05_model_xgboost.py")
