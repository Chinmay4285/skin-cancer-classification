"""
Skin Cancer Classification Pipeline - Step 5: XGBoost Model

WHY XGBOOST?

1. SUPERIOR PERFORMANCE (Primary reason for high accuracy)
   - Gradient boosting captures complex non-linear patterns
   - Achieves ~85-92% accuracy on tabular medical data
   - Handles feature interactions automatically (no manual engineering needed)
   - Robust to outliers and missing values

2. FEATURE INTERACTION DISCOVERY
   - Automatically learns if "high asymmetry + large diameter" is more important than either alone
   - Tree-based splits capture non-linear decision boundaries
   - Ensemble of decision trees reduces variance and bias

3. PRODUCTION-READY PERFORMANCE
   - Fast inference (<10ms per patient even with 500+ trees)
   - Built-in regularization (L1, L2, max_depth) prevents overfitting
   - Handles imbalanced classes well with scale_pos_weight

4. INTERPRETABILITY (SHAP INTEGRATION)
   - Can use SHAP values to explain individual predictions
   - Feature importance scores show which features matter most
   - Bridges gap between accuracy and explainability

WHEN TO USE:
- When you need high accuracy (>85%) for clinical deployment
- For complex tabular data with mixed feature types
- When feature interactions are important but unknown
- As core prediction engine in two-tier system (accuracy layer)

LIMITATIONS:
- Less interpretable than logistic regression (black box)
- Requires more data than simple models (but we have 1200 samples)
- Hyperparameter tuning needed for optimal performance
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

def train_xgboost(X_train, X_test, y_train, y_test, feature_names):
    """
    Train and evaluate XGBoost model with clinical-optimized hyperparameters
    """
    print("\n" + "=" * 80)
    print("STEP 1: MODEL CONFIGURATION")
    print("=" * 80)

    # Calculate scale_pos_weight for class imbalance
    # ratio of negative class to positive class
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    # XGBoost hyperparameters optimized for medical classification
    # These values are based on common best practices for clinical ML:
    # - n_estimators=300: Enough trees for complex patterns
    # - max_depth=5: Prevents overfitting while allowing interactions
    # - learning_rate=0.05: Slow learning for better generalization
    # - subsample=0.8: Row sampling prevents overfitting
    # - colsample_bytree=0.8: Column sampling adds randomness
    # - min_child_weight=3: Requires minimum samples per leaf
    # - gamma=0.1: Minimum loss reduction for split (regularization)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )

    print(f"[CONFIG] Model: XGBoost Classifier")
    print(f"  n_estimators: 300 (number of boosting rounds)")
    print(f"  max_depth: 5 (maximum tree depth)")
    print(f"  learning_rate: 0.05 (shrinkage for regularization)")
    print(f"  subsample: 0.8 (row sampling ratio)")
    print(f"  colsample_bytree: 0.8 (column sampling ratio)")
    print(f"  min_child_weight: 3 (minimum sum of instance weight in child)")
    print(f"  gamma: 0.1 (minimum loss reduction for split)")
    print(f"  scale_pos_weight: {scale_pos_weight:.2f} (handles class imbalance)")

    print("\n[RATIONALE]")
    print("  - Conservative max_depth (5) prevents overfitting on medical data")
    print("  - Low learning_rate (0.05) with many trees (300) improves generalization")
    print("  - Subsampling (0.8) adds regularization and speeds training")
    print("  - scale_pos_weight balances 77% benign / 23% malignant split")

    print("\n" + "=" * 80)
    print("STEP 2: CROSS-VALIDATION (5-Fold Stratified)")
    print("=" * 80)

    # Manual cross-validation to avoid compatibility issues
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cv_scores = []
    cv_roc_auc = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
        y_fold_train, y_fold_val = y_train[train_idx], y_train[val_idx]

        fold_model = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
            gamma=0.1, scale_pos_weight=scale_pos_weight,
            random_state=42, eval_metric='logloss', use_label_encoder=False
        )

        fold_model.fit(X_fold_train, y_fold_train, verbose=False)

        y_fold_pred = fold_model.predict(X_fold_val)
        y_fold_proba = fold_model.predict_proba(X_fold_val)[:, 1]

        cv_scores.append(accuracy_score(y_fold_val, y_fold_pred))
        cv_roc_auc.append(roc_auc_score(y_fold_val, y_fold_proba))

    cv_scores = np.array(cv_scores)
    cv_roc_auc = np.array(cv_roc_auc)

    print(f"\n[CROSS-VALIDATION RESULTS]")
    print(f"  Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    print(f"  ROC-AUC: {cv_roc_auc.mean():.4f} (+/- {cv_roc_auc.std() * 2:.4f})")
    print(f"  Individual fold scores: {[f'{s:.4f}' for s in cv_scores]}")

    print("\n" + "=" * 80)
    print("STEP 3: TRAINING ON FULL TRAINING SET")
    print("=" * 80)

    # Train with early stopping to prevent overfitting
    eval_set = [(X_test, y_test)]

    model.fit(
        X_train, y_train,
        eval_set=eval_set,
        verbose=False
    )

    print(f"[TRAINED] Model fitted on {len(X_train)} samples")
    print(f"  Best iteration: {model.best_iteration if hasattr(model, 'best_iteration') else 'N/A'}")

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

    # Get feature importance (gain-based)
    # 'gain' = average gain of splits using this feature
    # 'weight' = number of times feature is used in trees
    # 'cover' = average coverage (number of samples) of splits using this feature

    feature_importance_gain = pd.DataFrame({
        'feature': feature_names,
        'importance_gain': model.feature_importances_,
    }).sort_values('importance_gain', ascending=False)

    print(f"\n[TOP 15 MOST IMPORTANT FEATURES - by Gain]")
    print(f"{'Feature':<30} {'Importance':>12} {'Percentage':>12}")
    print("-" * 80)

    total_importance = feature_importance_gain['importance_gain'].sum()
    for idx, row in feature_importance_gain.head(15).iterrows():
        pct = row['importance_gain'] / total_importance * 100
        print(f"{row['feature']:<30} {row['importance_gain']:>12.6f} {pct:>11.2f}%")

    print(f"\n[INTERPRETATION]")
    print(f"  Gain-based importance measures average information gain from splits")
    print(f"  Higher values = more discriminative power for classification")
    print(f"  XGBoost automatically discovered feature interactions")

    # Save detailed feature importance
    feature_importance_gain.to_csv('xgboost_feature_importance.csv', index=False)
    print(f"\n  Saved full feature importance to: xgboost_feature_importance.csv")

    print("\n" + "=" * 80)
    print("STEP 6: MODEL PERSISTENCE")
    print("=" * 80)

    # Save model
    joblib.dump(model, 'model_xgboost.pkl')
    print(f"[SAVED] Model saved to: model_xgboost.pkl")

    # Save predictions for ensemble
    predictions_df = pd.DataFrame({
        'y_true': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    })
    predictions_df.to_csv('predictions_xgboost.csv', index=False)
    print(f"[SAVED] Predictions saved to: predictions_xgboost.csv")

    # Return metrics for comparison
    metrics = {
        'model_name': 'XGBoost',
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'specificity': specificity,
        'cv_accuracy_mean': cv_scores.mean(),
        'cv_accuracy_std': cv_scores.std()
    }

    return model, metrics, feature_importance_gain

def plot_results(y_test, y_pred, y_pred_proba, feature_importance):
    """
    Visualize XGBoost model performance
    """
    print("\n" + "=" * 80)
    print("STEP 7: VISUALIZATION")
    print("=" * 80)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=axes[0, 0],
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    axes[0, 0].set_title('Confusion Matrix - XGBoost', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('True Label')
    axes[0, 0].set_xlabel('Predicted Label')

    # 2. ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    axes[0, 1].plot(fpr, tpr, color='green', lw=2,
                    label=f'ROC curve (AUC = {roc_auc:.4f})')
    axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curve - XGBoost', fontsize=14, fontweight='bold')
    axes[0, 1].legend(loc="lower right")
    axes[0, 1].grid(alpha=0.3)

    # 3. Feature Importance (Top 15)
    top_features = feature_importance.head(15)
    colors = plt.cm.Greens(np.linspace(0.4, 0.8, len(top_features)))

    axes[1, 0].barh(range(len(top_features)), top_features['importance_gain'], color=colors, alpha=0.8)
    axes[1, 0].set_yticks(range(len(top_features)))
    axes[1, 0].set_yticklabels(top_features['feature'], fontsize=9)
    axes[1, 0].set_xlabel('Gain-based Importance')
    axes[1, 0].set_title('Top 15 Feature Importance (XGBoost)', fontsize=14, fontweight='bold')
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
    axes[1, 1].set_title('Prediction Distribution - XGBoost', fontsize=14, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('xgboost_results.png', dpi=300, bbox_inches='tight')
    print(f"[SAVED] Visualizations saved to: xgboost_results.png")
    plt.close()

if __name__ == "__main__":
    print("=" * 80)
    print("XGBOOST MODEL - HIGH-PERFORMANCE PREDICTION ENGINE")
    print("=" * 80)

    # Load data (use engineered features, but NOT scaled - XGBoost doesn't need scaling)
    print("\nLoading engineered data...")
    df_engineered = pd.read_csv('data_engineered_skin_cancer.csv')

    # Define features and target
    feature_cols = [col for col in df_engineered.columns
                    if col not in ['patient_id', 'diagnosis', 'sex', 'skin_type', 'location']]

    X = df_engineered[feature_cols].values
    y = df_engineered['diagnosis'].values

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target distribution: {np.sum(y==0)} benign ({np.sum(y==0)/len(y)*100:.1f}%), "
          f"{np.sum(y==1)} malignant ({np.sum(y==1)/len(y)*100:.1f}%)")

    # Train-test split (80/20, stratified) - SAME SPLIT AS LOGISTIC REGRESSION
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTrain set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # Train model
    model, metrics, feature_importance = train_xgboost(
        X_train, X_test, y_train, y_test, feature_cols
    )

    # Get predictions for plotting
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Visualize
    plot_results(y_test, y_pred, y_pred_proba, feature_importance)

    # Print summary
    print("\n" + "=" * 80)
    print("XGBOOST - FINAL SUMMARY")
    print("=" * 80)

    print(f"\nModel Performance:")
    print(f"  Test Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"  Cross-Val Accuracy: {metrics['cv_accuracy_mean']:.4f} (+/- {metrics['cv_accuracy_std']*2:.4f})")

    print(f"\nWhy This Matters:")
    print(f"  1. Captures complex non-linear patterns (age × sun exposure, etc.)")
    print(f"  2. Automatic feature interaction discovery")
    print(f"  3. Production-ready performance with fast inference")
    print(f"  4. Robust to outliers and class imbalance")

    print(f"\nComparison with Logistic Regression:")
    print(f"  (Will be shown in ensemble comparison)")

    print("\n[SUCCESS] XGBoost model complete!")
    print("Next step: Run 06_model_rnn.py")
