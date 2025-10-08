"""
Skin Cancer Classification Pipeline - Step 6: RNN/LSTM Model

WHY RNN/LSTM FOR TABULAR DATA?

IMPORTANT NOTE: For pure tabular data, RNNs are NOT typically the best choice!
XGBoost and Random Forests usually outperform neural networks on structured data.
However, we include this to demonstrate:

1. SEQUENTIAL FEATURE REPRESENTATION
   - Treat features as a sequence (like patient history over time)
   - While our data is cross-sectional (single timepoint), we can create
     a sequential representation by ordering features by clinical importance
   - Example sequence: [ABCDE features] -> [Demographics] -> [History]

2. DEEP LEARNING FOR PATTERN DISCOVERY
   - LSTM can capture long-range dependencies between features
   - Bidirectional processing examines features forward and backward
   - Useful if we later extend to temporal data (patient visits over time)

3. ENSEMBLE DIVERSITY
   - Neural networks learn different patterns than tree-based models
   - Combining RNN with XGBoost reduces bias through model diversity
   - RNN may catch patterns that gradient boosting misses

WHEN TO USE RNN IN MEDICAL ML:
- Longitudinal patient data (multiple visits over time)
- EHR data with temporal sequences (medication changes, lab results)
- Time-series medical signals (ECG, EEG, vital signs)
- Patient progression tracking (disease evolution)

FOR THIS PROJECT:
- We'll create a "pseudo-sequential" representation for demonstration
- Expected performance: Similar or slightly lower than XGBoost
- Main value: Adds diversity to ensemble, catches different error patterns

ARCHITECTURE:
- Input layer: 35 features
- Reshape to sequence: (timesteps, features_per_timestep)
- Bidirectional LSTM: 64 units (forward + backward processing)
- Dropout: 0.3 (regularization)
- Dense layers: 32 -> 16 -> 1 (with dropout)
- Output: Sigmoid activation for binary classification
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras imports
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False
    print("WARNING: TensorFlow not available. Install with: pip install tensorflow")

def create_rnn_model(input_shape, learning_rate=0.001):
    """
    Create LSTM-based neural network for tabular classification

    Architecture:
    - Input: (timesteps, features_per_timestep)
    - Bidirectional LSTM: 64 units (captures patterns in both directions)
    - Dropout: 0.3 (prevents overfitting)
    - Dense: 32 units with ReLU
    - Dropout: 0.3
    - Dense: 16 units with ReLU
    - Dropout: 0.2
    - Output: 1 unit with sigmoid (binary classification)
    """

    model = models.Sequential([
        # Bidirectional LSTM layer
        layers.Bidirectional(
            layers.LSTM(64, return_sequences=False),
            input_shape=input_shape
        ),

        # Dropout for regularization
        layers.Dropout(0.3),

        # Dense layers with batch normalization
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(16, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),

        # Output layer
        layers.Dense(1, activation='sigmoid')
    ])

    # Compile with Adam optimizer
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )

    return model

def reshape_for_rnn(X, n_timesteps=7):
    """
    Reshape tabular data for RNN input

    Strategy: Group features into meaningful sequences
    - Timestep 1: ABCDE clinical features (5 features)
    - Timestep 2: Demographics (age, sex, skin_type = 3 features)
    - Timestep 3: History (family, sun, previous = 3 features)
    - Timestep 4: Symptoms (itching, bleeding, elevation, texture = 4 features)
    - Timestep 5: Location features (6 features)
    - Timestep 6: Engineered risk scores (7 features)
    - Timestep 7: Interaction features (7 features)

    Pad with zeros to make each timestep same length
    """

    n_samples = X.shape[0]
    n_features_per_timestep = (X.shape[1] + n_timesteps - 1) // n_timesteps

    # Pad features to be divisible by timesteps
    n_features_padded = n_timesteps * n_features_per_timestep
    X_padded = np.zeros((n_samples, n_features_padded))
    X_padded[:, :X.shape[1]] = X

    # Reshape to (samples, timesteps, features_per_timestep)
    X_reshaped = X_padded.reshape(n_samples, n_timesteps, n_features_per_timestep)

    return X_reshaped

def train_rnn(X_train, X_test, y_train, y_test):
    """
    Train and evaluate RNN/LSTM model
    """

    if not KERAS_AVAILABLE:
        print("ERROR: TensorFlow/Keras not installed. Skipping RNN model.")
        return None, None

    print("\n" + "=" * 80)
    print("STEP 1: DATA PREPARATION FOR RNN")
    print("=" * 80)

    # Reshape data for RNN (samples, timesteps, features_per_timestep)
    n_timesteps = 7
    X_train_rnn = reshape_for_rnn(X_train, n_timesteps)
    X_test_rnn = reshape_for_rnn(X_test, n_timesteps)

    print(f"\n[RESHAPING]")
    print(f"  Original shape: {X_train.shape}")
    print(f"  RNN input shape: {X_train_rnn.shape}")
    print(f"  Interpretation: ({X_train_rnn.shape[0]} samples, "
          f"{X_train_rnn.shape[1]} timesteps, {X_train_rnn.shape[2]} features/timestep)")

    print(f"\n[RATIONALE]")
    print(f"  - Group features into 7 'timesteps' representing feature categories")
    print(f"  - LSTM processes sequence bidirectionally to capture dependencies")
    print(f"  - Allows model to learn relationships across feature groups")

    print("\n" + "=" * 80)
    print("STEP 2: MODEL ARCHITECTURE")
    print("=" * 80)

    input_shape = (X_train_rnn.shape[1], X_train_rnn.shape[2])
    model = create_rnn_model(input_shape, learning_rate=0.001)

    print(f"\n[ARCHITECTURE]")
    model.summary()

    print(f"\n[DESIGN CHOICES]")
    print(f"  - Bidirectional LSTM (64 units): Processes features forward & backward")
    print(f"  - Dropout (0.3, 0.3, 0.2): Prevents overfitting on small dataset")
    print(f"  - Batch Normalization: Stabilizes training")
    print(f"  - Adam optimizer (lr=0.001): Adaptive learning rate")
    print(f"  - Early stopping: Prevents overfitting")

    print("\n" + "=" * 80)
    print("STEP 3: TRAINING WITH CALLBACKS")
    print("=" * 80)

    # Callbacks for training
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=0.00001,
        verbose=1
    )

    # Class weights for imbalanced data
    class_weight = {
        0: 1.0,
        1: (y_train == 0).sum() / (y_train == 1).sum()  # ~3.34
    }

    print(f"\n[TRAINING CONFIGURATION]")
    print(f"  Epochs: 100 (with early stopping)")
    print(f"  Batch size: 32")
    print(f"  Validation split: 20%")
    print(f"  Class weights: {class_weight}")
    print(f"  Callbacks: Early stopping (patience=20), ReduceLR (patience=10)")

    # Train model
    history = model.fit(
        X_train_rnn, y_train,
        epochs=100,
        batch_size=32,
        validation_split=0.2,
        class_weight=class_weight,
        callbacks=[early_stopping, reduce_lr],
        verbose=0
    )

    print(f"\n[TRAINING COMPLETE]")
    print(f"  Stopped at epoch: {len(history.history['loss'])}")
    print(f"  Best val_loss: {min(history.history['val_loss']):.4f}")
    print(f"  Best val_accuracy: {max(history.history['val_accuracy']):.4f}")

    print("\n" + "=" * 80)
    print("STEP 4: EVALUATION ON TEST SET")
    print("=" * 80)

    # Predictions
    y_pred_proba = model.predict(X_test_rnn, verbose=0).flatten()
    y_pred = (y_pred_proba > 0.5).astype(int)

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

    # Clinical metrics
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp)
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0

    print(f"\n[CLINICAL METRICS]")
    print(f"  Sensitivity (Recall): {recall:.4f} - Catches {recall*100:.1f}% of cancers")
    print(f"  Specificity: {specificity:.4f} - Correctly identifies {specificity*100:.1f}% of benign")
    print(f"  PPV: {ppv:.4f} - If predicted malignant, {ppv*100:.1f}% chance of cancer")
    print(f"  NPV: {npv:.4f} - If predicted benign, {npv*100:.1f}% chance of no cancer")

    # Classification report
    print(f"\n[CLASSIFICATION REPORT]")
    print(classification_report(y_test, y_pred,
                                 target_names=['Benign', 'Malignant'],
                                 digits=4))

    print("\n" + "=" * 80)
    print("STEP 5: MODEL PERSISTENCE")
    print("=" * 80)

    # Save model
    model.save('model_rnn.h5')
    print(f"[SAVED] Model saved to: model_rnn.h5")

    # Save predictions for ensemble
    predictions_df = pd.DataFrame({
        'y_true': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    })
    predictions_df.to_csv('predictions_rnn.csv', index=False)
    print(f"[SAVED] Predictions saved to: predictions_rnn.csv")

    # Save training history
    history_df = pd.DataFrame(history.history)
    history_df.to_csv('rnn_training_history.csv', index=False)
    print(f"[SAVED] Training history saved to: rnn_training_history.csv")

    # Return metrics
    metrics = {
        'model_name': 'RNN/LSTM',
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'specificity': specificity
    }

    return model, metrics, history

def plot_results(history, y_test, y_pred, y_pred_proba):
    """
    Visualize RNN training and performance
    """
    print("\n" + "=" * 80)
    print("STEP 6: VISUALIZATION")
    print("=" * 80)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Training History - Loss
    axes[0, 0].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[0, 0].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # 2. Training History - Accuracy
    axes[0, 1].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0, 1].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # 3. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', ax=axes[1, 0],
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    axes[1, 0].set_title('Confusion Matrix - RNN', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('True Label')
    axes[1, 0].set_xlabel('Predicted Label')

    # 4. ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    axes[1, 1].plot(fpr, tpr, color='purple', lw=2,
                    label=f'ROC curve (AUC = {roc_auc:.4f})')
    axes[1, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    axes[1, 1].set_xlim([0.0, 1.0])
    axes[1, 1].set_ylim([0.0, 1.05])
    axes[1, 1].set_xlabel('False Positive Rate')
    axes[1, 1].set_ylabel('True Positive Rate')
    axes[1, 1].set_title('ROC Curve - RNN', fontsize=14, fontweight='bold')
    axes[1, 1].legend(loc="lower right")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('rnn_results.png', dpi=300, bbox_inches='tight')
    print(f"[SAVED] Visualizations saved to: rnn_results.png")
    plt.close()

if __name__ == "__main__":
    print("=" * 80)
    print("RNN/LSTM MODEL - DEEP LEARNING APPROACH")
    print("=" * 80)

    if not KERAS_AVAILABLE:
        print("\nERROR: TensorFlow not installed.")
        print("Install with: pip install tensorflow")
        print("Skipping RNN model training.")
        exit(1)

    # Load scaled data (neural networks need scaled features)
    print("\nLoading scaled data...")
    df_scaled = pd.read_csv('data_scaled_skin_cancer.csv')

    # Define features and target
    feature_cols = [col for col in df_scaled.columns
                    if col not in ['patient_id', 'diagnosis', 'sex', 'skin_type', 'location']]

    X = df_scaled[feature_cols].values
    y = df_scaled['diagnosis'].values

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target distribution: {np.sum(y==0)} benign ({np.sum(y==0)/len(y)*100:.1f}%), "
          f"{np.sum(y==1)} malignant ({np.sum(y==1)/len(y)*100:.1f}%)")

    # Train-test split (SAME as other models for fair comparison)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTrain set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # Train RNN
    model, metrics, history = train_rnn(X_train, X_test, y_train, y_test)

    if model is not None:
        # Get predictions for plotting
        X_test_rnn = reshape_for_rnn(X_test, n_timesteps=7)
        y_pred_proba = model.predict(X_test_rnn, verbose=0).flatten()
        y_pred = (y_pred_proba > 0.5).astype(int)

        # Visualize
        plot_results(history, y_test, y_pred, y_pred_proba)

        # Print summary
        print("\n" + "=" * 80)
        print("RNN/LSTM - FINAL SUMMARY")
        print("=" * 80)

        print(f"\nModel Performance:")
        print(f"  Test Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")

        print(f"\nWhy Use RNN for Tabular Data?")
        print(f"  1. Adds model diversity to ensemble (different learning paradigm)")
        print(f"  2. Can capture sequential dependencies between feature groups")
        print(f"  3. Extensible to temporal patient data (longitudinal studies)")
        print(f"  4. Demonstrates deep learning capability for stakeholders")

        print(f"\nLimitations:")
        print(f"  1. Typically underperforms XGBoost on pure tabular data")
        print(f"  2. Requires more data and longer training time")
        print(f"  3. Less interpretable than tree-based models")
        print(f"  4. More hyperparameter tuning needed")

        print(f"\nBest Use Cases for Medical RNNs:")
        print(f"  - Longitudinal EHR data (patient visits over time)")
        print(f"  - Time-series vital signs (ICU monitoring)")
        print(f"  - Sequential lab results (disease progression)")
        print(f"  - Medication history sequences")

        print("\n[SUCCESS] RNN model complete!")
        print("Next step: Run 07_ensemble_model.py")
