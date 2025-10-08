"""
Skin Cancer Classification - Master Pipeline Script

This script runs the complete end-to-end pipeline for skin cancer classification,
demonstrating the two-tier system approach (accuracy + interpretability).

Usage:
    python run_all.py               # Run complete pipeline
    python run_all.py --skip-rnn    # Skip RNN training (faster, uses less memory)
    python run_all.py --quick       # Quick test with reduced parameters

Author: Chinmay
Project: Cancer Research ML Pipeline for Amazon Applied Scientist Interview
"""

import subprocess
import sys
import time
import os

def print_header(text):
    """Print a formatted header"""
    print("\n" + "=" * 80)
    print(f" {text}")
    print("=" * 80 + "\n")

def run_script(script_name, description):
    """Run a Python script and handle errors"""
    print_header(f"STEP: {description}")
    print(f"Running: {script_name}")
    print(f"Started at: {time.strftime('%H:%M:%S')}\n")

    start_time = time.time()

    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False,
            text=True
        )

        elapsed = time.time() - start_time
        print(f"\n[SUCCESS] {script_name} completed in {elapsed:.1f}s")
        return True

    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] {script_name} failed with exit code {e.returncode}")
        print(f"Please check the output above for error details.")
        return False
    except Exception as e:
        print(f"\n[ERROR] Unexpected error running {script_name}: {str(e)}")
        return False

def main():
    """Run the complete pipeline"""

    # Parse arguments
    skip_rnn = '--skip-rnn' in sys.argv
    quick_mode = '--quick' in sys.argv

    print_header("SKIN CANCER CLASSIFICATION - COMPLETE PIPELINE")
    print("This pipeline demonstrates:")
    print("  1. Data cleaning and preprocessing")
    print("  2. Feature engineering (35 features)")
    print("  3. Multiple modeling approaches:")
    print("     - Logistic Regression (interpretability)")
    print("     - XGBoost (high performance)")
    print("     - RNN/LSTM (deep learning)")
    print("  4. Ensemble model with interpretability layer")
    print()
    print(f"Mode: {'Quick Test' if quick_mode else 'Full Pipeline'}")
    if skip_rnn:
        print("Note: Skipping RNN training")
    print()

    # Change to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    print(f"Working directory: {script_dir}\n")

    start_time = time.time()

    # Pipeline steps
    steps = [
        ("01_data_acquisition.py", "Data Acquisition - Generate synthetic skin cancer dataset"),
        ("02_data_cleaning.py", "Data Cleaning - Handle outliers and missing values"),
        ("03_feature_engineering.py", "Feature Engineering - Create 35 clinical features"),
        ("04_model_logistic_regression.py", "Logistic Regression - Interpretability baseline"),
        ("05_model_xgboost.py", "XGBoost - High-performance gradient boosting"),
    ]

    if not skip_rnn:
        steps.append(("06_model_rnn.py", "RNN/LSTM - Deep learning approach"))

    steps.append(("07_ensemble_model.py", "Ensemble Model - Two-tier system (accuracy + interpretability)"))

    # Run each step
    for i, (script, description) in enumerate(steps, 1):
        print(f"\n{'=' * 80}")
        print(f" PIPELINE STEP {i}/{len(steps)}")
        print(f"{'=' * 80}\n")

        success = run_script(script, description)

        if not success:
            print_header("PIPELINE FAILED")
            print(f"Failed at step {i}: {description}")
            print("Please fix the errors and try again.")
            sys.exit(1)

    # Pipeline complete
    total_time = time.time() - start_time

    print_header("PIPELINE COMPLETE!")
    print(f"Total execution time: {total_time/60:.1f} minutes ({total_time:.1f}s)")
    print()
    print("Generated Files:")
    print("  Data:")
    print("    - data_raw_skin_cancer.csv")
    print("    - data_cleaned_skin_cancer.csv")
    print("    - data_engineered_skin_cancer.csv")
    print("    - data_scaled_skin_cancer.csv")
    print()
    print("  Models:")
    print("    - model_logistic_regression.pkl")
    print("    - model_xgboost.pkl")
    if not skip_rnn:
        print("    - model_rnn.h5")
    print("    - ensemble_model.pkl")
    print("    - scaler.pkl")
    print()
    print("  Results:")
    print("    - logistic_regression_results.png")
    print("    - xgboost_results.png")
    if not skip_rnn:
        print("    - rnn_results.png")
    print("    - ensemble_comprehensive_results.png")
    print()
    print("  Predictions:")
    print("    - predictions_logistic_regression.csv")
    print("    - predictions_xgboost.csv")
    if not skip_rnn:
        print("    - predictions_rnn.csv")
    print("    - predictions_ensemble.csv")
    print()
    print("  Feature Importance:")
    print("    - logistic_regression_feature_importance.csv")
    print("    - xgboost_feature_importance.csv")
    print()

    print("Next Steps:")
    print("  1. Review the visualizations (.png files)")
    print("  2. Check model performance in the console output")
    print("  3. Examine feature importance files")
    print("  4. Use the models for predictions on new data")
    print()
    print("[SUCCESS] All done! Ready for your Amazon interview!")

if __name__ == "__main__":
    main()
