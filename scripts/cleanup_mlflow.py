#!/usr/bin/env python3
"""
Clean up any active MLflow runs before starting new experiments.
"""

import mlflow

def cleanup_active_runs():
    """End any active MLflow runs."""
    try:
        # Try to end any active run
        mlflow.end_run()
        print("✓ Ended active MLflow run")
    except Exception as e:
        print(f"✓ No active MLflow run to clean up")

if __name__ == "__main__":
    print("Cleaning up MLflow runs...")
    cleanup_active_runs()
    print("MLflow cleanup complete!")