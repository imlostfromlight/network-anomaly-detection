# Network Anomaly Detection

Intrusion detection for network traffic with a dual-engine XGBoost classifier. One engine is trained on CIC-IDS2017, the other on UNSW-NB15. Class imbalance is handled with SMOTE.

## Files
- `train.py` downloads the datasets with `kagglehub`, trains both engines and saves the models plus feature lists.
- `detection.py` loads the trained models and classifies traffic records.
- `fix.py` helper script for the feature files.
- `*_features.json` feature lists used by each engine.

## Run
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install numpy pandas xgboost scikit-learn imbalanced-learn joblib kagglehub
python train.py        # downloads the data and writes the model files
python detection.py
```
Trained model files (`*.pkl`) are not committed, so run `train.py` first.

## Stack
Python, XGBoost, scikit-learn, imbalanced-learn, pandas
