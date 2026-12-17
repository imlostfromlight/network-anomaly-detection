import os
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
import json
import gc
import glob
import kagglehub
import logging
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(__name__)

class DualEngineTrainer:
    def __init__(self):
        self.models = {}
        self.feature_lists = {}

    def train_cicids_engine(self):
        logger.info("🔵 [ENGINE 1] Starting CIC-IDS2017 Training...")
        try:
            path = kagglehub.dataset_download("dhoogla/cicids2017")
            
            # Ищем Parquet (быстрее) или CSV
            files = glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True)
            if not files:
                logger.info("⚠️ Parquet files not found, searching for CSV...")
                files = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
            
            if not files:
                raise FileNotFoundError("❌ No data files found in CIC-IDS2017 dataset!")

            logger.info(f"   📂 Found {len(files)} files. Loading data...")

            dfs = []
            count = 0
            # Берем файлы с атаками для баланса
            target_keywords = ['Friday', 'Thursday', 'Wednesday', 'Tuesday', 'Monday']
            
            for keyword in target_keywords:
                for f in files:
                    if keyword in f:
                        try:
                            if f.endswith('.parquet'):
                                temp = pd.read_parquet(f)
                            else:
                                temp = pd.read_csv(f, encoding='cp1252', low_memory=False)
                            
                            temp.columns = [c.strip() for c in temp.columns]
                            
                            # Берем небольшую выборку из каждого файла для скорости
                            if len(temp) > 15000:
                                temp = temp.sample(15000, random_state=42)
                                
                            dfs.append(temp)
                            count += 1
                        except Exception as e:
                            logger.warning(f"Skipped {os.path.basename(f)}: {e}")
                if count >= 8: break 
            
            if not dfs:
                raise ValueError("Could not load any dataframes!")

            df = pd.concat(dfs, ignore_index=True)
            
            # Очистка
            drops = ['Flow ID', 'Source IP', 'Source Port', 'Destination IP', 'Timestamp']
            df.drop(columns=[c for c in drops if c in df.columns], inplace=True)
            df = df.replace([np.inf, -np.inf], np.nan).dropna()
            
            if 'Label' in df.columns: df.rename(columns={'Label': 'label'}, inplace=True)
            df['label'] = df['label'].apply(lambda x: 0 if str(x).upper() == 'BENIGN' else 1)
            
            self._train_and_save(df, "cic_ids")
            logger.info("✅ [ENGINE 1] CIC-IDS2017 Model Trained & Saved.")
            
        except Exception as e:
            logger.error(f"❌ CIC-IDS Training Failed: {e}")

    def train_unsw_engine(self):
        logger.info("🟠 [ENGINE 2] Starting UNSW-NB15 Training...")
        try:
            path = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")
            all_files = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
            # Ищем файлы training-set и testing-set
            target_files = [f for f in all_files if "set.csv" in f]
            
            if not target_files: target_files = all_files[:2]

            dfs = []
            for f in target_files:
                try:
                    temp = pd.read_csv(f, encoding='cp1252', low_memory=False)
                    if len(temp) > 25000: # Лимит загрузки для скорости
                         temp = temp.sample(25000, random_state=42)
                    dfs.append(temp)
                except: pass
                
            df = pd.concat(dfs, ignore_index=True)
            df.columns = [c.strip().lower() for c in df.columns]
            
            drops = ['id', 'attack_cat']
            df.drop(columns=[c for c in drops if c in df.columns], inplace=True)
            
            cats = df.select_dtypes(include=['object']).columns
            cats = [c for c in cats if c != 'label']
            if len(cats) > 0:
                df = pd.get_dummies(df, columns=cats, drop_first=True)
            
            if 'label' in df.columns:
                df['label'] = pd.to_numeric(df['label'], errors='coerce')
                df = df.dropna(subset=['label'])
                df['label'] = df['label'].astype(int)
                
            self._train_and_save(df, "unsw_nb15")
            logger.info("✅ [ENGINE 2] UNSW-NB15 Model Trained & Saved.")
            
        except Exception as e:
            logger.error(f"❌ UNSW Training Failed: {e}")

    def _train_and_save(self, df, model_name):
        # 1. Сначала превращаем все в числа (float32) ПЕРЕД разделением
        # Это предотвращает ошибки SMOTE с типами данных
        X = df.drop(columns=['label'])
        y = df['label']
        
        # Принудительная конвертация во float32
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0).astype('float32')
            
        feature_names = list(X.columns)
        with open(f'{model_name}_features.json', 'w') as f:
            json.dump(feature_names, f)
            
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        
        # 2. Оптимизированный балансировщик
        train_data = pd.concat([X_train, y_train], axis=1)
        benign = train_data[train_data.label == 0]
        anomaly = train_data[train_data.label == 1]
        
        # ЛИМИТ: Максимум 30000 строк для скорости SMOTE
        if len(benign) > 30000: benign = benign.sample(30000, random_state=42)
        
        balanced = pd.concat([benign, anomaly])
        X_bal = balanced.drop(columns=['label'])
        y_bal = balanced['label']
        
        logger.info(f"   ⚖️ Applying SMOTE for {model_name} (Size: {len(X_bal)})...")
        smote = SMOTE(random_state=42)
        X_sm, y_sm = smote.fit_resample(X_bal, y_bal)
        
        logger.info(f"   🚀 Training XGBoost for {model_name}...")
        model = xgb.XGBClassifier(n_estimators=50, max_depth=6, learning_rate=0.1, n_jobs=-1, tree_method="hist")
        model.fit(X_sm, y_sm)
        
        joblib.dump(model, f'{model_name}_model.pkl')
        
        preds = model.predict(X_test)
        print(f"\n--- {model_name.upper()} REPORT ---")
        print(classification_report(y_test, preds))
        
        del df, X, y, X_sm, y_sm
        gc.collect()

if __name__ == "__main__":
    trainer = DualEngineTrainer()
    trainer.train_cicids_engine()
    print("-" * 30)
    trainer.train_unsw_engine()