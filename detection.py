import pandas as pd
import joblib
import json
import numpy as np
import logging
import os
from sklearn.metrics import classification_report, accuracy_score, f1_score

# Логирование
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [IDS_SYSTEM] - %(message)s')
logger = logging.getLogger(__name__)

class DualEngineIDS:
    def __init__(self):
        self.cic_model = None
        self.unsw_model = None
        self.cic_feats = []
        self.unsw_feats = []
        self._load_system()
        
    def _load_system(self):
        """Загрузка весов и конфигурации признаков"""
        try:
            # Загрузка моделей
            if os.path.exists('xgb_ids_model.pkl'):
                self.cic_model = joblib.load('xgb_ids_model.pkl')
            if os.path.exists('xgb_unsw_model.pkl'):
                self.unsw_model = joblib.load('xgb_unsw_model.pkl')
            
            if not self.cic_model or not self.unsw_model:
                print("⚠️ Внимание: Не все модели найдены. Запустите train.py.")

            # Загрузка списков признаков (попытка загрузить json, иначе из модели)
            try:
                with open('cic_ids_features.json', 'r') as f: self.cic_feats = json.load(f)
            except:
                if self.cic_model: self.cic_feats = self.cic_model.get_booster().feature_names
                
            try:
                with open('unsw_nb15_features.json', 'r') as f: self.unsw_feats = json.load(f)
            except:
                 if self.unsw_model: self.unsw_feats = self.unsw_model.get_booster().feature_names
            
            print("✅ SYSTEM READY: Движки инициализированы.")
        except Exception as e:
            print(f"❌ SYSTEM ERROR: Ошибка загрузки: {e}")

    def _align_features(self, df, required_features):
        """Выравнивание колонок под модель"""
        if not required_features: return df
        
        aligned_df = pd.DataFrame(columns=required_features)
        common_cols = list(set(df.columns) & set(required_features))
        aligned_df[common_cols] = df[common_cols]
        aligned_df = aligned_df.fillna(0)
        
        # Принудительная конвертация в float32
        for col in aligned_df.columns:
             aligned_df[col] = pd.to_numeric(aligned_df[col], errors='coerce').fillna(0).astype('float32')
             
        return aligned_df[required_features]

    def scan_traffic(self, new_data_path):
        """
        Сканирует файл. 
        Если есть метки (label) - выводит Accuracy.
        Если нет меток - выводит только алерты.
        """
        if not os.path.exists(new_data_path):
            print(f"❌ Файл не найден: {new_data_path}")
            return

        print(f"\n🔎 Сканирование файла: {new_data_path} ...")
        
        try:
            # Загрузка
            if new_data_path.endswith('.parquet'):
                df = pd.read_parquet(new_data_path)
            else:
                df = pd.read_csv(new_data_path, encoding='cp1252', low_memory=False)
        except Exception as e:
            print(f"Ошибка чтения файла: {e}")
            return
            
        # Очистка имен колонок
        df.columns = [c.strip().lower() for c in df.columns]
        if 'timestamp' in df.columns: df = df.drop(columns=['timestamp'])
        
        # Проверка наличия правильных ответов (для расчета Accuracy)
        y_true = None
        if 'label' in df.columns:
            # Приводим метки к int (0/1)
            df['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(0).astype(int)
            y_true = df['label'].values
            df = df.drop(columns=['label'])
            print("ℹ️ Обнаружены метки (label). Включаю режим расчета точности...")

        # --- PREDICTION ---
        risk_cic = np.zeros(len(df))
        risk_unsw = np.zeros(len(df))

        # Движок 1: CIC-IDS
        if self.cic_model:
            try:
                X_cic = self._align_features(df, self.cic_feats)
                risk_cic = self.cic_model.predict_proba(X_cic)[:, 1]
            except Exception as e:
                # print(f"Info: CIC engine skipped packet batch ({e})")
                pass

        # Движок 2: UNSW-NB15
        if self.unsw_model:
            try:
                X_unsw = self._align_features(df, self.unsw_feats)
                risk_unsw = self.unsw_model.predict_proba(X_unsw)[:, 1]
            except Exception as e:
                pass

        # АНСАМБЛЬ (Max Voting)
        final_risk = np.maximum(risk_cic, risk_unsw)
        y_pred = (final_risk > 0.5).astype(int) # Порог 50%
        
        # --- ОТЧЕТ ---
        alerts = np.sum(y_pred)
        
        print("\n" + "="*40)
        print(f"РЕЗУЛЬТАТ СКАН ИРОВАНИЯ")
        print("="*40)
        print(f"Всего пакетов: {len(df)}")
        print(f"Обнаружено угроз: {alerts}")
        
        if alerts > 0:
            logger.warning(f"🚨 Внимание! Найдено {alerts} вредоносных пакетов!")
        else:
            logger.info("✅ Трафик чист.")

        # --- ЕСЛИ ЕСТЬ ОТВЕТЫ -> ПОКАЗАТЬ ACCURACY ---
        if y_true is not None:
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred)
            
            print("\n📊 МЕТРИКИ ТОЧНОСТИ (TEST MODE)")
            print("-" * 30)
            print(f"Accuracy:  {acc:.2%}")
            print(f"F1 Score:  {f1:.4f}")
            print("-" * 30)
            print("\nПолный отчет:")
            print(classification_report(y_true, y_pred, target_names=['Normal', 'Attack']))

# Пример запуска
if __name__ == "__main__":
    ids = DualEngineIDS()
    
    # ПРИМЕР: Раскомментируйте, чтобы проверить файл
    # ids.scan_traffic("dataset_sample.csv")