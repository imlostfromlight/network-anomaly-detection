import joblib
import json

# 1. Восстанавливаем JSON для первой модели (CIC-IDS)
try:
    model_cic = joblib.load('xgb_ids_model.pkl')
    features_cic = model_cic.get_booster().feature_names
    # Если имена не сохранились внутри (бывает в старых версиях), придется брать из train.py
    if features_cic:
        with open('cic_ids_features.json', 'w') as f:
            json.dump(features_cic, f)
        print("✅ Файл cic_ids_features.json восстановлен.")
    else:
        print("⚠️ Не удалось извлечь признаки из xgb_ids_model.pkl")
except Exception as e:
    print(f"Ошибка с CIC моделью: {e}")

# 2. Восстанавливаем JSON для второй модели (UNSW)
try:
    model_unsw = joblib.load('xgb_unsw_model.pkl')
    features_unsw = model_unsw.get_booster().feature_names
    if features_unsw:
        with open('unsw_nb15_features.json', 'w') as f:
            json.dump(features_unsw, f)
        print("✅ Файл unsw_nb15_features.json восстановлен.")
    else:
        print("⚠️ Не удалось извлечь признаки из xgb_unsw_model.pkl")
except Exception as e:
    print(f"Ошибка с UNSW моделью: {e}")