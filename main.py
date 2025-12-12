import joblib
import numpy as np
import pandas as pd
import sys
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.base import BaseEstimator, TransformerMixin

# --- 1. DEFINISI KELAS (Wajib sama persis dengan kode.py) ---
class BankFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        df_eng = X.copy()
        
        # Apakah ini nasabah baru?
        df_eng['is_new_customer'] = (df_eng['pdays'] == 999).astype(int)
        
        # Apakah nasabah sering ditelepon?
        df_eng['high_contact_pressure'] = (df_eng['campaign'] > 4).astype(int)
        
        # Kondisi pasar
        df_eng['market_condition'] = df_eng['euribor3m'] * df_eng['cons.conf.idx']
        
        # Segmentasi Umur
        conditions = [
            (df_eng['age'] < 30),
            (df_eng['age'] >= 30) & (df_eng['age'] <= 60),
            (df_eng['age'] > 60)
        ]
        df_eng['life_stage'] = np.select(conditions, [0, 1, 2], default=1)
        return df_eng

# --- 2. PATCH (Supaya Joblib tidak bingung lokasi kelas) ---
try:
    sys.modules['__main__'].BankFeatureEngineer = BankFeatureEngineer
except AttributeError:
    pass

# --- 3. SETUP APLIKASI ---
app = FastAPI()
model_filename = "model.pkl" # Pastikan nama file ini sesuai dengan yg ada di folder

model = None
try:
    # Load model menggunakan Joblib
    model = joblib.load(model_filename)
    print("✅ Model berhasil di-load!")
except Exception as e:
    print(f"❌ Error loading model: {e}")

# --- 4. DEFINISI DATA INPUT ---
class InputData(BaseModel):
    age: int
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str
    contact: str
    month: str
    day_of_week: str
    campaign: int
    pdays: int
    previous: int
    poutcome: str
    # Karena di Python variable gak boleh ada titik, kita pakai underscore dulu
    emp_var_rate: float
    cons_price_idx: float
    cons_conf_idx: float
    euribor3m: float
    nr_employed: float

    def to_dataframe(self):
        data = self.dict()
        # Kita kembalikan nama kolom agar sesuai dengan dataset asli (pakai titik)
        column_map = {
            "emp_var_rate": "emp.var.rate",
            "cons_price_idx": "cons.price.idx",
            "cons_conf_idx": "cons.conf.idx",
            "nr_employed": "nr.employed"
        }
        for py_name, real_name in column_map.items():
            data[real_name] = data.pop(py_name)
        return pd.DataFrame([data])

@app.get("/")
def home():
    return {"message": "Bank Marketing API is Ready!"}

@app.post("/predict")
def predict(input_data: InputData):
    if model is None:
        return {"error": "Model belum terload. Cek log server."}
    
    # Konversi data ke DataFrame
    df = input_data.to_dataframe()
    
    try:
        # Prediksi Probabilitas (karena pakai calibrated classifier)
        prediction_prob = model.predict_proba(df)[:, 1][0]
        
        # Threshold (bisa disesuaikan, default 0.5)
        is_deposit = prediction_prob > 0.5
        
        return {
            "prediction": "Yes (Deposit)" if is_deposit else "No (Deposit)",
            "probability": float(prediction_prob),
            "status": "Success"
        }
    except Exception as e:
        return {"error": str(e)}