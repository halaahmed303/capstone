# ====================== IMPORTS ======================
import wfdb
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ====================== إعدادات ======================
# غيري الاسم ده حسب الداتا اللي حملتيها
RECORD_NAME = 'p000001-2112-12-12-12-12'          # مثال
PB_DIR = 'mimic3wdb-matched/1.0/p00'              # المجلد اللي فيه الداتا

# ====================== الخطوة 1: قراءة الداتا ======================
print("جاري قراءة الداتا...")
record = wfdb.rdrecord(RECORD_NAME, pb_dir=PB_DIR)

print("أسماء السيجنالز:", record.sig_name)
print("معدل العينة:", record.fs)
print("شكل الداتا:", record.p_signal.shape)

# ====================== الخطوة 2: استخراج HR من ECG أو PLETH ======================
def extract_hr(signal, fs, method='ecg'):
    if method == 'ecg':
        peaks, _ = find_peaks(signal, distance=fs*0.6, height=0.3*np.max(signal))
    else:
        peaks, _ = find_peaks(signal, distance=fs*0.6, height=0.2*np.max(signal))
    
    if len(peaks) < 2:
        return np.nan
    rr = np.diff(peaks) / fs * 1000
    hr = 60 * 1000 / np.mean(rr)
    return hr

# ====================== الخطوة 3: استخراج SpO2 من numerics ======================
def extract_spo2(numerics_name, pb_dir):
    numerics = wfdb.rdrecord(numerics_name, pb_dir=pb_dir)
    if 'SpO2' in numerics.sig_name:
        idx = numerics.sig_name.index('SpO2')
        return numerics.p_signal[:, idx]
    return None

# ====================== الخطوة 4: Feature Extraction ======================
def extract_features(hr_list, spo2_list):
    df = pd.DataFrame({'HR': hr_list, 'SpO2': spo2_list})
    features = {
        'hr_mean': df['HR'].mean(),
        'hr_std': df['HR'].std(),
        'spo2_mean': df['SpO2'].mean(),
        'spo2_std': df['SpO2'].std(),
        'hr_spo2_corr': df['HR'].corr(df['SpO2'])
    }
    return features

# ====================== الخطوة 5: Anomaly Detection ======================
def run_anomaly(features_df):
    model = IsolationForest(contamination=0.05, random_state=42)
    features_df['anomaly'] = model.fit_predict(features_df)
    return features_df

# ====================== الخطوة 6: Supervised Learning ======================
def run_supervised(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

# ====================== التنفيذ ======================
print("\nبدء التنفيذ...")

# مثال: استخراج HR من الـ PLETH (القناة الثانية)
pleth = record.p_signal[:, record.sig_name.index('PLETH')]
hr_value = extract_hr(pleth, record.fs, method='pleth')
print(f"Heart Rate المستخرجة: {hr_value:.1f} bpm")

# مثال: استخراج SpO2 (غيري الاسم)
# spo2 = extract_spo2('p000001-2112-12-12-12-12n', PB_DIR)

print("\nالكود جاهز للاستخدام!")