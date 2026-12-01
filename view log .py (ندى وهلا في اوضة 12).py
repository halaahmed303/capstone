import os
import wfdb
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ====================== إعدادات ======================
RECORD_NAME = 'data'
LOCAL_DIR = '.'  # المجلد الحالي الموجود فيه ملف data (أو غيّريه لمسار المجلد لو في فولدر تاني)
REMOTE_DIR = 'mimic3wdb-matched/1.0/p00'


def load_record(record_name, local_dir='.', remote_dir=None):
    """يقرأ الريكورد من الجهاز أولاً، ولو مش موجود يجربه من السيرفر"""
    local_header = os.path.join(local_dir, f"{record_name}.hea")
    if os.path.exists(local_header):
        print(f"قراءة الملف محلياً من: {local_dir}")
        return wfdb.rdrecord(os.path.join(local_dir, record_name))
    elif remote_dir:
        print(f"الملف غير موجود محلياً، محاولة القراءة من: {remote_dir}")
        return wfdb.rdrecord(record_name, pn_dir=remote_dir)
    else:
        raise FileNotFoundError(f"لم يتم العثور على {local_header}")


def extract_hr(signal, fs, method='ecg'):
    """حساب معدل ضربات القلب (BPM) من إشارة ECG أو PLETH"""
    signal = np.asarray(signal, dtype=float)
    if len(signal) == 0 or np.all(np.isnan(signal)):
        return np.nan

    # استبدال القيم المفقودة مؤقتاً لحساب القمم بأمان
    clean_sig = pd.Series(signal).interpolate(limit_direction='both').to_numpy()
    height_ratio = 0.3 if method == 'ecg' else 0.2
    min_distance = max(1, int(fs * 0.4))  # مسافة دنيا بين النبضات

    peaks, _ = find_peaks(
        clean_sig,
        distance=min_distance,
        height=np.min(clean_sig) + height_ratio * (np.max(clean_sig) - np.min(clean_sig))
    )

    if len(peaks) < 2:
        return np.nan

    rr_ms = np.diff(peaks) / fs * 1000.0
    hr = 60000.0 / np.mean(rr_ms)
    return float(hr)


def extract_spo2(numerics_name, local_dir='.', remote_dir=None):
    """استخراج قناة SpO2 إن وجدت"""
    try:
        numerics = load_record(numerics_name, local_dir=local_dir, remote_dir=remote_dir)
        for name in numerics.sig_name:
            if 'spo2' in name.lower():
                idx = numerics.sig_name.index(name)
                return numerics.p_signal[:, idx]
    except Exception as e:
        print(f"تنبيه أثناء قراءة SpO2: {e}")
    return None


def build_window_features(record, window_sec=10):
    """تقسيم الإشارة إلى نوافذ زمنية واستخراج خصائص لكل نافذة"""
    fs = record.fs
    step = max(1, int(window_sec * fs))
    sig_names = [s.lower() for s in record.sig_name]

    # اختيار قناة PLETH أو ECG إن وجدت
    target_idx = None
    method = 'pleth'
    for candidate, m in [('pleth', 'pleth'), ('ecg', 'ecg'), ('ii', 'ecg'), ('v', 'ecg')]:
        for i, name in enumerate(sig_names):
            if candidate in name:
                target_idx = i
                method = m
                break
        if target_idx is not None:
            break

    if target_idx is None:
        target_idx = 0
        method = 'pleth'

    signal = record.p_signal[:, target_idx]
    rows = []

    for start in range(0, len(signal) - step + 1, step):
        seg = signal[start:start + step]
        hr = extract_hr(seg, fs, method=method)
        rows.append({
            'hr_est': hr,
            'sig_mean': float(np.nanmean(seg)),
            'sig_std': float(np.nanstd(seg)),
            'sig_min': float(np.nanmin(seg)),
            'sig_max': float(np.nanmax(seg)),
        })

    df = pd.DataFrame(rows).dropna().reset_index(drop=True)
    return df


def run_anomaly(features_df):
    """اكتشاف النوافذ غير المعتادة باستخدام IsolationForest"""
    if features_df.empty:
        return features_df
    model = IsolationForest(contamination=0.05, random_state=42)
    features_df = features_df.copy()
    features_df['anomaly'] = model.fit_predict(features_df)  # 1 طبيعي، -1 شاذ
    return features_df


def run_supervised_example(features_df):
    """مثال تدريبي لتصنيف النوافذ الطبيعية مقابل الشاذة وحساب الدقة"""
    if len(features_df) < 10:
        print("عدد النوافذ قليل لتدريب نموذج تصنيف حالياً.")
        return None

    df = run_anomaly(features_df)
    X = df[['hr_est', 'sig_mean', 'sig_std', 'sig_min', 'sig_max']]
    y = (df['anomaly'] == -1).astype(int)

    if y.nunique() < 2:
        print("كل العينات في فئة واحدة حالياً، نحتاج بيانات متنوعة لتقييم الدقة.")
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"دقة نموذج الاختبار (Accuracy): {acc * 100:.2f}%")
    return clf


# ====================== التنفيذ ======================
print("جاري قراءة البيانات...")
record = load_record(RECORD_NAME, local_dir=LOCAL_DIR, remote_dir=REMOTE_DIR)

print("أسماء القنوات (Signals):", record.sig_name)
print("معدل أخذ العينات (fs):", record.fs)
print("شكل البيانات (Shape):", record.p_signal.shape)

# حساب معدل النبض على الإشارة الكاملة كاختبار سريع
sig_names_lower = [s.lower() for s in record.sig_name]
if 'pleth' in sig_names_lower:
    idx = sig_names_lower.index('pleth')
    hr_val = extract_hr(record.p_signal[:, idx], record.fs, method='pleth')
    print(f"Heart Rate التقريبية (PLETH): {hr_val:.1f} bpm")
else:
    hr_val = extract_hr(record.p_signal[:, 0], record.fs, method='ecg')
    print(f"Heart Rate التقريبية (القناة الأولى): {hr_val:.1f} bpm")

# بناء جدول خصائص النوافذ وتشغيل الفحص
features_df = build_window_features(record, window_sec=10)
print("عدد النوافذ المستخرجة:", len(features_df))
print(features_df.head())

features_df = run_anomaly(features_df)
if 'anomaly' in features_df.columns:
    print("توزيع القراءات (1 = طبيعي، -1 = شاذ):")
    print(features_df['anomaly'].value_counts())

run_supervised_example(features_df)
print("\nتم التنفيذ بنجاح!")