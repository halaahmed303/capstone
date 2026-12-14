#main.py
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import requests

BASE_DIR = Path(__file__).resolve().parent
LOG_CSV_PATH = BASE_DIR / "sensor_delta_log.csv"

# ==========================================
# 1. إعدادات الإرسال والبازر (Raspberry Pi)
# ==========================================
ENABLE_BUZZER = True
BUZZER_PIN = 15          # (GPIO.BOARD) على البريدبورد

ENABLE_FIREBASE = True
FIREBASE_URL = (
    "https://nicu-3c4f2-default-rtdb.firebaseio.com/incubator_data.json"
)
ENABLE_TELEGRAM = True
TELEGRAM_BOT_TOKEN = "9086118762:AAEUo7nalQsiQM3vTkkOx8MamT98Ab5VCTU"
TELEGRAM_CHAT_ID = "6405142377"

SAMPLE_INTERVAL_SEC = 2.0      # فترة أخذ القراءات بالثواني
ALERT_COOLDOWN_SEC = 15.0      # أقل فاصل بين تنبيهين متتاليين لنفس الحالة


# ==========================================
# 2. تهيئة وتحكم البازر على بن 15
# ==========================================
try:
    import RPi.GPIO as GPIO

    GPIO.setmode(GPIO.BOARD)
    GPIO.setwarnings(False)
    GPIO.setup(BUZZER_PIN, GPIO.OUT)
    GPIO.output(BUZZER_PIN, GPIO.LOW)
    GPIO_AVAILABLE = True
except Exception:
    GPIO_AVAILABLE = False


def trigger_buzzer(alert_active: bool, pulse_sec: float = 0.35) -> None:
    if not ENABLE_BUZZER or not GPIO_AVAILABLE:
        return
    if alert_active:
        GPIO.output(BUZZER_PIN, GPIO.HIGH)
        time.sleep(min(pulse_sec, 0.5))
        GPIO.output(BUZZER_PIN, GPIO.LOW)
    else:
        GPIO.output(BUZZER_PIN, GPIO.LOW)


# ==========================================
# 3. قراءة السينسورات (اربطي هنا دوال مكتباتك الفعلية)
# ==========================================
def read_sensors() -> dict:
    # TODO: استبدلي القيم دي بقراءات السينسورات الحقيقية
    return {
        "heart_rate_bpm": 135.0,
        "oxygen_saturation": 97.0,
        "respiratory_rate_bpm": 42.0,
        "ambient_temp_c": 32.0,
        "ecg_irregular": False,
        "door_open": False,
    }
# ==========================================
# 4. دالة تحديد حالات الخطر الـ 5 (curr vs _prev1)
# ==========================================
def detect_risk_scenarios(curr: dict, prev: dict) -> tuple[list[str], dict]:
    hr = float(curr["heart_rate_bpm"])
    spo2 = float(curr["oxygen_saturation"])
    rr = float(curr.get("respiratory_rate_bpm", 40.0))
    amb_t = float(curr.get("ambient_temp_c", prev["ambient_temp_c"]))
    ecg_irr = bool(curr.get("ecg_irregular", False))

    hr_diff = hr - float(prev["heart_rate_bpm"])
    spo2_diff = spo2 - float(prev["oxygen_saturation"])
    amb_diff = amb_t - float(prev["ambient_temp_c"])

    deltas = {
        "hr_diff": round(hr_diff, 2),
        "spo2_diff": round(spo2_diff, 2),
        "amb_diff": round(amb_diff, 2),
    }

    scenarios = []

    # 1. Apnea / Collapse
    if (spo2 < 85 and hr < 90) and (spo2_diff < 0 and hr_diff < 0):
        scenarios.append("1. Apnea / Collapse")

    # 2. Circulatory Shock
    if (hr > 175 and spo2 < 90) and (hr_diff > 10 or spo2_diff < 0):
        scenarios.append("2. Circulatory Shock")

    # 3. Acute Hypoxemia / Respiratory Distress
    if (spo2 < 92 and spo2_diff <= 0) or (rr > 60):
        scenarios.append("3. Acute Hypoxemia / Respiratory Distress")

    # 4. Severe Arrhythmia
    if ecg_irr or abs(hr_diff) >= 25:
        scenarios.append("4. Severe Arrhythmia")

    # 5. Severe Thermal Stress
    if abs(amb_diff) >= 1.5 and (hr > 170 or hr < 100 or spo2 < 90):
        scenarios.append("5. Severe Thermal Stress")

    return scenarios, deltas


# ==========================================
# 5. إرسال البيانات والتنبيهات (ThingsBoard + Telegram)
# ==========================================
def send_telemetry_and_alerts(
    curr: dict,
    deltas: dict,
    all_scenarios: list[str],      # كل الحالات المكتشفة حالياً (لـ Firebase)
    new_telegram_alerts: list[str], # الحالات الجديدة خارج الـ Cooldown (لـ Telegram)
    latency_ms: float,
) -> float:
    net_t0 = time.perf_counter()

    payload = {
        "heart_rate": curr["heart_rate_bpm"],
        "spo2": curr["oxygen_saturation"],
        "temp": curr["ambient_temp_c"],
        "humidity": curr.get("humidity", 50.0),
        "ecg": curr.get("ecg", 0.0),
        "door_status": "Open" if curr.get("door_open", False) else "Closed",
        "timestamp": int(time.time()),
        "rr": curr["respiratory_rate_bpm"],
        "hr_diff": deltas["hr_diff"],
        "spo2_diff": deltas["spo2_diff"],
        "amb_diff": deltas["amb_diff"],
        "latency_ms": round(latency_ms, 3),
        "alert_active": int(len(all_scenarios) > 0),
        "scenarios": ", ".join(all_scenarios) if all_scenarios else "NONE",
    }

    if ENABLE_FIREBASE:
        try:
            resp = requests.patch(FIREBASE_URL, json=payload, timeout=5)
            if resp.status_code not in (200, 204):
                print(f"[Firebase HTTP {resp.status_code}] {resp.text}")
        except Exception as exc:
            print(f"[Firebase Error] {exc}")

    if ENABLE_TELEGRAM and new_telegram_alerts:
        msg = (
            "🚨 *NICU Edge Risk Alert*\n"
            f"*Scenarios:* {', '.join(new_telegram_alerts)}\n"
            f"*SpO2:* {curr['oxygen_saturation']}% (Δ {deltas['spo2_diff']:+.1f})\n"
            f"*HR:* {curr['heart_rate_bpm']} bpm (Δ {deltas['hr_diff']:+.1f})\n"
            f"*Temp:* {curr['ambient_temp_c']} °C (Δ {deltas['amb_diff']:+.2f})\n"
            f"*Door Open:* {curr.get('door_open', False)}\n"
            f"*Buzzer Pin:* GPIO {BUZZER_PIN}\n"
            f"*Processing Time:* {latency_ms:.3f} ms"
        )
        try:
            url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
            requests.post(
                url,
                json={
                    "chat_id": TELEGRAM_CHAT_ID,
                    "text": msg,
                    "parse_mode": "Markdown",
                },
                timeout=3,
            )
        except Exception as exc:
            print(f"[Telegram Error] {exc}")

    return (time.perf_counter() - net_t0) * 1000

# ==========================================
# 6. تسجيل اللوج لحفظ البيانات ورسم Delta Plot لاحقاً
# ==========================================
def append_log(row: dict) -> None:
    file_exists = LOG_CSV_PATH.exists()
    fieldnames = [
        "timestamp",
        "hr",
        "spo2",
        "rr",
        "temp",
        "door_open",
        "hr_diff",
        "spo2_diff",
        "amb_diff",
        "proc_latency_ms",
        "net_latency_ms",
        "alert_triggered",
        "scenarios",
    ]
    with LOG_CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ==========================================
# 7. الحلقة الرئيسية على الـ Raspberry Pi
# ==========================================
def main() -> None:
    print(f"Starting NICU Edge Monitor (Buzzer on GPIO {BUZZER_PIN})...")
    prev_reading = read_sensors()
    last_alert_time = {}

    try:
        while True:
            loop_start = time.perf_counter()

            curr_reading = read_sensors()

            # قياس زمن المعالجة وتحديد الحالة
            proc_t0 = time.perf_counter()
            scenarios, deltas = detect_risk_scenarios(curr_reading, prev_reading)
            proc_latency_ms = (time.perf_counter() - proc_t0) * 1000

            # فلترة التنبيهات المكررة بنفس الحالة خلال فترة Cooldown
            now_epoch = time.time()
            active_alerts = []
            for sc in scenarios:
                prev_t = last_alert_time.get(sc, 0.0)
                if now_epoch - prev_t >= ALERT_COOLDOWN_SEC:
                    active_alerts.append(sc)
                    last_alert_time[sc] = now_epoch

            # تشغيل البازر محلياً إذا كان هناك خطر نشط
            has_risk = len(scenarios) > 0
            trigger_buzzer(alert_active=has_risk, pulse_sec=0.35)

            # إرسال البيانات والتنبيهات الخارجية عند وجود تنبيهات جديدة مفعّلة
            net_latency_ms = send_telemetry_and_alerts(
             curr_reading, deltas, scenarios, active_alerts, proc_latency_ms
            )

            ts = datetime.now(timezone.utc).isoformat()
            append_log({
                "timestamp": ts,
                "hr": curr_reading["heart_rate_bpm"],
                "spo2": curr_reading["oxygen_saturation"],
                "rr": curr_reading["respiratory_rate_bpm"],
                "temp": curr_reading["ambient_temp_c"],
                "door_open": int(bool(curr_reading.get("door_open", False))),
                "hr_diff": deltas["hr_diff"],
                "spo2_diff": deltas["spo2_diff"],
                "amb_diff": deltas["amb_diff"],
                "proc_latency_ms": round(proc_latency_ms, 5),
                "net_latency_ms": round(net_latency_ms, 3),
                "alert_triggered": int(len(active_alerts) > 0),
                "scenarios": " | ".join(active_alerts) if active_alerts else "NONE",
            })

            status_txt = ", ".join(active_alerts) if active_alerts else ("RISK_COOLDOWN" if has_risk else "NORMAL")
            print(
                f"[{ts}] HR={curr_reading['heart_rate_bpm']} (Δ{deltas['hr_diff']:+.1f}) | "
                f"SpO2={curr_reading['oxygen_saturation']}% (Δ{deltas['spo2_diff']:+.1f}) | "
                f"Proc={proc_latency_ms:.4f}ms | {status_txt}"
            )

            # تحديث القراءة السابقة للدورة القادمة
            prev_reading = curr_reading

            elapsed = time.perf_counter() - loop_start
            sleep_time = max(0.0, SAMPLE_INTERVAL_SEC - elapsed)
            time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nStopped cleanly. Log saved at:", LOG_CSV_PATH)
    finally:
        if GPIO_AVAILABLE:
            GPIO.output(BUZZER_PIN, GPIO.LOW)
            GPIO.cleanup()


if __name__ == "__main__":
    main()