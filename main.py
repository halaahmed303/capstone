# main.py - Real Hardware Sensors + AI Environment Prediction + Firebase & Telegram
import csv
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

# مكتبات الهاردوير على Raspberry Pi
import board
import adafruit_dht
from smbus2 import SMBus
from gpiozero import DigitalInputDevice
from gpiozero.pins.lgpio import LGPIOFactory

try:
    import RPi.GPIO as GPIO
    GPIO.setmode(GPIO.BOARD)
    GPIO.setwarnings(False)
    GPIO_AVAILABLE = True
except Exception:
    GPIO_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent
LOG_CSV_PATH = BASE_DIR / "sensor_delta_log.csv"
INCUBATOR_MODEL_PATH = BASE_DIR / "incubator_model_v3.joblib"

# ==========================================
# 1. إعدادات الهاردوير والاتصال (نفس توصيلاتك في sensor_test.py)
# ==========================================
DHT_PIN = board.D4       # Physical pin 7
DOOR_GPIO = 17           # Physical pin 11 (BCM)
BUZZER_PIN = 15          # Physical pin 15 (BOARD)
ADS_ADDR = 0x48          # ADS1115 (AD8232 ECG)
MAX_ADDR = 0x57          # MAX30102 (HR & SpO2)
DOOR_CLOSED_WHEN_CONTACT_CLOSED = True

ENABLE_BUZZER = True
ENABLE_FIREBASE = True
FIREBASE_URL = "https://nicu-3c4f2-default-rtdb.firebaseio.com/incubator_data.json"

ENABLE_TELEGRAM = True
TELEGRAM_BOT_TOKEN = "9086118762:AAEUo7nalQsiQM3vTkkOx8MamT98Ab5VCTU"
TELEGRAM_CHAT_ID = "6405142377"

SAMPLE_INTERVAL_SEC = 2.0
ALERT_COOLDOWN_SEC = 15.0
INCUBATOR_TYPE = 1

# ==========================================
# 2. تحميل موديل الـ AI
# ==========================================
try:
    saved_bundle = joblib.load(INCUBATOR_MODEL_PATH)
    env_model = saved_bundle["model"] if isinstance(saved_bundle, dict) else saved_bundle
    print("[AI] incubator_model_v3 loaded successfully.")
except Exception as e:
    env_model = None
    print(f"[AI Warning] Model not loaded: {e}")

# ==========================================
# 3. تهيئة السنسورات الحقيقية (DHT22, Door, I2C, Buzzer)
# ==========================================
if ENABLE_BUZZER and GPIO_AVAILABLE:
    GPIO.setup(BUZZER_PIN, GPIO.OUT)
    GPIO.output(BUZZER_PIN, GPIO.LOW)

try:
    i2c_bus = SMBus(1)
    print("[HW] I2C Bus initialized.")
except Exception as e:
    i2c_bus = None
    print(f"[HW Warning] I2C error: {e}")

try:
    dht_device = adafruit_dht.DHT22(DHT_PIN, use_pulseio=False)
    print("[HW] DHT22 initialized.")
except Exception as e:
    dht_device = None
    print(f"[HW Warning] DHT22 error: {e}")

try:
    gpio_factory = LGPIOFactory()
    door_sensor = DigitalInputDevice(
        DOOR_GPIO, pull_up=True, bounce_time=0.05, pin_factory=gpio_factory
    )
    print("[HW] Magnetic Door sensor initialized.")
except Exception as e:
    door_sensor = None
    print(f"[HW Warning] Door sensor error: {e}")

# الاحتفاظ بآخر قراءة صالحة للسنسورات لتجنب أخطاء القراءة اللحظية
last_valid = {
    "heart_rate_bpm": 135.0,
    "oxygen_saturation": 97.0,
    "respiratory_rate_bpm": 42.0,
    "ambient_temp_c": 36.6,
    "humidity": 55.0,
    "ecg": 0.0,
    "ecg_irregular": False,
    "door_open": False,
}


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
# 4. دوال قراءة السنسورات الحقيقية (من sensor_test.py)
# ==========================================
def read_ecg_voltage(bus) -> float:
    config = 0xC383
    bus.write_i2c_block_data(ADS_ADDR, 0x01, [(config >> 8) & 0xFF, config & 0xFF])
    deadline = time.monotonic() + 0.15
    while True:
        status = bus.read_i2c_block_data(ADS_ADDR, 0x01, 2)
        if status[0] & 0x80:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("ADS1115 timeout")
        time.sleep(0.002)

    data = bus.read_i2c_block_data(ADS_ADDR, 0x00, 2)
    raw = (data[0] << 8) | data[1]
    if raw & 0x8000:
        raw -= 65536
    return round(raw * 4.096 / 32768.0, 4)


def read_max30102_vitals(bus, num_samples: int = 35) -> tuple[float, float]:
    """قراءة عينة سريعة من MAX30102 وحساب SpO2 والنبض"""
    part_id = bus.read_byte_data(MAX_ADDR, 0xFF)
    if part_id != 0x15:
        raise RuntimeError(f"Unexpected MAX part ID: 0x{part_id:02X}")

    bus.write_byte_data(MAX_ADDR, 0x09, 0x80)
    try:
        bus.write_byte_data(MAX_ADDR, 0x02, 0x00)
        bus.write_byte_data(MAX_ADDR, 0x03, 0x00)
        for reg in (0x04, 0x05, 0x06):
            bus.write_byte_data(MAX_ADDR, reg, 0x00)
        bus.write_byte_data(MAX_ADDR, 0x08, 0x00)
        bus.write_byte_data(MAX_ADDR, 0x0A, 0x27)
        bus.write_byte_data(MAX_ADDR, 0x0C, 0x24)
        bus.write_byte_data(MAX_ADDR, 0x0D, 0x24)
        bus.write_byte_data(MAX_ADDR, 0x09, 0x03)

        reds, irs = [], []
        deadline = time.monotonic() + 0.6
        while len(reds) < num_samples and time.monotonic() < deadline:
            w_ptr = bus.read_byte_data(MAX_ADDR, 0x04) & 0x1F
            r_ptr = bus.read_byte_data(MAX_ADDR, 0x06) & 0x1F
            if w_ptr != r_ptr:
                data = bus.read_i2c_block_data(MAX_ADDR, 0x07, 6)
                red = ((data[0] << 16) | (data[1] << 8) | data[2]) & 0x3FFFF
                ir = ((data[3] << 16) | (data[4] << 8) | data[5]) & 0x3FFFF
                reds.append(red)
                irs.append(ir)
            else:
                time.sleep(0.005)

        if len(reds) < 10:
            raise TimeoutError("Not enough MAX30102 samples")

        red_arr = np.array(reds, dtype=float)
        ir_arr = np.array(irs, dtype=float)

        # لو مفيش صباع على السنسور (إشارة ضعيفة جداً) رجّع القراءة السابقة
        if np.mean(ir_arr) < 10000:
            return last_valid["heart_rate_bpm"], last_valid["oxygen_saturation"]

        # حساب R-ratio ومعادلة المعايرة (SpO2 = A - B * R)
        ac_red = np.std(red_arr)
        dc_red = np.mean(red_arr)
        ac_ir = np.std(ir_arr)
        dc_ir = np.mean(ir_arr)

        r_ratio = (ac_red / dc_red) / (ac_ir / dc_ir) if (dc_red > 0 and ac_ir > 0 and dc_ir > 0) else 0.5
        spo2 = 110.0 - 25.0 * r_ratio
        spo2 = float(np.clip(round(spo2, 1), 70.0, 100.0))

        # تقدير النبض من تذبذب إشارة IR
        ir_centered = ir_arr - np.mean(ir_arr)
        zero_crossings = np.where(np.diff(np.sign(ir_centered)))[0]
        if len(zero_crossings) >= 2:
            # معدل العينة 100Hz
            avg_half_period_sec = np.mean(np.diff(zero_crossings)) / 100.0
            hr = 60.0 / (2.0 * avg_half_period_sec) if avg_half_period_sec > 0 else last_valid["heart_rate_bpm"]
            hr = float(np.clip(round(hr, 1), 60.0, 210.0))
        else:
            hr = last_valid["heart_rate_bpm"]

        return hr, spo2
    finally:
        bus.write_byte_data(MAX_ADDR, 0x09, 0x83)


def read_sensors() -> dict:
    # 1. قراءة الحرارة والرطوبة من DHT22
    if dht_device is not None:
        try:
            t = dht_device.temperature
            h = dht_device.humidity
            if t is not None and h is not None:
                last_valid["ambient_temp_c"] = round(float(t), 2)
                last_valid["humidity"] = round(float(h), 2)
        except Exception:
            pass  # DHT22 بيفوت قراءة أحياناً، فبنحتفظ بآخر قراءة صحيحة

    # 2. قراءة سنسور الباب المغناطيسي
    if door_sensor is not None:
        try:
            contact_closed = door_sensor.pin.state == 0
            door_closed = contact_closed if DOOR_CLOSED_WHEN_CONTACT_CLOSED else not contact_closed
            last_valid["door_open"] = not door_closed
        except Exception:
            pass

    # 3. قراءة ECG من ADS1115
    if i2c_bus is not None:
        try:
            volts = read_ecg_voltage(i2c_bus)
            last_valid["ecg"] = volts
            # لو الفولت خرج بره النطاق الطبيعي للنبضة المنتظمة
            last_valid["ecg_irregular"] = (volts > 3.2 or volts < 0.2)
        except Exception:
            pass

        # 4. قراءة النبض والأكسجين من MAX30102
        try:
            hr, spo2 = read_max30102_vitals(i2c_bus)
            last_valid["heart_rate_bpm"] = hr
            last_valid["oxygen_saturation"] = spo2
        except Exception:
            pass

    return dict(last_valid)


# ==========================================
# 5. توقع الحرارة والرطوبة القادمة بالموديل (AI)
# ==========================================
def predict_next_environment(curr: dict, prev: dict) -> tuple[float, float]:
    curr_t = float(curr["ambient_temp_c"])
    prev_t = float(prev["ambient_temp_c"])
    curr_h = float(curr["humidity"])
    prev_h = float(prev["humidity"])

    if env_model is None:
        return curr_t, curr_h

    input_df = pd.DataFrame([{
        "Incubator Type": INCUBATOR_TYPE,
        "Current Hour": datetime.now().hour,
        "Temperature Previous": prev_t,
        "Temperature Current": curr_t,
        "Temperature Change": curr_t - prev_t,
        "Humidity Previous": prev_h,
        "Humidity Current": curr_h,
        "Humidity Change": curr_h - prev_h,
    }])

    pred_t, pred_h = env_model.predict(input_df)[0]
    return round(float(pred_t), 2), round(float(pred_h), 2)


# ==========================================
# 6. تحديد حالات الخطر الـ 5
# ==========================================
def detect_risk_scenarios(curr: dict, prev: dict) -> tuple[list[str], dict]:
    hr = float(curr["heart_rate_bpm"])
    spo2 = float(curr["oxygen_saturation"])
    rr = float(curr.get("respiratory_rate_bpm", 40.0))
    amb_t = float(curr["ambient_temp_c"])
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
    if (spo2 < 85 and hr < 90) and (spo2_diff < 0 and hr_diff < 0):
        scenarios.append("1. Apnea / Collapse")
    if (hr > 175 and spo2 < 90) and (hr_diff > 10 or spo2_diff < 0):
        scenarios.append("2. Circulatory Shock")
    if (spo2 < 92 and spo2_diff <= 0) or (rr > 60):
        scenarios.append("3. Acute Hypoxemia / Respiratory Distress")
    if ecg_irr or abs(hr_diff) >= 25:
        scenarios.append("4. Severe Arrhythmia")
    if abs(amb_diff) >= 1.5 and (hr > 170 or hr < 100 or spo2 < 90):
        scenarios.append("5. Severe Thermal Stress")
    if curr.get("door_open", False):
        scenarios.append("6. Incubator Door Opened")

    return scenarios, deltas


# ==========================================
# 7. إرسال البيانات والتنبيهات (Firebase + Telegram)
# ==========================================
def send_telegram_message(text: str) -> None:
    if not ENABLE_TELEGRAM:
        return
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        resp = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"},
            timeout=5,
        )
        if resp.status_code != 200:
            print(f"[Telegram HTTP {resp.status_code}] {resp.text}")
    except Exception as exc:
        print(f"[Telegram Error] {exc}")


def send_telemetry_and_alerts(
    curr: dict,
    deltas: dict,
    pred_temp: float,
    pred_hum: float,
    all_scenarios: list[str],
    new_telegram_alerts: list[str],
    latency_ms: float,
) -> float:
    net_t0 = time.perf_counter()

    payload = {
        "heart_rate": curr["heart_rate_bpm"],
        "spo2": curr["oxygen_saturation"],
        "temp": curr["ambient_temp_c"],
        "humidity": curr["humidity"],
        "pred_temp_next": pred_temp,
        "pred_humidity_next": pred_hum,
        "ecg": curr["ecg"],
        "door_status": "Open" if curr["door_open"] else "Closed",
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

    if new_telegram_alerts:
        msg = (
            "🚨 *NICU Edge Risk Alert*\n"
            f"*Scenarios:* {', '.join(new_telegram_alerts)}\n"
            f"*SpO2:* {curr['oxygen_saturation']}% (Δ {deltas['spo2_diff']:+.1f})\n"
            f"*HR:* {curr['heart_rate_bpm']} bpm (Δ {deltas['hr_diff']:+.1f})\n"
            f"*Temp:* {curr['ambient_temp_c']} °C → *Pred:* {pred_temp} °C\n"
            f"*Humidity:* {curr['humidity']}% → *Pred:* {pred_hum}%\n"
            f"*ECG:* {curr['ecg']} V\n"
            f"*Door:* {'OPEN' if curr['door_open'] else 'CLOSED'}\n"
            f"*Processing Time:* {latency_ms:.3f} ms"
        )
        send_telegram_message(msg)

    return (time.perf_counter() - net_t0) * 1000


# ==========================================
# 8. تسجيل اللوج
# ==========================================
def append_log(row: dict) -> None:
    file_exists = LOG_CSV_PATH.exists()
    fieldnames = [
        "timestamp", "hr", "spo2", "rr", "temp", "humidity",
        "pred_temp_next", "pred_humidity_next", "ecg", "door_open",
        "hr_diff", "spo2_diff", "amb_diff",
        "proc_latency_ms", "net_latency_ms", "alert_triggered", "scenarios",
    ]
    with LOG_CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ==========================================
# 9. الحلقة الرئيسية
# ==========================================
def main() -> None:
    print(f"Starting NICU Edge Monitor (Buzzer on GPIO {BUZZER_PIN})...")
    prev_reading = read_sensors()

    # رسالة تأكيد على تيليجرام أول ما السيستم يشتغل بالقراءات الحقيقية
    send_telegram_message(
        "✅ *NICU System Online*\n"
        f"Temp: {prev_reading['ambient_temp_c']}°C | Hum: {prev_reading['humidity']}%\n"
        f"HR: {prev_reading['heart_rate_bpm']} bpm | SpO2: {prev_reading['oxygen_saturation']}%\n"
        f"Door: {'OPEN' if prev_reading['door_open'] else 'CLOSED'}"
    )

    last_alert_time = {}

    try:
        while True:
            loop_start = time.perf_counter()
            curr_reading = read_sensors()

            proc_t0 = time.perf_counter()
            scenarios, deltas = detect_risk_scenarios(curr_reading, prev_reading)
            pred_temp, pred_hum = predict_next_environment(curr_reading, prev_reading)
            proc_latency_ms = (time.perf_counter() - proc_t0) * 1000

            now_epoch = time.time()
            active_alerts = []
            for sc in scenarios:
                prev_t = last_alert_time.get(sc, 0.0)
                if now_epoch - prev_t >= ALERT_COOLDOWN_SEC:
                    active_alerts.append(sc)
                    last_alert_time[sc] = now_epoch

            has_risk = len(scenarios) > 0
            trigger_buzzer(alert_active=has_risk, pulse_sec=0.35)

            net_latency_ms = send_telemetry_and_alerts(
                curr_reading, deltas, pred_temp, pred_hum, scenarios, active_alerts, proc_latency_ms
            )

            ts = datetime.now(timezone.utc).isoformat()
            append_log({
                "timestamp": ts,
                "hr": curr_reading["heart_rate_bpm"],
                "spo2": curr_reading["oxygen_saturation"],
                "rr": curr_reading["respiratory_rate_bpm"],
                "temp": curr_reading["ambient_temp_c"],
                "humidity": curr_reading["humidity"],
                "pred_temp_next": pred_temp,
                "pred_humidity_next": pred_hum,
                "ecg": curr_reading["ecg"],
                "door_open": int(bool(curr_reading["door_open"])),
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
                f"[{ts}] T={curr_reading['ambient_temp_c']}°C (Pred:{pred_temp}°C) | "
                f"H={curr_reading['humidity']}% (Pred:{pred_hum}%) | "
                f"HR={curr_reading['heart_rate_bpm']} | SpO2={curr_reading['oxygen_saturation']}% | "
                f"ECG={curr_reading['ecg']}V | Door={'OPEN' if curr_reading['door_open'] else 'CLOSED'} | {status_txt}"
            )

            prev_reading = curr_reading
            elapsed = time.perf_counter() - loop_start
            time.sleep(max(0.0, SAMPLE_INTERVAL_SEC - elapsed))

    except KeyboardInterrupt:
        print("\nStopped cleanly. Log saved at:", LOG_CSV_PATH)
    finally:
        if dht_device is not None:
            try:
                dht_device.exit()
            except Exception:
                pass
        if door_sensor is not None:
            try:
                door_sensor.close()
            except Exception:
                pass
        if i2c_bus is not None:
            try:
                i2c_bus.close()
            except Exception:
                pass
        if GPIO_AVAILABLE:
            GPIO.output(BUZZER_PIN, GPIO.LOW)
            GPIO.cleanup()


if __name__ == "__main__":
    main()