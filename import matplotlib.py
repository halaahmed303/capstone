import matplotlib.pyplot as plt
import numpy as np

def plot_spo2_fix_evidence(red_raw, ir_raw, red_filtered, ir_filtered, spo2_values):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))
    fig.subplots_adjust(hspace=0.4)

    # 1. الـ Raw Signals (المشكلة)
    # هنا بنوري إن الـ Red والـ IR قيمهم بعيدة جداً عن بعض وفيها DC Offset ضخم
    ax1.plot(red_raw, color='red', label='Raw Red Signal', alpha=0.6)
    ax1.plot(ir_raw, color='darkred', label='Raw IR Signal', alpha=0.6)
    ax1.set_title("1. Raw Signals (Failure: Huge DC Offset & Unknown Ratios)")
    ax1.legend()

    # 2. الـ AC Components (الحل - استخراج النبض الصافي)
    # بعد ما شيلنا الـ DC، بنوري إن الإشارتين بقوا "متطابقين" في الزمن بس مختلفين في القوة (Amplitude)
    ax2.plot(red_filtered, color='red', label='Extracted AC Red')
    ax2.plot(ir_filtered, color='blue', label='Extracted AC IR')
    ax2.set_title("2. Processed AC Components (The Fix: Baseline Removed)")
    ax2.legend()

    # 3. الـ SpO2 Result (النتيجة النهائية)
    # بنرسم خط بيبين استقرار القراءة بعد ما كانت مشتتة
    ax3.plot(spo2_values, color='green', marker='o', linestyle='-', markersize=4)
    ax3.axhline(y=95, color='black', linestyle='--', label='Normal Range (95%+)')
    ax3.set_ylim(80, 105)
    ax3.set_title("3. Final Stabilized SpO2 Readings (%)")
    ax3.set_ylabel("SpO2 %")
    ax3.legend()

    plt.savefig("spo2_success_evidence.png")
    plt.show()
    