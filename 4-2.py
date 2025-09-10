import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# קבועים
c = 3e8  # מהירות האור במטר לשנייה
e = 1.602e-19  # מטען האלקטרון בקולון

# אורך גל ממוצע (nm) לכל פילטר - מהגדול לקטן
wavelengths_nm = np.array([580, 546, 436, 405, 365])
wavelengths_err_nm = np.full_like(wavelengths_nm, 10)

# חישוב תדרים ושגיאותיהם
frequencies = c / (wavelengths_nm * 1e-9)
frequencies_err = (c / (wavelengths_nm * 1e-9)**2) * (wavelengths_err_nm * 1e-9)

# מתחי עצירה (שלוש מדידות לכל פילטר) - ערכים שליליים גדולים לתדרים גבוהים
Vs_data = np.array([
    [-0.9, -0.89, -0.88],  # 365 nm (תדר גבוה)
    [-0.32, -0.31, -0.31],  # 405 nm
    [-0.03, -0.03, -0.03],  # 436 nm
    [0.58, 0.59, 0.55],     # 546 nm
    [1.06, 0.97, 0.98]      # 580 nm (תדר נמוך)
])
Vs_err = np.full((5,), 0.01)  # שגיאה קבועה לכל מתח

# ממוצע ושגיאה
Vs_mean = np.mean(Vs_data, axis=1)
Vs_std = np.std(Vs_data, axis=1, ddof=1)

# פונקציה לינארית
def linear(x, a, b):
    return a * x + b

# חישוב R^2
def r_squared(y, y_pred):
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - (ss_res / ss_tot)

# התאמה לינארית תוך שילוב שגיאות תדר
combined_err = np.sqrt(Vs_err**2 + frequencies_err**2)

# התאמה לינארית משוקללת
params, cov = curve_fit(linear, frequencies, Vs_mean, sigma=combined_err, absolute_sigma=True)
a_fit, b_fit = params
a_err, b_err = np.sqrt(np.diag(cov))

# חישוב קבוע פלאנק - לפי השיפוע
h_fit = abs(a_fit) * e  # מכפילים בערך מוחלט כי פלאנק תמיד חיובי
h_err = a_err * e
h_theory = 6.626e-34
rel_error = abs((h_fit - h_theory) / h_theory)

# חישוב התאמה
y_pred = linear(frequencies, a_fit, b_fit)
r2 = r_squared(Vs_mean, y_pred)

# ציור גרף שאריות
plt.figure(figsize=(10, 6))
plt.axhline(0, color='black', linestyle='--', label='Zero Line')
plt.errorbar(frequencies, Vs_mean - y_pred, yerr=combined_err, fmt='o', capsize=5, label='Residuals', color='purple')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Residuals (V)')
plt.title('Residual Plot - Including Frequency Errors')
plt.grid(True)
plt.legend()
plt.show()

# ציור גרף התאמה
x_fit = np.linspace(min(frequencies), max(frequencies), 300)
y_fit = linear(x_fit, a_fit, b_fit)

plt.figure(figsize=(10, 6))
plt.errorbar(frequencies, Vs_mean, xerr=frequencies_err, yerr=Vs_err, fmt='o', capsize=5, label='Mean Stopping Voltage', color='blue')
plt.plot(x_fit, y_fit, 'r--', label=f'Fit: V = a·ν + b\na = {a_fit:.2e} ± {a_err:.2e}')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Stopping Voltage (V)')
plt.title('Stopping Voltage vs Frequency - Planck Constant Calculation (With Frequency Errors)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# תוצאה סופית
print(f"\n🔧 Calculated Planck Constant: h = {h_fit:.3e} ± {h_err:.3e} J·s")
print(f"Theoretical Planck Constant: h = {h_theory:.3e} J·s")
print(f"Relative Error: {rel_error:.2%}")
print(f"Fit Quality (R²): {r2:.4f}")
