import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# מרחקים בס"מ (זהים בכל המדידות)
distance = np.array([12.8, 15.8, 18.8, 21.8, 24.8, 27.8])
distance_err = np.full_like(distance, 0.01)

# מתח עצירה קבוע בכל המדידות
Vs1 = np.full_like(distance, -0.9, dtype=float)
Vs2 = np.full_like(distance, -0.9, dtype=float)
Vs3 = np.full_like(distance, -0.9, dtype=float)
Vs_err = np.full_like(distance, 0.01)  # שגיאה קבועה

# חישוב ממוצע ושגיאה ממוצעת
Vs_mean = (Vs1 + Vs2 + Vs3) / 3
Vs_std = np.std([Vs1, Vs2, Vs3], axis=0, ddof=1)

# פונקציה לינארית
def linear(x, a, b):
    return a * x + b

# התאמה לינארית משוקללת לפי שגיאת Vs
params, cov = curve_fit(linear, distance, Vs_mean, sigma=Vs_err, absolute_sigma=True)
a_fit, b_fit = params
a_err, b_err = np.sqrt(np.diag(cov))

# חישוב R²
def r_squared(y, y_fit):
    ss_res = np.sum((y - y_fit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - (ss_res / ss_tot)

# יצירת נקודות התאמה
x_fit = np.linspace(min(distance), max(distance), 100)
y_fit = linear(x_fit, a_fit, b_fit)

# חישוב ערכי התאמה
y_pred = linear(distance, a_fit, b_fit)
r2 = r_squared(Vs_mean, y_pred)

# שגיאה יחסית
rel_error_a = abs(a_err / a_fit) * 100 if a_fit != 0 else float('inf')
rel_error_b = abs(b_err / b_fit) * 100 if b_fit != 0 else float('inf')

# הצגת תוצאות
print("🔧 Linear Fit Results for Part 3 (Improved Scale with Voltage Error):")
print(f"Slope (a): {a_fit:.6f} ± {a_err:.6f} ({rel_error_a:.2f}%)")
print(f"Intercept (b): {b_fit:.6f} ± {b_err:.6f} ({rel_error_b:.2f}%)")
print(f"Fit Quality (R²): {r2:.6f}")
print(f"Equation: V = ({a_fit:.6f} ± {a_err:.6f})·d + ({b_fit:.6f} ± {b_err:.6f})")

# גרף
plt.figure(figsize=(10, 6))
plt.errorbar(distance, Vs_mean, xerr=distance_err, yerr=Vs_err, fmt='o', capsize=4, label='Average Measurement', color='blue')
plt.plot(x_fit, y_fit, 'r--', label=f'Fit: V = {a_fit:.6f}·d + {b_fit:.6f}\nR² = {r2:.6f}')

# קנה מידה רחב יותר לציר Y כדי שהשגיאה תיראה קטנה
vs_min = -1.0  # קצה תחתון רחוק יותר
vs_max = -0.8  # קצה עליון רחוק יותר
plt.ylim(vs_min, vs_max)

# פרטי גרף
plt.xlabel('Distance (cm)')
plt.ylabel('Stopping Voltage (V)')
plt.title('Linear Fit of Stopping Voltage vs Distance - Part 3 (Wide Scale)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
