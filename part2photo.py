import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# מרחקים בס"מ
distance = np.array([12.8, 15.8, 18.8, 21.8, 24.8, 27.8])

# זרמים משלוש מדידות
I1 = np.array([250, 210, 160, 130, 110, 90])
I2 = np.array([220, 180, 130, 118, 105, 90])
I3 = np.array([220, 175, 155, 125, 105, 92])

# שגיאה קבועה
I_err = np.full_like(distance, 10)

# זרם ממוצע
I_mean = (I1 + I2 + I3) / 3

# פונקציה מותאמת לפי חוק ריבוע הפוך
def inverse_square(d, A, B):
    return A / d**2 + B

# התאמה לינארית לפי החוק (רגרסיה לא לינארית)
params, cov = curve_fit(inverse_square, distance, I_mean, sigma=I_err, absolute_sigma=True)
A_fit, B_fit = params
A_err, B_err = np.sqrt(np.diag(cov))

# חישוב R²
def r_squared(y, y_fit):
    ss_res = np.sum((y - y_fit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - (ss_res / ss_tot)

# יצירת נקודות התאמה
d_fit = np.linspace(min(distance), max(distance), 300)
I_fit = inverse_square(d_fit, A_fit, B_fit)

# חישוב ערכי התאמה
I_pred = inverse_square(distance, A_fit, B_fit)
r2 = r_squared(I_mean, I_pred)

# שגיאה יחסית
rel_error_A = abs(A_err / A_fit) * 100
rel_error_B = abs(B_err / B_fit) * 100

# הדפסת תוצאות ההתאמה
print("🔧 Fit Results for Part 2:")
print(f"A (amplitude): {A_fit:.2f} ± {A_err:.2f} ({rel_error_A:.2f}%)")
print(f"B (offset): {B_fit:.2f} ± {B_err:.2f} ({rel_error_B:.2f}%)")
print(f"Fit Quality (R²): {r2:.4f}")
print(f"Inverse square equation: I = {A_fit:.2f}/d² + {B_fit:.2f}")

# גרף התוצאות
plt.figure(figsize=(10, 6))
plt.errorbar(distance, I_mean, yerr=I_err, fmt='o', capsize=5, label='Mean Current from Three Measurements')
plt.plot(d_fit, I_fit, 'r--', label=f'Fit: I = {A_fit:.2f}/d² + {B_fit:.2f}\nR² = {r2:.4f}')

# כותרות וגרף
plt.title('Effect of Distance on Photocurrent – Blue Filter (365 nm)', fontsize=14)
plt.xlabel('Distance (cm)', fontsize=12)
plt.ylabel('Photoelectric Current (A)', fontsize=12)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
