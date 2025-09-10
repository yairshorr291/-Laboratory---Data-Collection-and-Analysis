import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

# Linear function for fitting
def linear(x, a, b):
    return a * x + b

# Identical voltages in all measurements
voltages = np.array([0.0, -0.15, -0.3, -0.45, -0.6, -0.75, -0.9])
voltage_err = np.full_like(voltages, 0.001)

# Measurement 1
currents_1 = np.array([196, 144, 100, 80, 50, 25, 0])
errors_1 = np.array([16, 16, 16, 10, 8, 10, 5])

# Measurement 2
currents_2 = np.array([230, 155, 100, 75, 45, 15, 0])
errors_2 = np.array([16, 15, 15, 10, 10, 10, 10])

# Measurement 3
currents_3 = np.array([250, 180, 120, 85, 50, 15, 0])
errors_3 = np.array([16, 16, 16, 10, 8, 10, 5])

# Combine the three measurements into one long vector
V_all = np.tile(voltages, 3)
I_all = np.concatenate([currents_1, currents_2, currents_3])
I_err_all = np.concatenate([errors_1, errors_2, errors_3])
V_err_all = np.tile(voltage_err, 3)

# Weighted linear fit (weighted least squares)
params, cov = curve_fit(linear, V_all, I_all, sigma=I_err_all, absolute_sigma=True)
a_fit, b_fit = params
a_err, b_err = np.sqrt(np.diag(cov))

# Calculating the stopping voltage V_s
V_s = -b_fit / a_fit
V_s_err = abs(V_s) * np.sqrt((a_err / a_fit)**2 + (b_err / b_fit)**2)

# R-squared calculation
def r_squared(y, y_fit):
    ss_res = np.sum((y - y_fit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - (ss_res / ss_tot)

# Predicted values
y_pred = linear(V_all, a_fit, b_fit)
r2 = r_squared(I_all, y_pred)

# Relative errors
rel_error_slope = abs(a_err / a_fit) * 100
rel_error_intercept = abs(b_err / b_fit) * 100

# Display results
print("🔧 Linear Fit Results for Part 1:")
print(f"Slope (a): {a_fit:.2f} ± {a_err:.2f} ({rel_error_slope:.2f}%)")
print(f"Intercept (b): {b_fit:.2f} ± {b_err:.2f} ({rel_error_intercept:.2f}%)")
print(f"Stopping Voltage (Vs): {V_s:.4f} ± {V_s_err:.4f} V")
print(f"Fit Quality (R²): {r2:.4f}")
print(f"Linear equation: I = ({a_fit:.2f} ± {a_err:.2f}) · V + ({b_fit:.2f} ± {b_err:.2f})")

# Plotting the data
fit_x = np.linspace(min(voltages), max(voltages), 200)
fit_y = linear(fit_x, a_fit, b_fit)

plt.figure(figsize=(10, 6))
plt.errorbar(V_all, I_all, yerr=I_err_all, xerr=V_err_all,
             fmt='o', capsize=4, label='All Measurements')

# Plotting the fitted line
plt.plot(fit_x, fit_y, 'r--',
         label=f'Fit: I = ({a_fit:.1f} ± {a_err:.1f})·V + ({b_fit:.1f} ± {b_err:.1f})\n'
               f'Vs = {V_s:.3f} V, R² = {r2:.4f}')

# Graph design
plt.axhline(0, color='gray', linestyle='--')
plt.axvline(V_s, color='blue', linestyle='--', label=f'Stopping Voltage (Vs): {V_s:.3f} V')
plt.title('Single Linear Fit for Three Measurements (365 nm)', fontsize=14)
plt.xlabel('Voltage (V)', fontsize=12)
plt.ylabel('Current (×10⁻¹¹ A)', fontsize=12)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
