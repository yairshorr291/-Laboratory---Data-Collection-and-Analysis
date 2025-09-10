import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
import math

# ====================== Part 3: Double‐Slit Analysis ======================
# 0. Constants and λ
lam_mean_nm = 633.6            # λ_mean from Part 1 (nm)
lam_m       = lam_mean_nm * 1e-9  # convert nm → m
lam_cm      = lam_mean_nm * 1e-7  # convert nm → cm
D_cm        = 85.0             # distance slits→screen [cm]
D_m         = D_cm * 1e-2      # convert cm → m

# 1. Raw data: (a_mm, d_mm, x0_cm, x1_cm, x2_cm, x3_cm, x4_cm)
raw = [
    (0.04, 0.25, 0.0, 0.22,  0.46,  0.72,  0.98),
    (0.08, 0.25, 0.0, 0.21,  0.44,  0.71,  0.97),
    (0.04, 0.50, 0.0, 0.11, 0.22, 0.34, 0.47),
    (0.08, 0.50, 0.0, 0.13, 0.25, 0.36, 0.50),
]

results = []
theory_positions = []

# 2. Setup 4 subplots
fig, axs = plt.subplots(2, 2, figsize=(12, 10))
axs = axs.flatten()

for idx, (a_mm, d_mm, x0_cm, x1_cm, x2_cm, x3_cm, x4_cm) in enumerate(raw):
    ax = axs[idx]

    # 3. Convert geometry
    a_m  = a_mm / 1e3   # mm → m
    d_m  = d_mm / 1e3   # mm → m
    d_cm = d_mm / 10.0  # mm → cm

    # 4. Fringe measurements (cm → m)
    x_cm = np.array([x0_cm, x1_cm, x2_cm, x3_cm, x4_cm])
    x_m  = x_cm * 1e-2
    m    = np.arange(len(x_cm))

    # 5. Fit through origin (ignore m=0)
    m_nz, x_nz = m[1:], x_m[1:]
    slope_exp  = (m_nz * x_nz).sum() / (m_nz**2).sum()  # [m per fringe]

    # 6. Compute d_fit in meters and mm
    d_fit_m  = lam_m * D_m / slope_exp
    d_fit_mm = d_fit_m * 1e3

    # 7. Error & R²
    resid       = x_nz - slope_exp*m_nz
    stderr_slope= math.sqrt((resid**2).sum()/(len(m_nz)*(m_nz**2).sum()))
    rel_err     = 100*stderr_slope/slope_exp
    ss_res      = (resid**2).sum()
    ss_tot      = ((x_nz - x_nz.mean())**2).sum()
    r2          = 1 - ss_res/ss_tot

    results.append((a_mm, d_mm, d_fit_mm, rel_err, r2))

    # 8. Theory
    x_th_cm = m * lam_cm * D_cm / d_cm
    theory_positions.append((a_mm, d_mm, *x_th_cm))

    # 9. Plot: Measured, Fit, Theory
    ax.scatter(m, x_cm,           label='Measured', color='C0')
    ax.plot(m, slope_exp*m*1e2,   '--', label='Fit',    color='C1')
    ax.plot(m, x_th_cm,           ':',  label='Theory', color='C2')

    ax.set_title(f'a={a_mm} mm, d={d_mm} mm')
    ax.set_xlabel('Fringe order m')
    ax.set_ylabel('x (cm)')
    ax.grid(True)

    # 10. Annotate slope, d_fit, and R^2
    ax.text(0.05, 0.75,
            f"slope = {slope_exp*1e2:.3f} cm/fringe\n"
            f"d_fit = {d_fit_mm:.3f} mm\n"
            f"R² = {r2:.3f}",
            transform=ax.transAxes,
            bbox=dict(facecolor='white', alpha=0.8))

    ax.legend(fontsize=8)

plt.suptitle('Double‐Slit: Individual Fits & Theory with Annotations')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# 11. Print summary tables
print("=== Experimental vs Fitted d ===")
print("a_mm  d_mm | d_fit_mm | rel_err(%) |   R²")
print("----------------------------------------")
for a_mm, d_mm, d_fit_mm, rel_err, r2 in results:
    print(f"{a_mm:5.2f} {d_mm:5.2f} | {d_fit_mm:8.3f} | {rel_err:8.2f}% | {r2:.3f}")


