import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
import math

# -------------------- Part 2: Single‐Slit θ Extraction --------------------

# 0. λ_mean ו־σ_λ מהשלב הראשון
lam_mean = 633.6e-9   # [m]
lam_err  = 10.2e-9    # [m]

# 1. רוחב הסדק a בגלגל (PASCO) ב־mm → m
a_mm = 0.04           # [mm]
a_m  = a_mm * 1e-3    # [m]

# 2. נתוני המדידה: (D_cm, x_dark_cm, x_bright_cm, x_full_cm)
raw = np.array([
    (85, 0.65, 1.30, 2.65),
    (70, 0.55, 1.2, 2.2),
    (55, 0.4, 0.85, 1.6),
    (40, 0.3, 0.7, 1.25),
    (25, 0.15, 0.4, 0.85),
])
D_cm        = raw[:,0]   # [cm]
x_dark_cm   = raw[:,1]   # center→first dark
x_bright_cm = raw[:,2]   # center→next bright
x_full_cm   = raw[:,3]   # full central width (both sides)

# 3. המרת יחידות ל־SI [m]
D_m         = D_cm        * 1e-2
x_dark_m    = x_dark_cm   * 1e-2
x_bright_m  = x_bright_cm * 1e-2
x_full_m    = x_full_cm   * 1e-2

# 4. θ תיאורטי מהמינימום הראשון
theta_theory    = math.asin(lam_mean / a_m)
theta_theory_dg = math.degrees(theta_theory)

# 5. התאמות לינאריות x(D)
res_br = linregress(D_m, x_bright_m)  # x = D·θ_bright
res_da = linregress(D_m, x_dark_m)    # x = D·(θ_dark/2)
res_cf = linregress(D_m, x_full_m)    # x = 2·D·θ_center

# 6. חילוץ הזוויות
theta_bright = res_br.slope
theta_half   = res_da.slope           # slope = θ_dark/2
theta_dark   = 2 * theta_half         # full θ_dark
theta_center = res_cf.slope / 2       # slope_full = 2θ_center ⇒ θ_center = slope/2

# 7. ממוצע וסטיית תקן
thetas     = np.array([theta_bright, theta_dark, theta_center])
theta_mean = thetas.mean()
theta_std  = thetas.std(ddof=1)

# 8. הדפסה מסודרת
print("=== Part 2: θ experimental ===")
print(f"θ_bright = {theta_bright:.4f} rad ({math.degrees(theta_bright):.2f}°), R²={res_br.rvalue**2:.3f}")
print(f"θ_half   = {theta_half:.4f} rad ({math.degrees(theta_half):.2f}°), (bright–dark fit)")
print(f"θ_dark   = {theta_dark:.4f} rad ({math.degrees(theta_dark):.2f}°), R²={res_da.rvalue**2:.3f}")
print(f"θ_center = {theta_center:.4f} rad ({math.degrees(theta_center):.2f}°), R²={res_cf.rvalue**2:.3f}\n")
print(f"Mean θ_exp = {theta_mean:.4f} rad ({math.degrees(theta_mean):.2f}°) ± {theta_std:.4f} rad")
print(f"θ_theory  = {theta_theory:.4f} rad ({theta_theory_dg:.2f}°)")
print(f"λ_used     = {lam_mean*1e9:.1f} ± {lam_err*1e9:.1f} nm")

# 9. ציור גרפים
fig, axs = plt.subplots(1, 3, figsize=(15,4))
D_plot = np.linspace(D_m.min(), D_m.max(), 200)

# Bright–Bright
axs[0].scatter(D_cm, x_bright_cm, s=50)
axs[0].plot(D_plot*1e2, (res_br.slope*D_plot + res_br.intercept)*1e2, 'r-')
axs[0].set_title('Bright–Bright')
axs[0].set_xlabel('D (cm)')
axs[0].set_ylabel('x (cm)')
axs[0].text(0.05, 0.85,
    f"θ={theta_bright:.4f} rad\n{math.degrees(theta_bright):.2f}°\nR²={res_br.rvalue**2:.3f}",
    transform=axs[0].transAxes, bbox=dict(facecolor='white', alpha=0.7))
axs[0].grid(True)

# Bright–Dark
axs[1].scatter(D_cm, x_dark_cm, s=50)
axs[1].plot(D_plot*1e2, (res_da.slope*D_plot + res_da.intercept)*1e2, 'r-')
axs[1].set_title('Bright–Dark')
axs[1].set_xlabel('D (cm)')
axs[1].text(0.05, 0.85,
    f"θ_half={theta_half:.4f} rad\n{math.degrees(theta_half):.2f}°",
    transform=axs[1].transAxes, bbox=dict(facecolor='white', alpha=0.7))
axs[1].text(0.05, 0.60,
    f"θ_dark={theta_dark:.4f} rad\n{math.degrees(theta_dark):.2f}°",
    transform=axs[1].transAxes, bbox=dict(facecolor='white', alpha=0.7))
axs[1].text(0.05, 0.35,
    f"R²={res_da.rvalue**2:.3f}",
    transform=axs[1].transAxes, bbox=dict(facecolor='white', alpha=0.7))
axs[1].grid(True)

# Central Full Width
axs[2].scatter(D_cm, x_full_cm, s=50)
axs[2].plot(D_plot*1e2, (res_cf.slope*D_plot + res_cf.intercept)*1e2, 'r-')
axs[2].set_title('Central Full Width')
axs[2].set_xlabel('D (cm)')
axs[2].text(0.05, 0.85,
    f"θ={theta_center:.4f} rad\n{math.degrees(theta_center):.2f}°\nR²={res_cf.rvalue**2:.3f}",
    transform=axs[2].transAxes, bbox=dict(facecolor='white', alpha=0.7))
axs[2].grid(True)

# Footer עם Mean, Theory, λ
fig.text(0.5, 0.02,
    f"Mean θ_exp={theta_mean:.4f} rad ({math.degrees(theta_mean):.2f}°) ± {theta_std:.4f} rad    "
    f"| θ_theory={theta_theory:.4f} rad ({theta_theory_dg:.2f}°)    "
    f"| λ_used={lam_mean*1e9:.1f}±{lam_err*1e9:.1f} nm",
    ha='center', fontsize=12, bbox=dict(facecolor='white', alpha=0.8))

plt.tight_layout(rect=[0,0.05,1,1])
plt.show()
