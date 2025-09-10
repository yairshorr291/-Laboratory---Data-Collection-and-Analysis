import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

# Constants
D_cm = 85.0  # distance slit→screen in cm

# Raw data: (a_mm, x_dark_cm, x_bright_cm, x_center_full_cm)
raw = np.array([
    (0.02, 1.35, 2.69, 5.5),
    (0.04, 0.69, 1.34, 2.8),
    (0.08, 0.33, 0.65, 1.3),
    (0.16, 0.23, 0.34, 0.7),
])

a_mm             = raw[:,0]  # mm
x_dark_cm        = raw[:,1]  # cm
x_bright_cm      = raw[:,2]  # cm
x_center_full_cm = raw[:,3]  # cm

# Convert a to cm and compute inv_a
a_cm     = a_mm / 10.0       # mm → cm
inv_a_cm = 1.0 / a_cm        # 1/cm

# Adjusted measurements (all represent λD/a)
y_bb   = x_bright_cm                 # bright→bright
y_bd   = x_dark_cm * 2.0             # bright→dark ×2
y_full = x_center_full_cm / 2.0      # full width /2

# Perform linear fits: y = slope * inv_a_cm
res_bb = linregress(inv_a_cm, y_bb)
res_bd = linregress(inv_a_cm, y_bd)
res_fl = linregress(inv_a_cm, y_full)

# Extract λ fits
lam_bb_cm = res_bb.slope / D_cm      # λ in cm
lam_bd_cm = res_bd.slope / D_cm
lam_fl_cm = res_fl.slope / D_cm

# Convert λ to nm
lam_bb_nm = lam_bb_cm * 1e7
lam_bd_nm = lam_bd_cm * 1e7
lam_fl_nm = lam_fl_cm * 1e7

# Compute average and standard error for all three methods
lams = np.array([lam_bb_nm, lam_bd_nm, lam_fl_nm])
mean_lam = lams.mean()
stderr_lam = lams.std(ddof=1) / np.sqrt(3)

# Plotting
plt.figure(figsize=(6,5))
# Scatter data
plt.scatter(inv_a_cm, y_bb, marker='o', label='bright→bright')
plt.scatter(inv_a_cm, y_bd, marker='s', label='bright→dark ×2')
plt.scatter(inv_a_cm, y_full, marker='^', label='full/2')

# Fit lines
inv_plot = np.linspace(inv_a_cm.min(), inv_a_cm.max(), 100)
plt.plot(inv_plot, res_bb.slope*inv_plot, 'r-', label=f'fit bb: λ={lam_bb_nm:.1f}nm')
plt.plot(inv_plot, res_bd.slope*inv_plot, 'g-', label=f'fit bd: λ={lam_bd_nm:.1f}nm')
plt.plot(inv_plot, res_fl.slope*inv_plot, 'b-', label=f'fit full: λ={lam_fl_nm:.1f}nm')

# Average lambda line (converted to slope units cm)
# slope_avg = D_cm * mean_lam_cm
mean_lam_cm = mean_lam * 1e-7  # nm->cm
slope_avg = mean_lam_cm * D_cm
plt.plot(inv_plot, slope_avg * inv_plot, 'k--', label=f'avg λ={mean_lam:.1f}±{stderr_lam:.1f} nm')

plt.xlabel('1/a (1/cm)')
plt.ylabel('Adjusted x (cm)')
plt.title('Linear Fits for λ from Different Fringe Measures')
plt.legend(fontsize=8)
plt.grid(True)
# annotate average
plt.text(0.5*(inv_a_cm.min()+inv_a_cm.max()), max(y_bb.max(), y_bd.max()),
         f'avg λ={mean_lam:.1f}±{stderr_lam:.1f} nm',
         ha='center', va='bottom', bbox=dict(facecolor='white', alpha=0.7))

plt.tight_layout()
plt.show()

# Print results
print("=== Fitted λ values ===")
print(f"bright→bright: λ = {lam_bb_nm:.1f} nm (R²={res_bb.rvalue**2:.4f})")
print(f"bright→dark  : λ = {lam_bd_nm:.1f} nm (R²={res_bd.rvalue**2:.4f})")
print(f"central full : λ = {lam_fl_nm:.1f} nm (R²={res_fl.rvalue**2:.4f})")
print(f"\nממוצע λ (all methods): {mean_lam:.1f} ± {stderr_lam:.1f} nm")
