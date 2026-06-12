"""
Convert 3D T-girder fiber-bundle .mat parameter packs into the 8-column txt
format read by the OpenSees GPU plugin (gpuLoadDamageData).

Column order is FIXED by the GPU plugin and was verified against the existing
random_strain_3_lehman_1/2.txt (same bridge, different random realization):

    col1 strain0_pos       col5 W_total_pos_base
    col2 strain0_neg       col6 W_total_neg_base
    col3 alpha_pos         col7 f_peak_pos_base
    col4 alpha_neg         col8 strain_peak_pos

Scalars (Ec0_base, n, x_cutoff_*) are NOT written here:
  - n = 1000 (fixed, one row per CMU)
  - Ec0_base is passed via `uniaxialMaterial Concrete_gpu <tag> <E0_per_CMU> <set>`
    where E0_per_CMU = Ec0_base / n  (core 29000/1000=29.0, cover 23530/1000=23.53)
"""
import os
import sys
import numpy as np
import scipy.io as sio

_HERE = os.path.dirname(os.path.abspath(__file__))
# Destination folder. By default, write next to this script. Pass a target
# directory as the first command-line argument to write directly to an OpenSees
# GPU plugin utils folder.
_DST = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else _HERE

# Fixed plugin column order
COLS = ['strain0_pos', 'strain0_neg', 'alpha_pos', 'alpha_neg',
        'W_total_pos_base', 'W_total_neg_base', 'f_peak_pos_base', 'strain_peak_pos']

def convert(mat_name, out_name):
    m = sio.loadmat(os.path.join(_HERE, mat_name))
    n = int(np.array(m['n']).flat[0])
    Ec0 = float(np.array(m['Ec0_base']).flat[0])
    cols = [np.array(m[k]).flatten().astype(np.float64) for k in COLS]
    for k, c in zip(COLS, cols):
        assert c.size == n, f"{k}: expected {n} rows, got {c.size}"
    data = np.column_stack(cols)
    out_path = os.path.join(_DST, out_name)
    np.savetxt(out_path, data, fmt='%.6e', delimiter='\t')
    print(f"{out_name}: {n} rows x 8 cols  | Ec0={Ec0:.0f} MPa  E0_per_CMU={Ec0/n:.3f}")
    print(f"   -> {out_path}")

if __name__ == '__main__':
    os.makedirs(_DST, exist_ok=True)
    convert('fiber_params_3d_T_girder_core.mat',  'fiber_params_3d_T_girder_core.txt')
    convert('fiber_params_3d_T_girder_cover.mat', 'fiber_params_3d_T_girder_cover.txt')
    print("Done.")
