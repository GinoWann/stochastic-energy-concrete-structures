"""
section_aashto.py  --  AASHTO Type II Girder Section GP Generation
====================================================================
Generates Gauss-Lobatto integration points for the AASHTO Type II
prestressed concrete cross-section using rect_patch_gps and
trap_patch_gps (same functions as fem_cuda_I_girder.py).

Section polygon (y = height from bottom, z = lateral from centerline):
  Bottom rectangle  : y in [   0.0,  152.4], half-width = 228.6 mm
  Bottom taper      : y in [ 152.4,  304.8], half-width 228.6->76.2 mm
  Web               : y in [ 304.8,  685.8], half-width = 76.2 mm
  Top taper         : y in [ 685.8,  762.0], half-width 76.2->152.4 mm
  Top rectangle     : y in [ 762.0,  914.4], half-width = 152.4 mm

Reference properties (given):
  A   = 238064 mm2
  yb  = 402.1 mm from bottom   (centroid height)
  Iz  = 2.122e10 mm4            (about centroidal z-axis, vertical bending)
  Iy  = 2.220e9  mm4            (about centroidal y-axis, lateral bending)

Output arrays (centroid-adjusted coordinates):
  y_gp, z_gp   -- GP positions (centroid = origin)
  W0..W5       -- integration weights for 3D section (same as fiber_section_3d.cu)
  gp_concrete  -- total number of GPs

Prestressed strands (16 total):
  y_steel_abs  -- y from bottom (mm)
  y_steel_c    -- y from centroid (mm)
  z_steel      -- lateral position (mm)
  As_strand    -- area per strand (mm2) = 98.7
"""

import os
import numpy as np

# ------------------------------------------------------------------ #
#  Section GP subdivision preset (env-overridable)                     #
#  Default 'full' preserves the validated 135-GP discretisation.       #
#  'lite' = 75 GP -> ~halves the GPU fibre-state memory (N3), with      #
#  IDENTICAL elastic A/Iz/Iy (Gauss-Lobatto integrates the quadratic    #
#  section moments exactly regardless of subdivision count) and the     #
#  same bottom-fibre monitor point (y=-402.1, z=0).  Set SEC_PRESET=lite#
#  on memory-limited GPUs (e.g. 23-24 GB) where the full 135-GP model   #
#  (~24 GB single set) does not fit.                                    #
# ------------------------------------------------------------------ #
_SEC_PRESET = os.environ.get('SEC_PRESET', 'full').strip().lower()
_SEC_SUBDIV = {
    'full': dict(P1=(3, 2), P2=(2, 2), P3=(8, 1), P4=(1, 2), P5=(2, 2)),  # 135 GP (validated)
    'lite': dict(P1=(2, 1), P2=(2, 1), P3=(5, 1), P4=(1, 1), P5=(2, 1)),  #  75 GP (~13.4 GB)
}[_SEC_PRESET]

# ------------------------------------------------------------------ #
#  Section reference properties                                        #
# ------------------------------------------------------------------ #
yb_ref  = 402.1      # mm, centroid from bottom (reference)
Iz_ref  = 2.122e10   # mm4, about centroidal z (vertical bending)
Iy_ref  = 2.220e9    # mm4, about centroidal y (lateral bending)
A_ref   = 238064.0   # mm2

# ------------------------------------------------------------------ #
#  Gauss-Lobatto patch functions (identical to fem_cuda_I_girder.py)  #
# ------------------------------------------------------------------ #
_xi_lob = np.array([-1.0, 0.0, 1.0])
_w_lob  = np.array([ 1.0/3.0, 4.0/3.0, 1.0/3.0])


def _lob_nodes(lo, hi, N):
    """Gauss-Lobatto node positions and element edges for N sub-elements."""
    edges = np.linspace(lo, hi, N + 1)
    nodes = np.empty(2 * N + 1)
    for k in range(N):
        nodes[2*k]   = edges[k]
        nodes[2*k+1] = 0.5 * (edges[k] + edges[k+1])
    nodes[-1] = edges[-1]
    return nodes, edges


def rect_patch_gps(y_lo, y_hi, z_lo, z_hi, NY, NZ):
    """
    Rectangular patch integration.
    Returns (y_grid, z_grid, W0, W1, W2, W3, W4, W5) all (nY, nZ).
    Weights account for FULL (not half) cross-section.
    """
    y_nodes, y_edges = _lob_nodes(y_lo, y_hi, NY)
    z_nodes, z_edges = _lob_nodes(z_lo, z_hi, NZ)
    nY, nZ = len(y_nodes), len(z_nodes)

    W0 = np.zeros((nY, nZ)); W1 = np.zeros((nY, nZ)); W2 = np.zeros((nY, nZ))
    W3 = np.zeros((nY, nZ)); W4 = np.zeros((nY, nZ)); W5 = np.zeros((nY, nZ))

    for ney in range(NY):
        hy = (y_edges[ney+1] - y_edges[ney]) / 2.0
        for nez in range(NZ):
            hz  = (z_edges[nez+1] - z_edges[nez]) / 2.0
            jac = hy * hz
            for iloc, wi in enumerate(_w_lob):
                iy = 2*ney + iloc
                yg = y_nodes[iy]
                for jloc, wj in enumerate(_w_lob):
                    iz  = 2*nez + jloc
                    zg  = z_nodes[iz]
                    w0  = wi * wj * jac
                    W0[iy, iz] += w0
                    W1[iy, iz] -= yg * w0       # -y * dA
                    W2[iy, iz] += zg * w0       # +z * dA
                    W3[iy, iz] += yg**2 * w0    # y^2 * dA
                    W4[iy, iz] -= yg*zg * w0    # -y*z * dA
                    W5[iy, iz] += zg**2 * w0    # z^2 * dA

    y_grid = np.tile(y_nodes[:, None], (1, nZ))
    z_grid = np.tile(z_nodes[None, :], (nY, 1))
    return y_grid, z_grid, W0, W1, W2, W3, W4, W5


def trap_patch_gps(y_lo, y_hi, zh_lo, zh_hi, NY, NZ):
    """
    Trapezoidal (tapered) patch: half-width zh varies linearly from
    zh_lo at y_lo to zh_hi at y_hi.  Full cross-section (symmetric).
    Returns (y_grid, z_grid, W0, W1, W2, W3, W4, W5).
    z_grid columns span [-zh(y), +zh(y)] via GL points in xi in [-1,1].
    """
    y_nodes, y_edges = _lob_nodes(y_lo, y_hi, NY)
    xi_zu  = np.linspace(-1.0, 1.0, 2*NZ + 1)   # xi positions for z
    nY, nZ_u = len(y_nodes), len(xi_zu)

    def zh(y):
        return zh_lo + (zh_hi - zh_lo) * (y - y_lo) / (y_hi - y_lo)

    W0 = np.zeros((nY, nZ_u)); W1 = np.zeros((nY, nZ_u)); W2 = np.zeros((nY, nZ_u))
    W3 = np.zeros((nY, nZ_u)); W4 = np.zeros((nY, nZ_u)); W5 = np.zeros((nY, nZ_u))

    for ney in range(NY):
        hy = (y_edges[ney+1] - y_edges[ney]) / 2.0
        for nez in range(NZ):
            for iloc, wi in enumerate(_w_lob):
                iy  = 2*ney + iloc
                yg  = y_nodes[iy]
                jac = hy * zh(yg) / NZ          # Jacobian for z-direction
                for jloc, wj in enumerate(_w_lob):
                    iz  = 2*nez + jloc
                    zg  = zh(yg) * xi_zu[iz]    # actual z coordinate
                    w0  = wi * wj * jac
                    W0[iy, iz] += w0
                    W1[iy, iz] -= yg * w0
                    W2[iy, iz] += zg * w0
                    W3[iy, iz] += yg**2 * w0
                    W4[iy, iz] -= yg*zg * w0
                    W5[iy, iz] += zg**2 * w0

    zh_nodes = zh(y_nodes)
    y_grid   = np.tile(y_nodes[:, None], (1, nZ_u))
    z_grid   = zh_nodes[:, None] * xi_zu[None, :]
    return y_grid, z_grid, W0, W1, W2, W3, W4, W5


# ------------------------------------------------------------------ #
#  AASHTO Type II Patch Layout (centroid-adjusted coordinates)         #
#  yb = 402.1 mm from bottom -> centroid y = y_abs - 402.1            #
#                                                                      #
#  Patch definitions: (y_lo, y_hi) in centroid frame                  #
#  Patch 1: Bottom rectangle  y_abs [0,    152.4]  half-w=228.6       #
#  Patch 2: Bottom taper      y_abs [152.4,304.8]  hw 228.6->76.2     #
#  Patch 3: Web               y_abs [304.8,685.8]  half-w=76.2        #
#  Patch 4: Top taper         y_abs [685.8,762.0]  hw 76.2->152.4     #
#  Patch 5: Top rectangle     y_abs [762.0,914.4]  half-w=152.4       #
# ------------------------------------------------------------------ #
YB = yb_ref   # 402.1 mm

# Patch 1: Bottom rectangle (full width)
#   y_c in [-402.1, -249.7], z in [-228.6, +228.6]
P1 = rect_patch_gps(-402.1, -249.7, -228.6, 228.6, NY=_SEC_SUBDIV['P1'][0], NZ=_SEC_SUBDIV['P1'][1])

# Patch 2: Bottom taper (width narrows from 457.2 to 152.4)
#   y_c in [-249.7, -97.3], zh: 228.6 -> 76.2
P2 = trap_patch_gps(-249.7, -97.3, 228.6, 76.2, NY=_SEC_SUBDIV['P2'][0], NZ=_SEC_SUBDIV['P2'][1])

# Patch 3: Web (narrow rectangle)
#   y_c in [-97.3, +283.7], z in [-76.2, +76.2]
P3 = rect_patch_gps(-97.3, 283.7, -76.2, 76.2, NY=_SEC_SUBDIV['P3'][0], NZ=_SEC_SUBDIV['P3'][1])

# Patch 4: Top taper (width widens from 152.4 to 304.8)
#   y_c in [+283.7, +359.9], zh: 76.2 -> 152.4
P4 = trap_patch_gps(283.7, 359.9, 76.2, 152.4, NY=_SEC_SUBDIV['P4'][0], NZ=_SEC_SUBDIV['P4'][1])

# Patch 5: Top rectangle
#   y_c in [+359.9, +512.3], z in [-152.4, +152.4]
P5 = rect_patch_gps(359.9, 512.3, -152.4, 152.4, NY=_SEC_SUBDIV['P5'][0], NZ=_SEC_SUBDIV['P5'][1])

# ------------------------------------------------------------------ #
#  Merge and deduplicate GPs (same key logic as fem_cuda_I_girder.py)  #
# ------------------------------------------------------------------ #
gp_store = {}   # key: (round(y,3), round(z,3)) -> [W0,W1,W2,W3,W4,W5]

for patch_idx, (yg, zg, W0g, W1g, W2g, W3g, W4g, W5g) in \
        enumerate([P1, P2, P3, P4, P5], start=1):
    for iy in range(yg.shape[0]):
        for iz in range(yg.shape[1]):
            # Skip near-zero weight GPs
            if abs(W0g[iy, iz]) < 1e-12:
                continue
            key = (round(float(yg[iy, iz]), 3),
                   round(float(zg[iy, iz]), 3))
            if key in gp_store:
                gp_store[key][0] += W0g[iy, iz]
                gp_store[key][1] += W1g[iy, iz]
                gp_store[key][2] += W2g[iy, iz]
                gp_store[key][3] += W3g[iy, iz]
                gp_store[key][4] += W4g[iy, iz]
                gp_store[key][5] += W5g[iy, iz]
            else:
                gp_store[key] = [W0g[iy, iz], W1g[iy, iz], W2g[iy, iz],
                                  W3g[iy, iz], W4g[iy, iz], W5g[iy, iz]]

keys = list(gp_store.keys())
y_gp = np.array([k[0] for k in keys], dtype=np.float64)
z_gp = np.array([k[1] for k in keys], dtype=np.float64)
W0   = np.array([gp_store[k][0] for k in keys], dtype=np.float64)
W1   = np.array([gp_store[k][1] for k in keys], dtype=np.float64)
W2   = np.array([gp_store[k][2] for k in keys], dtype=np.float64)
W3   = np.array([gp_store[k][3] for k in keys], dtype=np.float64)
W4   = np.array([gp_store[k][4] for k in keys], dtype=np.float64)
W5   = np.array([gp_store[k][5] for k in keys], dtype=np.float64)
gp_concrete = len(y_gp)

# ---- Centroid refinement -----------------------------------------------
# W1 = -y*W0, so W1.sum() = -Σ(y*dA).  True centroid from integration:
#   yc_true (from assumed origin) = -W1.sum() / W0.sum()
# Shift all y_gp by -yc_true so centre of area sits at y=0.
yc_true  = -W1.sum() / W0.sum()   # centre-of-area position (mm, from YB)
yb_true  =  YB + yc_true          # true centroid from bottom (mm)
y_gp    -=  yc_true               # re-centre: new y=0 at true centroid
W1       = -(y_gp)        * W0    # recompute moment-dependent weights
W3       =   y_gp**2      * W0
W4       = -(y_gp * z_gp) * W0
# W0, W2 (z-dependent), W5 (z^2) are unchanged

# ------------------------------------------------------------------ #
#  Verify section properties                                           #
# ------------------------------------------------------------------ #
A_computed  =  W0.sum()
Sz_computed =  (-W1).sum()         # first moment about centroidal z = sum(-y*dA) = 0 at centroid
My_computed =   W2.sum()           # sum(z*dA) should be ~0 (symmetry)
Iz_computed =   W3.sum()           # sum(y^2*dA)
Izy_computed=  (-W4).sum()         # sum(y*z*dA) should be ~0 (symmetry)
Iy_computed =   W5.sum()           # sum(z^2*dA)

print("=" * 60)
print("AASHTO Type II Section GP Verification")
print("=" * 60)
print(f"Number of GPs   : {gp_concrete}")
print(f"")
print(f"Area   (W0.sum) : {A_computed:.1f} mm2   (ref: {A_ref:.1f})")
print(f"  error: {abs(A_computed-A_ref)/A_ref*100:.2f}%")
print(f"")
print(f"Sum(y*dA)       : {Sz_computed:.1f} mm3   (should ~0, centroid check)")
print(f"Sum(z*dA)       : {My_computed:.1f} mm3   (should ~0, symmetry check)")
print(f"")
print(f"Iz (W3.sum)     : {Iz_computed:.4e} mm4  (ref: {Iz_ref:.4e})")
print(f"  error: {abs(Iz_computed-Iz_ref)/Iz_ref*100:.2f}%")
print(f"")
print(f"Iy (W5.sum)     : {Iy_computed:.4e} mm4  (ref: {Iy_ref:.4e})")
print(f"  error: {abs(Iy_computed-Iy_ref)/Iy_ref*100:.2f}%")
print(f"")
print(f"Izy (-W4.sum)   : {Izy_computed:.3e} mm4  (should ~0, symmetry)")
print("=" * 60)

# ------------------------------------------------------------------ #
#  Prestressed Strands (16 total)                                      #
# ------------------------------------------------------------------ #
# y-coordinates from bottom (mm), z from centerline (mm)
# Section 2.3 of problem statement
_strand_coords = [
    # Bottom row (y_abs=50.8, 8 strands)
    (-155.6,  50.8), (-111.1,  50.8), ( -66.7,  50.8), ( -22.2,  50.8),
    (  22.2,  50.8), (  66.7,  50.8), ( 111.1,  50.8), ( 155.6,  50.8),
    # Middle row (y_abs=101.6, 6 strands)
    (-133.3, 101.6), ( -80.0, 101.6), ( -26.7, 101.6),
    (  26.7, 101.6), (  80.0, 101.6), ( 133.3, 101.6),
    # Top row (y_abs=812.8, 2 strands)
    ( -76.2, 812.8), (  76.2, 812.8),
]

z_steel_abs  = np.array([c[0] for c in _strand_coords], dtype=np.float64)
y_steel_abs  = np.array([c[1] for c in _strand_coords], dtype=np.float64)

# Centroid-adjusted (y from centroid, z from centerline which is 0)
y_steel_c = y_steel_abs - yb_true  # use refined centroid
z_steel_c = z_steel_abs            # symmetric, centroidal z = 0 by symmetry

num_steel  = len(y_steel_abs)  # 16
As_strand  = 98.7              # mm2 per strand (nominal = 98.7, given = 98.7)

# Prestress parameters
E_steel    = 195000.0   # MPa (prestressing strand)
fy_strand  = 1580.0     # MPa (approximate 0.9*fpu = 0.9*1860*0.9)
sig_init   = 885.0      # MPa (effective prestress after 36.8% loss)
eps_init   = sig_init / E_steel   # ≈ 0.004538 strain offset

# Strand centroid check
yps_computed = y_steel_abs.mean()
e_computed   = yb_true - yps_computed
print(f"\nPrestress Strand Verification:")
print(f"  Strand count    : {num_steel}")
print(f"  Area per strand : {As_strand} mm2")
print(f"  Total Aps       : {num_steel*As_strand:.1f} mm2  (ref: 1579.2 mm2)")
print(f"  yps (from bot)  : {yps_computed:.1f} mm  (ref: 165.1 mm)")
print(f"  eccentricity e  : {e_computed:.1f} mm  (ref: 237.0 mm)")
print(f"  sig_init        : {sig_init:.1f} MPa")
print(f"  eps_init        : {eps_init:.6f}")
print(f"  Prestress force : {num_steel*As_strand*sig_init/1e6:.2f} MN")

# ------------------------------------------------------------------ #
#  Elastic section properties for KR-alpha initialization              #
# ------------------------------------------------------------------ #
# Girder concrete modulus (from bridge_explicit_numpy model.py)
Ec_girder   = 32870.0    # MPa (E_girder from TCL)
EA_girder   = Ec_girder * A_computed             # N
EIz_girder  = Ec_girder * Iz_computed            # N.mm2 (vertical bending)
EIy_girder  = Ec_girder * Iy_computed            # N.mm2 (lateral bending)
GJ_girder   = 0.4 * Ec_girder * (Iy_computed + Iz_computed) * 0.001  # rough estimate

print(f"\nElastic Section Stiffness (Ec={Ec_girder:.0f} MPa):")
print(f"  EA   = {EA_girder:.4e} N")
print(f"  EIz  = {EIz_girder:.4e} N.mm2  (vertical bending)")
print(f"  EIy  = {EIy_girder:.4e} N.mm2  (lateral bending)")


# ------------------------------------------------------------------ #
#  Self-test: centroid property ΣW1 ≈ 0, ΣW2 ≈ 0                      #
# ------------------------------------------------------------------ #
assert abs(W1.sum()) / A_computed < 0.01, \
    f"Centroid check failed: W1.sum={W1.sum():.3e} (should ~0)"
assert abs(W2.sum()) / A_computed < 0.01, \
    f"Symmetry check failed: W2.sum={W2.sum():.3e} (should ~0)"
print("\nCentroid and symmetry checks: PASSED")


# ------------------------------------------------------------------ #
#  Elastic deck slab GP data                                           #
#  Deck slab is cast stress-free at Phase-1A deformation.              #
#  Treated as a single centroidal GP (accurate to < 1% for y_d >> h_d)#
#                                                                      #
#  Geometry (absolute coords, bottom of girder = 0):                   #
#    Top of AASHTO Type II girder : y_abs = 914.4 mm                   #
#    Deck slab range               : y_abs in [914.4, 1114.4] mm       #
#    Deck centroid                 : y_abs = 1014.4 mm                 #
#    Tributary width (GirderSpace) : b_d   = 2130 mm                   #
#    Thickness                     : h_d   = 200 mm                    #
#    E_deck                        : 29440 MPa (matches model_aashto)  #
#                                                                      #
#  Centroid-adjusted (same frame as y_gp after yb_true correction):    #
#    y_deck_c = 1014.4 - yb_true  (positive: above girder centroid)    #
# ------------------------------------------------------------------ #
E_deck      = 29440.0          # MPa  deck slab concrete modulus (29.44 GPa)
_b_d        = 2130.0           # mm   tributary width = GirderSpace
_h_d        = 200.0            # mm   slab thickness
_A_deck     = _b_d * _h_d      # mm²  = 426 000
_y_d_abs    = 1014.4           # mm   deck centroid from girder bottom

# Centroid-adjusted deck GP position (consistent with y_gp after yb_true shift)
_y_deck_c   = _y_d_abs - yb_true   # mm from girder centroid  (≈ 612.3 mm)

gp_deck = 1
y_deck  = np.array([_y_deck_c], dtype=np.float64)
z_deck  = np.array([0.0],        dtype=np.float64)

# Integration weights: single centroidal GP (consistent force/tangent)
W0d = np.array([_A_deck],                     dtype=np.float64)   # A_d
W1d = np.array([-_y_deck_c * _A_deck],        dtype=np.float64)   # -y_d * A_d
W2d = np.array([0.0],                         dtype=np.float64)   # z_d = 0
W3d = np.array([_y_deck_c**2 * _A_deck],     dtype=np.float64)   # y_d² * A_d
W4d = np.array([0.0],                         dtype=np.float64)   # z_d = 0
W5d = np.array([0.0],                         dtype=np.float64)   # z_d = 0

print(f"\nDeck slab GP (gp_deck={gp_deck}):")
print(f"  y_deck_c = {_y_deck_c:.2f} mm  (centroid-adjusted, above girder centroid)")
print(f"  A_deck   = {_A_deck:.0f} mm²")
print(f"  W0d={W0d[0]:.3e}  W1d={W1d[0]:.3e}  W3d={W3d[0]:.3e}")
print(f"  E_deck   = {E_deck:.0f} MPa")
print(f"  EA_deck  = {E_deck*_A_deck:.3e} N")
print(f"  EIz_deck = {E_deck*W3d[0]:.3e} N·mm²  (parallel-axis, girder centroid)")


if __name__ == "__main__":
    import os, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HERE    = os.path.dirname(os.path.abspath(__file__))   # utils/
    _RESULTS = os.path.join(os.path.dirname(_HERE), 'results')
    os.makedirs(_RESULTS, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 9))
    sc = ax.scatter(z_gp, y_gp + YB, c=W0, cmap='viridis', s=30, alpha=0.8)
    plt.colorbar(sc, ax=ax, label='W0 (area weight, mm2)')
    # Draw section outline
    outline_y_abs = [0, 0, 152.4, 304.8, 685.8, 762.0, 914.4, 914.4,
                     762.0, 685.8, 304.8, 152.4, 0]
    outline_z = [-228.6, 228.6, 228.6, 76.2, 76.2, 152.4, 152.4,
                  -152.4, -152.4, -76.2, -76.2, -228.6, -228.6]
    ax.plot(outline_z, outline_y_abs, 'k-', lw=1.5, label='Section outline')
    # Mark strands
    ax.scatter(z_steel_abs, y_steel_abs, c='red', s=60, marker='o',
               zorder=5, label='Prestress strands')
    ax.axhline(YB, color='blue', ls='--', lw=1, label=f'Centroid (y={YB} mm)')
    ax.set_xlabel('z (mm, lateral)')
    ax.set_ylabel('y (mm, height from bottom)')
    ax.set_title('AASHTO Type II: GP layout and strands')
    ax.legend(fontsize=8)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    out = os.path.join(_RESULTS, "aashto_section_gp_layout.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\nFigure saved: {out}")
