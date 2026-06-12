import numpy as np

def f_generate_circular_gauss_points_with_cover(R, r, cover, n, m):
    """
    [LEGACY] Mixed-quadrature circular section: Gauss-Legendre for inner
    concrete, Gauss-Lobatto for cover.  Retained for reference only.
    Use f_generate_circular_gauss_points_lobatto for pure Gauss-Lobatto.

    Parameters:
        R (float): outer radius
        r (float): inner core radius (smallest circle)
        cover (float): thickness of protective layer
        n (int): radial division for inner concrete
        m (int): circumferential divisions (same for both concrete and cover)

    Returns:
        gaussPos (ndarray): [N x 2] array, each row is [radius, angle]
        elem2gp_concrete (ndarray): mapping of concrete elements to 9 Gauss points
        elem2gp_cover (ndarray): mapping of cover elements to 9 Gauss points
        n_concrete (int): number of concrete elements
        n_cover (int): number of cover elements
    """
    # 1. Inner concrete Gauss points (Gauss-Legendre, 9 points per element)
    legendre_pts = np.array([-np.sqrt(3/5), 0, np.sqrt(3/5)])
    r_in = r
    r_out = R - cover
    n_concrete = n * m
    gaussPos_conc = np.zeros((n_concrete * 9, 2))
    elem2gp_concrete = np.zeros((n_concrete, 9), dtype=int)

    r_edges = np.linspace(r_in, r_out, n + 1)
    theta_edges = np.linspace(0, 2 * np.pi, m + 1)
    idx = 0

    for i in range(n):
        r1, r2 = r_edges[i], r_edges[i + 1]
        for j in range(m):
            t1, t2 = theta_edges[j], theta_edges[j + 1]
            cnt = 0
            for ii in range(3):
                rr = (r2 - r1) / 2 * legendre_pts[ii] + (r2 + r1) / 2
                for jj in range(3):
                    tt = (t2 - t1) / 2 * legendre_pts[jj] + (t2 + t1) / 2
                    if tt < 0:
                        tt += 2 * np.pi
                    elif tt >= 2 * np.pi:
                        tt -= 2 * np.pi
                    gaussPos_conc[idx, :] = [rr, tt]
                    elem2gp_concrete[i * m + j, cnt] = idx + 1  # +1 for MATLAB-like indexing
                    idx += 1
                    cnt += 1

    # 2. Protective layer (Gauss-Lobatto)
    r_cover_in = R - cover
    r_cover_out = R
    n_cover = m * 1  # only 1 radial layer

    lobatto_pts = np.array([-1, 0, 1])
    Nr = 3
    Nt = 2 * m
    gaussPos_cover = np.zeros((Nr * Nt, 2))
    gp_idx_cover = np.zeros((Nr, Nt), dtype=int)

    r_edges_cover = np.linspace(r_cover_in, r_cover_out, 2)
    theta_edges_cover = np.arange(0, m) * 2 * np.pi / m

    idx_cover = 0
    for ir in range(Nr):
        xi_r = lobatto_pts[ir]
        r1, r2 = r_edges_cover[0], r_edges_cover[1]
        rr = (r2 - r1) / 2 * xi_r + (r2 + r1) / 2
        for it in range(Nt):
            seg_t = int(np.ceil((it + 1) / 2))
            if it % 2 == 0:
                xi_t = lobatto_pts[0]
            elif it != Nt - 1:
                xi_t = lobatto_pts[1]
            else:
                xi_t = lobatto_pts[2]

            if it == 0:
                seg_t, xi_t = 1, lobatto_pts[0]
            elif it == Nt - 1:
                seg_t, xi_t = m, lobatto_pts[2]

            t1 = theta_edges_cover[seg_t - 1]
            t2 = 2 * np.pi if seg_t == m else theta_edges_cover[seg_t]
            tt = (t2 - t1) / 2 * xi_t + (t2 + t1) / 2

            # fix angle at 2*pi
            if abs(tt - 2 * np.pi) < 1e-12:
                tt = (t1 + t2) / 2

            gaussPos_cover[idx_cover, :] = [rr, tt]
            gp_idx_cover[ir, it] = idx_cover + 1
            idx_cover += 1

    elem2gp_cover = np.zeros((m, 9), dtype=int)
    for j in range(m):
        irs = [0, 1, 2]  # radial directions
        its = [(2 * j + k) % Nt for k in range(3)]  # tangential 3 points
        cnt = 0
        for ii in range(3):
            for jj in range(3):
                elem2gp_cover[j, cnt] = gp_idx_cover[irs[ii], its[jj]]
                cnt += 1

    # 3. Combine Gauss points and shift cover index
    gaussPos = np.vstack([gaussPos_conc, gaussPos_cover])
    elem2gp_cover += len(gaussPos_conc)

    return gaussPos, elem2gp_concrete, elem2gp_cover, n_concrete, n_cover


def f_generate_circular_gauss_points_lobatto(R, r, cover, n, m):
    """
    Generate pure 3-point Gauss-Lobatto integration points for a circular
    concrete cross-section including inner concrete core and protective cover.

    Both regions use 3-point Gauss-Lobatto (xi=[-1,0,1], w=[1/3,4/3,1/3]).
    Adjacent elements within each region share boundary GPs (angular
    deduplication via modulo-2m periodicity).  The core/cover boundary at
    r = R - cover is NOT shared: each region has independent GPs there.

    GP layout in the returned gaussPos (before caller prepends center [0,0]):
        rows 0 .. (2n+1)*(2m)-1  : inner concrete, structured (2n+1)x(2m) grid
        rows (2n+1)*(2m) .. end  : cover, structured 3x(2m) grid

    After caller does gaussCon = vstack([[0,0], gaussPos]):
        index 0                       : center circle (area handled via area_small_cir)
        index 1 .. (2n+1)*(2m)        : inner concrete GPs  -> core material
        index (2n+1)*(2m)+1 .. end    : cover GPs           -> cover material

    num_core  = (2n+1)*(2m) + 1   (center + inner grid)
    num_cover = 3*(2m)             (cover grid)

    Parameters
    ----------
    R     : outer radius (mm)
    r     : inner core radius — smallest circle handled separately (mm)
    cover : concrete cover thickness = R - r_core_outer (mm)
    n     : number of radial elements for inner concrete
    m     : number of circumferential elements (same for inner and cover)

    Returns
    -------
    gaussPos      : ndarray, shape ((2n+1)*(2m) + 3*(2m), 2), [radius, angle]
    elem2gp_core  : ndarray, shape (n*m, 9), 1-indexed into post-vstack gaussCon
                    (values 1 .. (2n+1)*(2m))
    elem2gp_cover : ndarray, shape (m, 9),   1-indexed into post-vstack gaussCon
                    (values (2n+1)*(2m)+1 .. (2n+1)*(2m)+3*(2m))
    n_arc_core    : int = n * m
    n_arc_cover   : int = m
    """
    r_in  = r
    r_out = R - cover

    r_edges     = np.linspace(r_in, r_out, n + 1)
    theta_edges = np.linspace(0.0, 2.0 * np.pi, m + 1)

    # ------------------------------------------------------------------ #
    # 1. Inner concrete: structured (2n+1) x (2m) Lobatto grid.           #
    #    (2n+1) unique radial positions (shared element boundaries).       #
    #    2m unique angular positions (periodic: 2*pi wraps to 0).         #
    # ------------------------------------------------------------------ #
    Nr_inner    = 2 * n + 1     # e.g. 13 for n=6
    Nt          = 2 * m          # e.g. 16 for m=8
    n_inner_gps = Nr_inner * Nt  # e.g. 208

    r_nodes = np.empty(Nr_inner)
    for i in range(n):
        r_nodes[2 * i]     = r_edges[i]
        r_nodes[2 * i + 1] = 0.5 * (r_edges[i] + r_edges[i + 1])
    r_nodes[2 * n] = r_edges[n]

    theta_nodes = np.empty(Nt)
    for j in range(m):
        theta_nodes[2 * j]     = theta_edges[j]
        theta_nodes[2 * j + 1] = 0.5 * (theta_edges[j] + theta_edges[j + 1])
    # theta_nodes[0] = 0.0 serves as the periodic wrap for 2*pi

    gaussPos_conc = np.zeros((n_inner_gps, 2))
    for i_r in range(Nr_inner):
        for i_t in range(Nt):
            gaussPos_conc[i_r * Nt + i_t, 0] = r_nodes[i_r]
            gaussPos_conc[i_r * Nt + i_t, 1] = theta_nodes[i_t]

    # elem2gp_core: 1-indexed into post-vstack gaussCon (center at idx 0)
    n_arc_core   = n * m
    elem2gp_core = np.zeros((n_arc_core, 9), dtype=int)
    for i_r in range(n):
        for i_t in range(m):
            ele_idx = i_r * m + i_t
            cnt = 0
            for loc_r in range(3):
                for loc_t in range(3):
                    grid_r = 2 * i_r + loc_r
                    grid_t = (2 * i_t + loc_t) % Nt
                    elem2gp_core[ele_idx, cnt] = grid_r * Nt + grid_t + 1
                    cnt += 1

    # ------------------------------------------------------------------ #
    # 2. Cover: structured 3 x (2m) Lobatto grid, 1 radial element.       #
    #    Same angular deduplication via % Nt.                              #
    #    Independent from inner grid: r = R-cover boundary not shared.    #
    # ------------------------------------------------------------------ #
    r_cover_in  = R - cover
    r_cover_out = R
    r_nodes_cov = np.array([
        r_cover_in,
        0.5 * (r_cover_in + r_cover_out),
        r_cover_out,
    ])

    Nr_cover      = 3
    gaussPos_cover = np.zeros((Nr_cover * Nt, 2))
    for i_r in range(Nr_cover):
        for i_t in range(Nt):
            gaussPos_cover[i_r * Nt + i_t, 0] = r_nodes_cov[i_r]
            gaussPos_cover[i_r * Nt + i_t, 1] = theta_nodes[i_t]

    # elem2gp_cover: 1-indexed into post-vstack gaussCon.
    # Cover GPs start at gaussPos row n_inner_gps, so in post-vstack
    # gaussCon they start at index n_inner_gps + 1 (skip center at 0).
    cover_offset  = n_inner_gps + 1
    n_arc_cover   = m
    elem2gp_cover = np.zeros((n_arc_cover, 9), dtype=int)
    for i_t in range(m):
        cnt = 0
        for loc_r in range(3):
            for loc_t in range(3):
                grid_t = (2 * i_t + loc_t) % Nt
                elem2gp_cover[i_t, cnt] = loc_r * Nt + grid_t + cover_offset
                cnt += 1

    # ------------------------------------------------------------------ #
    # 3. Combine                                                           #
    # ------------------------------------------------------------------ #
    gaussPos = np.vstack([gaussPos_conc, gaussPos_cover])

    return gaussPos, elem2gp_core, elem2gp_cover, n_arc_core, n_arc_cover
