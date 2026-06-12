function [gaussPos, elem2gp_core, elem2gp_cover, n_arc_core, n_arc_cover] = ...
    f_generate_circular_gauss_points_lobatto(R, r, cover, n, m)
% Pure 3-point Gauss-Lobatto integration for a circular cross-section.
%
% Inner concrete core:  r in [r, R-cover], (2n+1)x(2m) structured grid.
% Protective cover:     r in [R-cover, R],  3x(2m)     structured grid.
% Core/cover boundary at r = R-cover is NOT shared.
% Angular deduplication via mod(.,2m) periodicity.
%
% GP index layout in returned gaussPos (before caller prepends center [0,0]):
%   rows 1 .. (2n+1)*(2m)          : inner core
%   rows (2n+1)*(2m)+1 .. end      : cover
%
% After caller does gaussCon = [0 0; gaussPos]:
%   row 1                           : center (area handled via area_small_cir)
%   rows 2 .. (2n+1)*(2m)+1        : inner core GPs
%   rows (2n+1)*(2m)+2 .. end      : cover GPs
%
% Inputs:
%   R     - outer radius (mm)
%   r     - inner core radius / smallest circle radius (mm)
%   cover - concrete cover thickness = R - r_core_outer (mm)
%   n     - number of radial elements for inner core
%   m     - number of circumferential elements
%
% Outputs:
%   gaussPos      - [(2n+1)*(2m) + 3*(2m), 2], columns [radius, angle]
%   elem2gp_core  - [n*m, 9], 1-indexed into post-prepend gaussCon
%   elem2gp_cover - [m,   9], 1-indexed into post-prepend gaussCon
%   n_arc_core    - n * m
%   n_arc_cover   - m

r_in  = r;
r_out = R - cover;

r_edges     = linspace(r_in, r_out, n + 1);
theta_edges = linspace(0.0, 2.0 * pi, m + 1);

Nr_inner    = 2 * n + 1;
Nt          = 2 * m;
n_inner_gps = Nr_inner * Nt;

% ---- radial nodes: (2n+1) unique positions ----
r_nodes = zeros(Nr_inner, 1);
for i = 1:n
    r_nodes(2*i - 1) = r_edges(i);
    r_nodes(2*i)     = 0.5 * (r_edges(i) + r_edges(i + 1));
end
r_nodes(2*n + 1) = r_edges(n + 1);

% ---- angular nodes: 2m positions (theta_nodes(1)=0 serves as periodic wrap) ----
theta_nodes = zeros(Nt, 1);
for j = 1:m
    theta_nodes(2*j - 1) = theta_edges(j);
    theta_nodes(2*j)     = 0.5 * (theta_edges(j) + theta_edges(j + 1));
end

% ---- inner core GP array: (Nr_inner * Nt) x 2 ----
gaussPos_conc = zeros(n_inner_gps, 2);
for i_r = 1:Nr_inner
    for i_t = 1:Nt
        gaussPos_conc((i_r - 1)*Nt + i_t, 1) = r_nodes(i_r);
        gaussPos_conc((i_r - 1)*Nt + i_t, 2) = theta_nodes(i_t);
    end
end

% ---- elem2gp_core: 1-indexed into post-prepend gaussCon (center at row 1) ----
% Inner GPs occupy rows 2 .. n_inner_gps+1 in gaussCon.
n_arc_core   = n * m;
elem2gp_core = zeros(n_arc_core, 9);
for i_r = 1:n
    for i_t = 1:m
        ele_idx = (i_r - 1) * m + i_t;
        cnt = 1;
        for loc_r = 0:2
            for loc_t = 0:2
                grid_r = 2 * (i_r - 1) + loc_r;           % 0-indexed radial position
                grid_t = mod(2 * (i_t - 1) + loc_t, Nt);  % 0-indexed angular, periodic
                % +2: +1 for MATLAB 1-indexing, +1 to skip center at gaussCon row 1
                elem2gp_core(ele_idx, cnt) = grid_r * Nt + grid_t + 2;
                cnt = cnt + 1;
            end
        end
    end
end

% ---- cover GP array: 3 x (2m) ----
r_cover_in  = R - cover;
r_cover_out = R;
r_nodes_cov = [r_cover_in; 0.5*(r_cover_in + r_cover_out); r_cover_out];

Nr_cover       = 3;
gaussPos_cover = zeros(Nr_cover * Nt, 2);
for i_r = 1:Nr_cover
    for i_t = 1:Nt
        gaussPos_cover((i_r - 1)*Nt + i_t, 1) = r_nodes_cov(i_r);
        gaussPos_cover((i_r - 1)*Nt + i_t, 2) = theta_nodes(i_t);
    end
end

% ---- elem2gp_cover: 1-indexed into post-prepend gaussCon ----
% Cover GPs start at gaussCon row n_inner_gps + 2.
cover_offset = n_inner_gps + 2;
n_arc_cover   = m;
elem2gp_cover = zeros(n_arc_cover, 9);
for i_t = 1:m
    cnt = 1;
    for loc_r = 0:2
        for loc_t = 0:2
            grid_t = mod(2 * (i_t - 1) + loc_t, Nt);  % 0-indexed, periodic
            elem2gp_cover(i_t, cnt) = loc_r * Nt + grid_t + cover_offset;
            cnt = cnt + 1;
        end
    end
end

% ---- combine ----
gaussPos = [gaussPos_conc; gaussPos_cover];

end
