function [gaussPos, elem2gp_concrete, elem2gp_cover, n_concrete, n_cover] = ...
    f_generate_circular_gauss_points_with_cover(R, r, cover, n, m)
% R: outer radius
% r: innermost small circle radius
% cover: cover layer thickness
% n: number of radial divisions of the inner concrete
% m: number of circumferential divisions (same for cover and inner concrete)

%% 1. Inner concrete Gauss points and element mapping (keep original scheme: 9 points per element, Gauss-Legendre equal division, etc.)
legendre_pts = [-sqrt(3/5), 0, sqrt(3/5)];
r_in = r;
r_out = R - cover;
n_concrete = n * m;
gaussPos_conc = zeros(n_concrete * 9, 2);
elem2gp_concrete = zeros(n_concrete, 9);

r_edges = linspace(r_in, r_out, n+1);
theta_edges = linspace(0, 2*pi, m+1);
idx = 1;
for i = 1:n
    r1 = r_edges(i);
    r2 = r_edges(i+1);
    for j = 1:m
        t1 = theta_edges(j);
        t2 = theta_edges(j+1);
        cnt = 1;
        for ii = 1:3
            rr = (r2-r1)/2 * legendre_pts(ii) + (r2+r1)/2;
            for jj = 1:3
                tt = (t2-t1)/2 * legendre_pts(jj) + (t2+t1)/2;
                if tt < 0
                    tt = tt + 2*pi;
                elseif tt >= 2*pi
                    tt = tt - 2*pi;
                end
                gaussPos_conc(idx,:) = [rr, tt];
                elem2gp_concrete((i-1)*m+j, cnt) = idx+1;
                idx = idx + 1;
                cnt = cnt + 1;
            end
        end
    end
end

%% 2. Concrete cover Gauss points and element mapping (use Gauss-Lobatto distribution)
% Cover range: [R-cover, R], n_cover radial divisions (usually n_cover = number of cover thickness segments), m circumferential divisions
r_cover_in = R - cover;
r_cover_out = R;
% n_cover_radial = 1;  % cover has only one layer
n_cover = 1 * m;     % number of cover elements
lobatto_pts = [-1, 0, 1];

% Number of cover nodes: 3 radial, 2m circumferential
Nr = 3;
Nt = 2*m;
gaussPos_cover = zeros(Nr*Nt, 2);
gp_idx_cover = zeros(Nr, Nt);

r_edges_cover = linspace(r_cover_in, r_cover_out, 2); % only one layer
theta_edges_cover = (0:m-1) * 2*pi/m; % m division points, excluding 2*pi

idx_cover = 1;
for ir = 1:Nr
    xi_r = lobatto_pts(ir);
    r1 = r_edges_cover(1);
    r2 = r_edges_cover(2);
    rr = (r2-r1)/2*xi_r + (r2+r1)/2;
    for it = 1:Nt
        seg_t = ceil(it/2);
        if mod(it,2)==1
            xi_t = lobatto_pts(1);
        elseif it~=Nt
            xi_t = lobatto_pts(2);
        else
            xi_t = lobatto_pts(3);
        end
        if it==1
            seg_t = 1; xi_t = lobatto_pts(1);
        elseif it==Nt
            seg_t = m; xi_t = lobatto_pts(3);
        end
        t1 = theta_edges_cover(seg_t);
        if seg_t == m
            t2 = 2*pi;
        else
            t2 = theta_edges_cover(seg_t+1);
        end
        tt = (t2-t1)/2*xi_t + (t2+t1)/2;
        % Correct the last Gauss point
        if abs(tt-2*pi)<1e-12
            tt = (t1 + t2)/2;
        end
        gaussPos_cover(idx_cover,:) = [rr, tt];
        gp_idx_cover(ir,it) = idx_cover+1;
        idx_cover = idx_cover + 1;
    end
end

elem2gp_cover = zeros(m, 9);
for j = 1:m
    irs = 1:3;
    its = mod((2*j-2 : 2*j), Nt) + 1; % 3 in the circumferential direction
    cnt = 1;
    for ii = 1:3
        for jj = 1:3
            elem2gp_cover(j,cnt) = gp_idx_cover(irs(ii), its(jj));
            cnt = cnt + 1;
        end
    end
end

%% 3. Merge all Gauss points
gaussPos = [gaussPos_conc; gaussPos_cover];
elem2gp_cover = elem2gp_cover + size(gaussPos_conc,1);

end