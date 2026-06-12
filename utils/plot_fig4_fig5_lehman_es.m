clear; clc; close all;

% ES-style figures for the Lehman RC bridge column validation.
% Fig. 4: force-displacement comparison.
% Fig. 5: compressive damage evolution along the column.

base_dir = fileparts(fileparts(mfilename('fullpath')));
res_dir  = fullfile(base_dir, 'results');
fig_dir  = fullfile(base_dir, 'figures');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

set(groot, 'defaultFigureColor', 'w');
set(groot, 'defaultAxesFontName', 'Arial');
set(groot, 'defaultTextFontName', 'Arial');
set(groot, 'defaultLegendFontName', 'Arial');
set(groot, 'defaultAxesFontSize', 9);
set(groot, 'defaultTextFontSize', 9);

make_fig4(res_dir, fig_dir);
make_fig5(res_dir, fig_dir, base_dir);

fprintf('Finished ES-style Fig. 4 and Fig. 5.\n');

%% ------------------------------------------------------------------------
function make_fig4(res_dir, fig_dir)
    pycuda   = load(fullfile(res_dir, 'lehman_rc_pier_force_disp_pycuda.txt'));
    opensees = load(fullfile(res_dir, 'lehman_rc_pier_force_disp_opensees.txt'));
    matlab_r = load(fullfile(res_dir, 'lehman_rc_pier_force_disp_matlab.txt'));
    exp_raw  = load(fullfile(fileparts(res_dir), 'exp', 'c815.txt'));

    opensees_full_raw = load(fullfile(res_dir, 'lehman_c815_sim_complete_opensees.txt'));
    opensees_full = opensees_full_raw(abs(opensees_full_raw(:, 2)) > 1e-9, :);
    pycuda_full = load(fullfile(res_dir, 'lehman_c815_sim_complete_pycuda.txt'));

    exp_disp_scaled = exp_raw(:, 1) * 25.4 * 0.6;
    exp_disp_full   = exp_raw(:, 1) * 25.4;
    exp_force       = exp_raw(:, 2) * 4.44822;

    c.e = [0.000, 0.000, 0.000];        % Experiment
    c.p = [0.000, 0.360, 0.680];        % PyCUDA
    c.o = [0.850, 0.325, 0.098];        % OpenSees-CUDA
    c.m = [0.455, 0.290, 0.620];        % MATLAB
    lw_exp = 1.10;
    lw_sim = 1.00;

    fig = figure('Units', 'centimeters', 'Position', [2, 2, 18.0, 12.0]);
    tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    % (a) 0.6-scaled experiment vs PyCUDA
    ax1 = nexttile(tl, 1); hold(ax1, 'on');
    h_exp_a = plot(ax1, exp_disp_scaled, exp_force, '-',  'Color', c.e, 'LineWidth', lw_exp);
    h_pyc_a = plot(ax1, pycuda(:, 1), pycuda(:, 2), '--', 'Color', c.p, 'LineWidth', lw_sim);
    format_hysteresis_axis(ax1, [-300 300], [-180 180], -300:150:300, -180:60:180, '(a)');
    ax1.XTickLabel = [];
    ylabel(ax1, 'Force (kN)', 'FontName', 'Arial', 'FontSize', 10);
    lgd1 = legend(ax1, [h_exp_a, h_pyc_a], ...
        {'Experiment (0.6\Delta)', 'PyCUDA'}, ...
        'Location', 'southeast', 'Box', 'off', 'FontSize', 6.5);
    lgd1.ItemTokenSize = [10, 6];

    % (b) PyCUDA, MATLAB, and OpenSees-CUDA on the scaled-displacement axis
    ax2 = nexttile(tl, 3); hold(ax2, 'on');
    h_pyc_b = plot(ax2, pycuda(:, 1),   pycuda(:, 2),   '--', 'Color', c.p, 'LineWidth', lw_sim);
    h_mat_b = plot(ax2, matlab_r(:, 1), matlab_r(:, 2), '--', 'Color', c.m, 'LineWidth', lw_sim);
    h_ops_b = plot(ax2, opensees(:, 2), opensees(:, 1), '--', 'Color', c.o, 'LineWidth', lw_sim);
    format_hysteresis_axis(ax2, [-300 300], [-180 180], -300:150:300, -180:60:180, '(b)');
    xlabel(ax2, 'Displacement (mm)', 'FontName', 'Arial', 'FontSize', 10);
    ylabel(ax2, 'Force (kN)', 'FontName', 'Arial', 'FontSize', 10);
    lgd2 = legend(ax2, [h_pyc_b, h_mat_b, h_ops_b], ...
        {'PyCUDA', 'MATLAB', 'OpenSees-CUDA'}, ...
        'Location', 'southeast', 'Box', 'off', 'FontSize', 6.5);
    lgd2.ItemTokenSize = [10, 6];

    % (c) full experiment vs PyCUDA
    ax3 = nexttile(tl, 2); hold(ax3, 'on');
    h_exp_c = plot(ax3, exp_disp_full,     exp_force,         '-',  'Color', c.e, 'LineWidth', lw_exp);
    h_pyc_c = plot(ax3, pycuda_full(:, 1), pycuda_full(:, 2), '--', 'Color', c.p, 'LineWidth', lw_sim);
    format_hysteresis_axis(ax3, [-450 450], [-180 180], -450:150:450, -180:60:180, '(c)');
    ax3.XTickLabel = [];
    ylabel(ax3, 'Force (kN)', 'FontName', 'Arial', 'FontSize', 10);
    lgd3 = legend(ax3, [h_exp_c, h_pyc_c], ...
        {'Experiment', 'PyCUDA'}, ...
        'Location', 'southeast', 'Box', 'off', 'FontSize', 6.5);
    lgd3.ItemTokenSize = [10, 6];

    % (d) full experiment vs OpenSees-CUDA
    ax4 = nexttile(tl, 4); hold(ax4, 'on');
    h_exp_d = plot(ax4, exp_disp_full, exp_force,     '-',  'Color', c.e, 'LineWidth', lw_exp);
    h_ops_d = plot(ax4, opensees_full(:, 2), opensees_full(:, 1), '--', 'Color', c.o, 'LineWidth', lw_sim);
    format_hysteresis_axis(ax4, [-450 450], [-180 180], -450:150:450, -180:60:180, '(d)');
    xlabel(ax4, 'Displacement (mm)', 'FontName', 'Arial', 'FontSize', 10);
    ylabel(ax4, 'Force (kN)', 'FontName', 'Arial', 'FontSize', 10);
    lgd4 = legend(ax4, [h_exp_d, h_ops_d], ...
        {'Experiment', 'OpenSees-CUDA'}, ...
        'Location', 'southeast', 'Box', 'off', 'FontSize', 6.5);
    lgd4.ItemTokenSize = [10, 6];

    out_pdf = fullfile(fig_dir, 'Fig. 4. RC column force-displacement response.pdf');
    out_png = fullfile(fig_dir, 'Fig. 4. RC column force-displacement response.png');
    exportgraphics(fig, out_pdf, 'ContentType', 'vector');
    exportgraphics(fig, out_png, 'Resolution', 600);
    fprintf('Saved Fig. 4:\n  %s\n  %s\n', out_pdf, out_png);
end
function format_hysteresis_axis(ax, x_lim, y_lim, x_tick, y_tick, panel_label)
    xlim(ax, x_lim);
    ylim(ax, y_lim);
    box(ax, 'on');
    grid(ax, 'on');
    ax.GridLineStyle = '-';
    ax.GridAlpha = 0.18;
    ax.LineWidth = 0.80;
    ax.TickDir = 'in';
    ax.XMinorTick = 'off';
    ax.YMinorTick = 'off';
    ax.FontName = 'Arial';
    ax.FontSize = 9;
    ax.XTick = x_tick;
    ax.YTick = y_tick;
    yline(ax, 0, '-', 'Color', [0.2 0.2 0.2], 'LineWidth', 0.45, 'HandleVisibility', 'off');
    xline(ax, 0, '-', 'Color', [0.2 0.2 0.2], 'LineWidth', 0.45, 'HandleVisibility', 'off');
    text(ax, -0.19, 1.012, panel_label, 'Units', 'normalized', ...
         'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom', ...
         'FontSize', 11, 'FontWeight', 'bold', 'Clipping', 'off');
end

%% ------------------------------------------------------------------------
function make_fig5(res_dir, fig_dir, base_dir)
    snap_file = fullfile(res_dir, 'damage_snapshots.npz');
    snap_idx = [0, 3, 5, 6, 7];   % 1st, 4th, and last 3 snapshots (0-indexed amp labels)
    n_panels = numel(snap_idx);
    damage = cell(1, n_panels);
    for k = 1:n_panels
        damage{k} = read_npz_array(snap_file, sprintf('amp%d_d_c_avg', snap_idx(k)));
    end

    [gp_x, gp_y] = circular_lobatto_xy();
    h_column = 4877.0;
    h_window = h_column;  % full column: all 5 elements, all 23 cross-sections
    cro_heights = section_heights();
    dist_from_base = cro_heights;

    grid_n = 86;
    xi = linspace(-305, 305, grid_n);
    yi = linspace(-305, 305, grid_n);
    [Xi, Yi] = meshgrid(xi, yi);
    Ri = hypot(Xi, Yi);
    nn = nearest_gp_index(Xi, Yi, gp_x, gp_y);

    cmap = blue_damage_colormap(256);
    levels = linspace(0, 1, 22);
    skip_threshold = 0;   % draw all 23 cross-sections regardless of damage level

    % â”€â”€ A4 portrait: 21.0 Ã— 29.7 cm â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    % Panel aspect ratio is locked to the projected column geometry so it
    % never needs manual tuning when the mesh or view angle changes.
    %
    % With view(90, el_deg) and daspect([1,1,1]):
    %   projected width  = axis y-span = 2Ã—308 = 616 mm  (xlim/ylim Â±308)
    %   projected height = y-spanÃ—sind(el) + h_colÃ—cosd(el)
    %
    % â•â• THE ONLY TWO PARAMETERS YOU EVER NEED TO TOUCH â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    col_scale = 0.92;   % fraction of figure HEIGHT each panel occupies
                        %   range (0, 1] â€” larger â†’ columns taller AND wider
    col_gap   = 0.015;  % normalised inter-panel gap
                        %   col_gap Ã— 210 mm = physical gap  (0.001 â†’ 0.21 mm)
    % â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    % Projected bounding-box geometry (do not edit these)
    h_col_data = h_column;            % 4877 mm
    ax_range   = 616;                 % axis full x-/y-span (mm) = 2 Ã— xlim half-range
    el_deg     = 18;                  % elevation used in view(90, el_deg)
    proj_h_mm  = ax_range * sind(el_deg) + h_col_data * cosd(el_deg);  % â‰ˆ 4842 mm
    proj_ratio = proj_h_mm / ax_range;  % height/width of projected box â‰ˆ 7.34

    fig_w_cm = 21.0;  fig_h_cm = 29.7;

    % Derived panel dimensions (aspect ratio = proj_ratio, automatically)
    panel_h = col_scale;
    panel_w = panel_h * (fig_h_cm / fig_w_cm) / proj_ratio;
    period  = panel_w + col_gap;
    panel_b = (1 - panel_h) / 2;   % vertically centred

    % Centre n_panels panels + colorbar on the page
    cb_w      = 0.013;
    cb_gap    = 0.010;
    cb_labels = 0.038;  % reserved width for colorbar tick-label text
    total_w   = n_panels*panel_w + (n_panels-1)*col_gap + cb_gap + cb_w + cb_labels;
    x0 = max((1 - total_w) / 2, 0.008);

    fig = figure('Units', 'centimeters', 'Position', [2, 2, fig_w_cm, fig_h_cm]);
    ax_pos = zeros(n_panels, 4);
    for k = 1:n_panels
        ax_pos(k, :) = [x0 + (k-1)*period, panel_b, panel_w, panel_h];
    end

    for k = 1:n_panels
        ax = axes(fig, 'Position', ax_pos(k, :)); %#ok<LAXES>
        hold(ax, 'on');
        colormap(ax, cmap);
        draw_damage_column(ax, damage{k}, Xi, Yi, Ri, nn, dist_from_base, ...
            h_window, levels, skip_threshold, cmap, k == 1);
    end

    % Sub-panel labels (a)â€“(e) placed ABOVE each axes (no overlap with column)
    % Position format: [left, bottom, width, height] in normalised figure units.
    % lbl_y is the TOP edge of the panel; +lbl_gap moves the box above it.
    panel_labels = {'(a)', '(b)', '(c)', '(d)', '(e)'};
    lbl_gap = 0.002;   % â† vertical gap between panel top and label bottom  (tune if needed)
    lbl_h   = 0.030;   % â† textbox height (must fit in the ~0.04 space above panel)
    for k = 1:n_panels
        lbl_x = ax_pos(k, 1);
        lbl_y = ax_pos(k, 2) + ax_pos(k, 4);   % top edge of the k-th panel
        annotation(fig, 'textbox', [lbl_x, lbl_y + lbl_gap, panel_w, lbl_h], ...
            'String', panel_labels{k}, ...
            'FontName', 'Arial', 'FontSize', 9, 'FontWeight', 'bold', ...
            'EdgeColor', 'none', ...
            'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom');
    end

    % Colorbar: cb_fill sets the bar height as a fraction of panel_h.
    % Tune until the bar matches the rendered column height.
    % Direction: 0 (white, no damage) at TOP; 1 (dark blue, full damage) at BOTTOM.
    cb_fill = 0.50;   % â† TUNE THIS  (smaller â†’ shorter bar)
    cb_h    = cb_fill * panel_h;
    cb_b    = panel_b + (panel_h - cb_h) / 2;   % centred vertically in panel
    cb_left = x0 + (n_panels-1)*period + panel_w + cb_gap;
    cb_ax = axes(fig, 'Position', [cb_left, cb_b, cb_w, cb_h], 'Visible', 'off');
    colormap(cb_ax, flipud(cmap));               % flip: white (0) at top, dark blue (1) at bottom
    cb = colorbar(cb_ax);
    cb.Ticks      = [0,   0.25,   0.5,   0.75,   1.0];
    cb.TickLabels = {'1', '0.75', '0.5', '0.25', '0'};  % labels reversed to match flipped map
    cb.FontName = 'Arial';
    cb.FontSize = 7.5;
    caxis(cb_ax, [0, 1]);

    out_pdf = fullfile(fig_dir, 'Fig. 5. RC column compressive damage evolution.pdf');
    out_png = fullfile(fig_dir, 'Fig. 5. RC column compressive damage evolution.png');
    % surf+interp generates ~170 k patches â€” NEVER use 'vector' here (100s of MB, unreadable).
    % 600 DPI on A4 portrait = 4961 Ã— 7016 px, well above any journal's requirement.
    exportgraphics(fig, out_pdf, 'ContentType', 'image', 'Resolution', 600);
    exportgraphics(fig, out_png, 'Resolution', 600);
    fprintf('Saved Fig. 5:\n  %s\n  %s\n', out_pdf, out_png);
end

function draw_damage_column(ax, dc, Xi, Yi, Ri, nn, zpos, h_window, levels, skip_threshold, cmap, show_spall_label)
    rhos_column = 305.0;
    h_spall = 584.0;
    theta = linspace(0, 2*pi, 160);
    cx = rhos_column * cos(theta);
    cy = rhos_column * sin(theta);

    for cro = numel(zpos):-1:1
        if zpos(cro) > h_window
            continue;
        end
        dc_sec = dc(cro, :);
        if max(dc_sec) < skip_threshold
            continue;
        end
        Zi = dc_sec(nn);
        Zi = reshape(Zi, size(Xi));
        Zi(Ri > rhos_column) = NaN;
        C = discretize_to_levels(Zi, levels);
        surf(ax, Xi, Yi, zpos(cro) * ones(size(Xi)), C, ...
            'EdgeColor', 'none', 'FaceColor', 'interp');
    end

    plot3(ax, cx, cy, zeros(size(cx)), '-', 'Color', [0.25 0.25 0.25], 'LineWidth', 0.40);
    plot3(ax, cx, cy, h_window * ones(size(cx)), '-', 'Color', [0.25 0.25 0.25], 'LineWidth', 0.40);
    plot3(ax, cx, cy, h_spall * ones(size(cx)), '--', 'Color', [0.30 0.30 0.30], 'LineWidth', 0.55);
    if show_spall_label
        plot3(ax, [rhos_column + 55, rhos_column + 55], [0, 0], [0, h_spall], ...
            '-', 'Color', [0.30 0.30 0.30], 'LineWidth', 0.45);
        plot3(ax, [rhos_column + 25, rhos_column + 85], [0, 0], [0, 0], ...
            '-', 'Color', [0.30 0.30 0.30], 'LineWidth', 0.45);
        plot3(ax, [rhos_column + 25, rhos_column + 85], [0, 0], [h_spall, h_spall], ...
            '-', 'Color', [0.30 0.30 0.30], 'LineWidth', 0.45);
        text(ax, rhos_column + 95, 0, 0.5 * h_spall, '584 mm', ...
            'FontName', 'Arial', 'FontSize', 8, 'Color', [0.20 0.20 0.20], ...
            'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle', ...
            'Rotation', 90);
    end
    for t = linspace(0, 2*pi, 9)
        plot3(ax, [rhos_column*cos(t), rhos_column*cos(t)], ...
                  [rhos_column*sin(t), rhos_column*sin(t)], ...
                  [0, h_window], '-', 'Color', [0.55 0.55 0.55], 'LineWidth', 0.25);
    end

    xlim(ax, [-308, 308]);
    ylim(ax, [-308, 308]);
    zlim(ax, [0, h_window]);
    caxis(ax, [0, 1]);
    colormap(ax, cmap);
    view(ax, 90, 18);
    axis(ax, 'off');
    % axis(ax, 'vis3d');
    daspect(ax, [1, 1, 1]);
    set(ax, 'Projection', 'orthographic');
end

function C = discretize_to_levels(Z, levels)
    C = Z;
    for i = 1:(numel(levels)-1)
        mask = Z >= levels(i) & Z < levels(i+1);
        C(mask) = 0.5 * (levels(i) + levels(i+1));
    end
    C(Z >= levels(end)) = levels(end);
end

function [gp_x, gp_y] = circular_lobatto_xy()
    R = 305.0; r_core = 290.0; r_small = 5.0;
    d_radial = 6; d_circular = 8;
    th_edges = linspace(0, 2*pi, d_circular + 1);
    r_edges = linspace(r_small, r_core, d_radial + 1);

    th_nodes = zeros(1, 2*d_circular);
    for j = 1:d_circular
        th_nodes(2*j - 1) = th_edges(j);
        th_nodes(2*j) = 0.5 * (th_edges(j) + th_edges(j+1));
    end
    r_nodes = zeros(1, 2*d_radial + 1);
    for i = 1:d_radial
        r_nodes(2*i - 1) = r_edges(i);
        r_nodes(2*i) = 0.5 * (r_edges(i) + r_edges(i+1));
    end
    r_nodes(end) = r_edges(end);
    r_cover = [r_core, 0.5*(r_core + R), R];

    [THc, Rc] = meshgrid(th_nodes, r_nodes);
    [THv, Rv] = meshgrid(th_nodes, r_cover);
    % Match f_generate_circular_gauss_points_lobatto.py exactly:
    % radial index is the outer loop and angular index is the inner loop.
    r = [0; reshape(Rc.', [], 1); reshape(Rv.', [], 1)];
    th = [0; reshape(THc.', [], 1); reshape(THv.', [], 1)];
    gp_x = r .* cos(th);
    gp_y = r .* sin(th);
end

function nn = nearest_gp_index(Xi, Yi, gp_x, gp_y)
    pts = [Xi(:), Yi(:)];
    gp = [gp_x(:), gp_y(:)];
    dist2 = (pts(:,1) - gp(:,1)').^2 + (pts(:,2) - gp(:,2)').^2;
    [~, nn] = min(dist2, [], 2);
end

function cro_heights = section_heights()
    % Returns the physical z-position (mm) of each of the 23 cross-sections.
    % Mesh: COORD = [0, 800, 1800, 2800, 3800, h_column], 5 elements.
    % Element 0 (0-800 mm)   : 7-point Gauss-Lobatto quadrature.
    % Elements 1-4            : 5-point Gauss-Lobatto quadrature.
    % Shared endpoints are counted once (from the next element's side),
    % giving n_cro = 6+4+4+4+5 = 23 unique cross-sections.
    h_column = 4877.0;
    coord = [0, 800, 1800, 2800, 3800, h_column];

    % 7-point GL nodes on [0, 1] for element 0
    sqrt15 = sqrt(15.0);
    u1 = (105 - 14*sqrt15) / 231;
    u2 = (105 + 14*sqrt15) / 231;
    xi_list_7 = [0.0, (1-sqrt(u2))/2, (1-sqrt(u1))/2, 0.5, ...
                 (1+sqrt(u1))/2, (1+sqrt(u2))/2, 1.0];

    % 5-point GL nodes on [0, 1] for elements 1-4
    sqrt37 = sqrt(3.0 / 7.0);
    xi_list_5 = [0.0, (1.0 - sqrt37)/2.0, 0.5, (1.0 + sqrt37)/2.0, 1.0];

    cro_heights = [];
    for ne = 1:(numel(coord)-1)
        if ne == 1
            xi_list = xi_list_7;   % element 0: 7-pt GL
        else
            xi_list = xi_list_5;   % elements 1-4: 5-pt GL
        end
        if ne == numel(coord)-1
            xis = xi_list;         % last element: include endpoint
        else
            xis = xi_list(1:end-1); % non-last: exclude shared endpoint
        end
        for xi = xis
            cro_heights(end+1) = coord(ne) + xi * (coord(ne+1) - coord(ne)); %#ok<AGROW>
        end
    end
end

function cmap = blue_damage_colormap(n)
    anchors = [
        1.000, 1.000, 1.000;
        0.800, 0.905, 0.980;
        0.390, 0.710, 0.920;
        0.080, 0.380, 0.760;
        0.040, 0.100, 0.430
    ];
    x = linspace(0, 1, size(anchors, 1));
    xi = linspace(0, 1, n);
    cmap = [interp1(x, anchors(:,1), xi)', ...
            interp1(x, anchors(:,2), xi)', ...
            interp1(x, anchors(:,3), xi)'];
end

%% ------------------------------------------------------------------------
function arr = read_npz_array(npz_file, var_name)
    tmp_dir = fullfile(tempdir, ['npz_', char(java.util.UUID.randomUUID)]);
    mkdir(tmp_dir);
    cleanup = onCleanup(@() safe_rmdir(tmp_dir));
    unzip(npz_file, tmp_dir);
    npy_file = fullfile(tmp_dir, [var_name, '.npy']);
    if ~exist(npy_file, 'file')
        error('Variable "%s" not found in %s.', var_name, npz_file);
    end
    arr = read_npy(npy_file);
end

function safe_rmdir(tmp_dir)
    if exist(tmp_dir, 'dir')
        rmdir(tmp_dir, 's');
    end
end

function arr = read_npy(npy_file)
    fid = fopen(npy_file, 'r');
    if fid < 0
        error('Cannot open %s.', npy_file);
    end
    cleaner = onCleanup(@() fclose(fid));

    magic = fread(fid, 6, 'uint8')';
    if ~isequal(magic, [147, double('NUMPY')])
        error('Invalid NPY file: %s.', npy_file);
    end
    major = fread(fid, 1, 'uint8');
    fread(fid, 1, 'uint8');
    if major <= 1
        header_len = fread(fid, 1, 'uint16', 0, 'ieee-le');
    else
        header_len = fread(fid, 1, 'uint32', 0, 'ieee-le');
    end
    header = fread(fid, header_len, '*char')';

    descr = regexp(header, '''descr'':\s*''([^'']+)''', 'tokens', 'once');
    shape_txt = regexp(header, '''shape'':\s*\(([^\)]*)\)', 'tokens', 'once');
    fortran_txt = regexp(header, '''fortran_order'':\s*(True|False)', 'tokens', 'once');
    if isempty(descr) || isempty(shape_txt) || isempty(fortran_txt)
        error('Cannot parse NPY header: %s.', header);
    end
    descr = descr{1};
    shape_parts = strtrim(strsplit(shape_txt{1}, ','));
    shape_parts = shape_parts(~cellfun('isempty', shape_parts));
    shape = cellfun(@str2double, shape_parts);
    fortran_order = strcmp(fortran_txt{1}, 'True');

    [precision, machinefmt] = npy_precision(descr);
    data = fread(fid, prod(shape), ['*', precision], 0, machinefmt);

    if isempty(shape)
        arr = data;
    elseif fortran_order
        arr = reshape(data, shape);
    else
        arr = reshape(data, fliplr(shape));
        arr = permute(arr, numel(shape):-1:1);
    end
    arr = double(arr);
end

function [precision, machinefmt] = npy_precision(descr)
    endian = descr(1);
    dtype = descr(2:end);
    switch dtype
        case 'f4'
            precision = 'single';
        case 'f8'
            precision = 'double';
        case 'i4'
            precision = 'int32';
        case 'i8'
            precision = 'int64';
        case 'u4'
            precision = 'uint32';
        case 'u8'
            precision = 'uint64';
        otherwise
            error('Unsupported NPY dtype: %s.', descr);
    end
    if endian == '>'
        machinefmt = 'ieee-be';
    else
        machinefmt = 'ieee-le';
    end
end



