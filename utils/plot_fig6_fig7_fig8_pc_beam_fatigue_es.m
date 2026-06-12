clear; clc; close all;

% ES-style figures for the unbonded PC beam fatigue example.
% Fig. 6: tensile damage evolution.
% Fig. 7: section strain/stress redistribution and bottom-fiber hysteresis.
% Fig. 8: EI change along the beam at peak and valley load levels.

base_dir = fileparts(fileparts(mfilename('fullpath')));
res_dir  = fullfile(base_dir, 'results');
fig_dir  = fullfile(base_dir, 'figures');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

data_file = fullfile(res_dir, 'pc_beam_fatigue_fig6_8_data.mat');
if ~exist(data_file, 'file')
    error('Data file not found: %s\nRun pc_beam_fatigue_modal_gpu.py first.', data_file);
end
S = load(data_file);

set(groot, 'defaultFigureColor', 'w');
set(groot, 'defaultAxesFontName', 'Arial');
set(groot, 'defaultTextFontName', 'Arial');
set(groot, 'defaultLegendFontName', 'Arial');
set(groot, 'defaultAxesFontSize', 9);
set(groot, 'defaultTextFontSize', 9);

make_fig6(S, fig_dir);
make_fig7(S, fig_dir);
make_fig8(S, fig_dir);

fprintf('Finished ES-style Fig. 6, Fig. 7, and Fig. 8.\n');

%% ------------------------------------------------------------------------
function make_fig6(S, fig_dir)
    cycles_to_plot = [1, 10, 100];
    idx = indices_for_cycles(S.damage_cycles(:)', cycles_to_plot);
    x = S.x_cro(:)';
    y = S.y_profile(:)';
    L = scalar(S.L_beam);
    h = scalar(S.h_section);
    load_x = scalar(S.load_x);
    cmap = orange_damage_colormap(256);
    dmax = max(S.d_t_distribution(idx, :, :), [], 'all');
    vmax = max(0.05, ceil(dmax * 20) / 20);

    fig = figure('Units', 'centimeters', 'Position', [2, 2, 18.0, 8.6]);
    tl = tiledlayout(fig, 3, 1, 'TileSpacing', 'compact', 'Padding', 'compact');

    labels = {'(a)', '(b)', '(c)'};
    for k = 1:numel(idx)
        ax = nexttile(tl, k); hold(ax, 'on');
        D = squeeze(S.d_t_distribution(idx(k), :, :))';
        [X, Y] = meshgrid(x, y);
        surf(ax, X, Y, zeros(size(D)), D, 'EdgeColor', 'none', 'FaceColor', 'interp');
        view(ax, 2);
        colormap(ax, cmap);
        clim(ax, [0, vmax]);
        pbaspect(ax, [L, h, 1]);
        format_axis(ax);
        xlim(ax, [0, L]);
        ylim(ax, [-h/2, h/2]);
        ax.YTick = [-140, 0, 140];
        ylabel(ax, 'y (mm)', 'FontSize', 9);
        if k == numel(idx)
            xlabel(ax, 'x (mm)', 'FontSize', 9);
        else
            ax.XTickLabel = [];
        end
        if k == 1
            draw_load_marker_damage(ax, load_x, h);
        end
        panel_label(ax, labels{k});
        text(ax, 0.985, 0.84, sprintf('Cycle %d', cycles_to_plot(k)), ...
            'Units', 'normalized', 'HorizontalAlignment', 'right', ...
            'VerticalAlignment', 'middle', 'FontName', 'Arial', ...
            'FontSize', 8, 'Color', [0.15 0.15 0.15]);
    end

    cb = colorbar;
    cb.Layout.Tile = 'east';
    cb.FontName = 'Arial';
    cb.FontSize = 7.5;
    cb.Ticks = linspace(0, vmax, 4);
    cb.Label.String = 'Tensile damage';
    cb.Label.FontName = 'Arial';
    cb.Label.FontSize = 8;

    export_pair(fig, fig_dir, 'Fig. 6. PC beam tensile damage evolution', 'image');
end

%% ------------------------------------------------------------------------
function make_fig7(S, fig_dir)
    cycles_to_plot = [1, 100];
    idx = indices_for_cycles(S.profile_record_cycles(:)', cycles_to_plot);
    y = S.y_profile(:);
    h = scalar(S.h_section);
    colors = [0.10 0.10 0.10;
              0.70 0.12 0.08];

    fig = figure('Units', 'centimeters', 'Position', [2, 2, 18.0, 10.2]);
    tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'loose');

    ax1 = nexttile(tl, 1); hold(ax1, 'on');
    h_lines = gobjects(numel(idx), 1);
    for k = 1:numel(idx)
        h_lines(k) = plot(ax1, S.stress_profiles_peak(idx(k), :)', y, '-o', ...
            'Color', colors(k, :), 'MarkerSize', 2.8, ...
            'MarkerFaceColor', 'w', 'LineWidth', 1.00);
    end
    xline(ax1, 0, '-', 'Color', [0.3 0.3 0.3], 'LineWidth', 0.45, 'HandleVisibility', 'off');
    format_profile_axis(ax1, h);
    xlim(ax1, padded_limits(S.stress_profiles_peak(idx, :), 0.12));
    xlabel(ax1, 'Stress (MPa)', 'FontSize', 9);
    ylabel(ax1, 'y (mm)', 'FontSize', 9);
    panel_label(ax1, '(a)');

    ax2 = nexttile(tl, 3); hold(ax2, 'on');
    stress_ref = S.stress_profiles_peak(idx(1), :)';
    stress_delta = S.stress_profiles_peak(idx(2), :)' - stress_ref;
    fill_between_x(ax2, stress_delta, y, [0.92 0.48 0.22]);
    h_delta = plot(ax2, stress_delta, y, '-o', ...
        'Color', [0.72 0.15 0.08], 'MarkerSize', 2.8, ...
        'MarkerFaceColor', 'w', 'LineWidth', 1.05);
    xline(ax2, 0, '-', 'Color', [0.3 0.3 0.3], 'LineWidth', 0.45, 'HandleVisibility', 'off');
    format_profile_axis(ax2, h);
    xlim(ax2, padded_limits(stress_delta, 0.18));
    xlabel(ax2, '\Delta stress, Cycle 100 - Cycle 1 (MPa)', 'FontSize', 9);
    ylabel(ax2, 'y (mm)', 'FontSize', 9);
    panel_label(ax2, '(b)');

    ax3 = nexttile(tl, 2); hold(ax3, 'on');
    eps_bot = S.eps_bot_history(:) * 1e3;
    sig_bot = S.stress_bot_history(:);
    ds = max(floor(numel(eps_bot) / 5000), 1);
    plot(ax3, eps_bot(1:ds:end), sig_bot(1:ds:end), '-', ...
        'Color', [0.78 0.28 0.12], 'LineWidth', 0.55);
    xline(ax3, 0, '-', 'Color', [0.3 0.3 0.3], 'LineWidth', 0.45, 'HandleVisibility', 'off');
    yline(ax3, 0, '-', 'Color', [0.3 0.3 0.3], 'LineWidth', 0.45, 'HandleVisibility', 'off');
    format_axis(ax3);
    xlabel(ax3, 'Strain (10^{-3})', 'FontSize', 9);
    ylabel(ax3, 'Stress (MPa)', 'FontSize', 9);
    panel_label(ax3, '(c)');

    ax4 = nexttile(tl, 4); hold(ax4, 'on');
    [eps_mat, sig_mat, sigma_min, sigma_max] = run_material_cycle_from_first_struct_cycle(S, 100);
    plot(ax4, eps_mat * 1e3, sig_mat, '-', ...
        'Color', [0.18 0.38 0.68], 'LineWidth', 0.70);
    xline(ax4, 0, '-', 'Color', [0.3 0.3 0.3], 'LineWidth', 0.45, 'HandleVisibility', 'off');
    yline(ax4, 0, '-', 'Color', [0.3 0.3 0.3], 'LineWidth', 0.45, 'HandleVisibility', 'off');
    format_axis(ax4);
    xlabel(ax4, 'Strain (10^{-3})', 'FontSize', 9);
    ylabel(ax4, 'Stress (MPa)', 'FontSize', 9);
    panel_label(ax4, '(d)');

    lgd = legend(ax1, h_lines, compose('Cycle %d', cycles_to_plot), ...
        'Location', 'southwest', 'Box', 'off', 'FontSize', 7);
    lgd.ItemTokenSize = [10, 6];
    lgd2 = legend(ax2, h_delta, {'Cycle 100 - Cycle 1'}, ...
        'Location', 'northwest', 'Box', 'off', 'FontSize', 7);
    lgd2.ItemTokenSize = [10, 6];

    export_pair(fig, fig_dir, 'Fig. 7. PC beam section stress redistribution', 'vector');
end

%% ------------------------------------------------------------------------
function [data_strain, data_stress, sigma_min, sigma_max] = run_material_cycle_from_first_struct_cycle(S, n_cycles)
    utils_dir = fileparts(mfilename('fullpath'));
    mat = load(fullfile(utils_dir, 'fiber_params.mat'));

    stress_bot = S.stress_bot_history(:);
    n_per_cycle = max(3, floor((numel(stress_bot) - 1) / n_cycles) + 1);
    first_cycle = stress_bot(1:min(n_per_cycle, numel(stress_bot)));
    sigma_min = min(first_cycle);
    sigma_max = max(first_cycle);

    Ec = scalar(mat.Ec0_base);
    n = scalar(mat.n);
    E0 = Ec / n;
    fre = 0.01;
    seta_group = [0.8, 0.2, 0.4*fre, 0.8*fre, 0.4*fre, 0.8*fre, 0.6];

    W_total_pos = mat.W_total_pos_base * Ec / scalar(mat.Ec0_base);
    W_total_neg = mat.W_total_neg_base * Ec / scalar(mat.Ec0_base);
    f_peak_pos = mat.f_peak_pos_base * Ec / scalar(mat.Ec0_base);

    t_cycle = linspace(0, 2*pi, 39)';
    stress_cycle = sigma_min + (sigma_max - sigma_min) * 0.5 .* (1 - cos(t_cycle));
    stress_target = repmat(stress_cycle, n_cycles, 1);

    F_prev = zeros(n, 1);
    f_thre_max = E0 * mat.strain0_pos(:);
    f_thre_min = E0 * mat.strain0_neg(:);
    x_max = mat.strain0_pos(:);
    x_min = mat.strain0_neg(:);
    d_c = zeros(n, 1);
    d_t = zeros(n, 1);
    u_pl = zeros(n, 1);
    u_pl_min = zeros(n, 1);
    u_pl_max = zeros(n, 1);
    u_prev = 0;
    k_prev = Ec;
    W_dissipated_pos = zeros(n, 1);
    W_dissipated_neg = zeros(n, 1);
    W_friction_pos = zeros(n, 1);
    W_friction_neg = zeros(n, 1);
    W_plastic_pos = zeros(n, 1);
    W_plastic_neg = zeros(n, 1);
    energy_direction = ones(n, 1);
    stress_trial = 0;

    data_strain = zeros(numel(stress_target), 1);
    data_stress = zeros(numel(stress_target), 1);

    for i = 1:numel(stress_target)
        target = stress_target(i);
        load_strain = (target - stress_trial) / Ec;
        converged = false;

        for iteration = 1:100
            u_trial = u_prev + load_strain;
            [stress_trial, k, F_prev_trial, d_c_trial, d_t_trial, u_pl_trial, u_pl_max_trial, u_pl_min_trial, ...
             f_thre_max_trial, f_thre_min_trial, x_max_trial, x_min_trial, ...
             W_dissipated_pos_trial, W_dissipated_neg_trial, W_friction_pos_trial, W_friction_neg_trial, ...
             W_plastic_pos_trial, W_plastic_neg_trial, energy_direction_trial, f_peak_pos_trial] = ...
                f_concrete_consititutive_model(u_trial, u_prev, F_prev, k_prev, E0, n, ...
                mat.strain0_pos(:), mat.alpha_pos(:), mat.strain0_neg(:), mat.alpha_neg(:), ...
                d_c, d_t, u_pl, u_pl_max, u_pl_min, ...
                f_thre_max, f_thre_min, x_max, x_min, seta_group, ...
                W_total_pos(:), W_total_neg(:), ...
                W_dissipated_pos, W_dissipated_neg, ...
                W_friction_pos, W_friction_neg, ...
                W_plastic_pos, W_plastic_neg, ...
                energy_direction, f_peak_pos(:), mat.strain_peak_pos(:));

            res_stress = target - stress_trial;
            if abs(target) < 1e-6
                converged = abs(res_stress) < 1e-3 * max(abs([sigma_min, sigma_max]));
            else
                converged = abs(res_stress / target) < 1e-3;
            end
            if converged
                break;
            end
            load_strain = load_strain + res_stress / Ec;
        end

        F_prev = F_prev_trial;
        k_prev = k;
        x_max = x_max_trial;
        x_min = x_min_trial;
        f_thre_max = f_thre_max_trial;
        f_thre_min = f_thre_min_trial;
        d_c = d_c_trial;
        d_t = d_t_trial;
        u_pl = u_pl_trial;
        u_pl_max = u_pl_max_trial;
        u_pl_min = u_pl_min_trial;
        W_dissipated_pos = W_dissipated_pos_trial;
        W_dissipated_neg = W_dissipated_neg_trial;
        W_friction_pos = W_friction_pos_trial;
        W_friction_neg = W_friction_neg_trial;
        W_plastic_pos = W_plastic_pos_trial;
        W_plastic_neg = W_plastic_neg_trial;
        energy_direction = energy_direction_trial;
        f_peak_pos = f_peak_pos_trial;
        u_prev = u_trial;

        data_strain(i) = u_trial;
        data_stress(i) = stress_trial;
    end
end

%% ------------------------------------------------------------------------
function make_fig8(S, fig_dir)
    cycles_to_plot = [1, 10, 100];
    idx = indices_for_cycles(S.modal_cycles(:)', cycles_to_plot);
    x = S.x_cro(:)';
    L = scalar(S.L_beam);
    load_x = scalar(S.load_x);
    EI0 = S.EI_baseline(:)';
    EI0_safe = EI0;
    EI0_safe(abs(EI0_safe) < 1e-12) = 1.0;
    colors = [0.10 0.10 0.10;
              0.00 0.36 0.68;
              0.86 0.42 0.12];

    fig = figure('Units', 'centimeters', 'Position', [2, 2, 18.0, 6.2]);
    ax = axes(fig); hold(ax, 'on');

    h_lower = gobjects(numel(idx), 1);
    h_upper = gobjects(numel(idx), 1);
    txt_lower = strings(numel(idx), 1);
    txt_upper = strings(numel(idx), 1);
    for k = 1:numel(idx)
        y_max = (S.EI_at_Pmax(idx(k), :) - EI0) ./ EI0_safe * 100;
        y_min = (S.EI_at_Pmin(idx(k), :) - EI0) ./ EI0_safe * 100;
        h_min = plot(ax, x, y_min, '--', 'Color', colors(k, :), ...
            'LineWidth', 1.05);
        h_max = plot(ax, x, y_max, '-', 'Color', colors(k, :), ...
            'LineWidth', 1.15);
        h_lower(k) = h_min;
        h_upper(k) = h_max;
        txt_lower(k) = sprintf('Cycle %d, lower load point', cycles_to_plot(k));
        txt_upper(k) = sprintf('Cycle %d, upper load point', cycles_to_plot(k));
    end
    yline(ax, 0, '-', 'Color', [0.25 0.25 0.25], 'LineWidth', 0.45, 'HandleVisibility', 'off');
    xline(ax, load_x, ':', 'Color', [0.35 0.35 0.35], 'LineWidth', 0.75, 'HandleVisibility', 'off');
    format_axis(ax);
    xlim(ax, [0, L]);
    xlabel(ax, 'x (mm)', 'FontSize', 10);
    ylabel(ax, 'EI change (%)', 'FontSize', 10);
    y_arrow_top = 0.88;
    y_arrow_bot = 0.22;
    quiver(ax, load_x, y_arrow_top, 0, y_arrow_bot - y_arrow_top, 0, ...
        'Color', [0.25 0.25 0.25], 'LineWidth', 0.70, ...
        'MaxHeadSize', 0.45, 'HandleVisibility', 'off');
    plot(ax, load_x, y_arrow_bot, 'v', 'Color', [0.25 0.25 0.25], ...
        'MarkerFaceColor', [0.25 0.25 0.25], 'MarkerSize', 3.2, ...
        'HandleVisibility', 'off');
    text(ax, load_x + 0.018 * L, 0.5 * (y_arrow_top + y_arrow_bot), 'Load point', ...
        'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle', ...
        'FontName', 'Arial', 'FontSize', 7.5, 'Color', [0.25 0.25 0.25]);
    lgd = legend(ax, [h_lower; h_upper], [txt_lower; txt_upper], ...
        'Location', 'southwest', 'Box', 'off', 'FontSize', 6.6, ...
        'NumColumns', 2);
    lgd.ItemTokenSize = [10, 6];

    export_pair(fig, fig_dir, 'Fig. 8. PC beam EI breathing effect', 'vector');
end

%% ------------------------------------------------------------------------
function idx = indices_for_cycles(all_cycles, wanted_cycles)
    idx = zeros(size(wanted_cycles));
    for k = 1:numel(wanted_cycles)
        hit = find(all_cycles == wanted_cycles(k), 1);
        if isempty(hit)
            error('Cycle %d is not available in the exported data.', wanted_cycles(k));
        end
        idx(k) = hit;
    end
end

function format_axis(ax)
    box(ax, 'on');
    grid(ax, 'on');
    ax.GridLineStyle = '-';
    ax.GridAlpha = 0.16;
    ax.LineWidth = 0.80;
    ax.TickDir = 'in';
    ax.XMinorTick = 'off';
    ax.YMinorTick = 'off';
    ax.FontName = 'Arial';
    ax.FontSize = 9;
end

function format_profile_axis(ax, h)
    format_axis(ax);
    ylim(ax, [-h/2, h/2]);
    ax.YTick = -h/2:70:h/2;
end

function panel_label(ax, txt)
    text(ax, 0.000, 1.018, txt, 'Units', 'normalized', ...
        'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom', ...
        'FontSize', 10, 'FontWeight', 'bold', 'Clipping', 'off');
end


function draw_load_marker_damage(ax, load_x, h)
    y_edge = 0.5 * h;
    y_top  = 0.72 * h;
    y_bot  = 0.55 * h;
    quiver(ax, load_x, y_top, 0, y_bot - y_top, 0, ...
        'Color', [0.25 0.25 0.25], 'LineWidth', 0.75, ...
        'MaxHeadSize', 0.75, 'Clipping', 'off', 'HandleVisibility', 'off');
    plot(ax, load_x, y_bot, 'v', 'Color', [0.25 0.25 0.25], ...
        'MarkerFaceColor', [0.25 0.25 0.25], 'MarkerSize', 4.0, ...
        'Clipping', 'off', 'HandleVisibility', 'off');
    text(ax, load_x + 0.018 * diff(xlim(ax)), y_top - 0.06 * h, 'Load point', ...
        'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle', ...
        'FontName', 'Arial', 'FontSize', 7.5, 'Color', [0.25 0.25 0.25], ...
        'Clipping', 'off');
end
function fill_between_x(ax, x, y, color)
    xp = [zeros(numel(x), 1); flipud(x(:))];
    yp = [y(:); flipud(y(:))];
    patch(ax, xp, yp, color, 'FaceAlpha', 0.18, ...
        'EdgeColor', 'none', 'HandleVisibility', 'off');
end

function lim = padded_limits(x, pad_frac)
    xmin = min(x, [], 'all');
    xmax = max(x, [], 'all');
    if abs(xmax - xmin) < 1e-12
        delta = max(abs(xmax), 1) * 0.1;
    else
        delta = (xmax - xmin) * pad_frac;
    end
    lim = [xmin - delta, xmax + delta];
end

function cmap = orange_damage_colormap(n)
    base = [1.00 1.00 1.00;
            1.00 0.91 0.78;
            0.96 0.58 0.25;
            0.78 0.19 0.10;
            0.36 0.04 0.03];
    xi = linspace(0, 1, size(base, 1));
    xq = linspace(0, 1, n);
    cmap = interp1(xi, base, xq, 'pchip');
    cmap = max(min(cmap, 1), 0);
end

function val = scalar(x)
    val = x(1);
end

function export_pair(fig, fig_dir, name, content_type)
    out_pdf = fullfile(fig_dir, [name, '.pdf']);
    out_png = fullfile(fig_dir, [name, '.png']);
    if strcmpi(content_type, 'image')
        exportgraphics(fig, out_pdf, 'ContentType', 'image', 'Resolution', 600);
    else
        exportgraphics(fig, out_pdf, 'ContentType', 'vector');
    end
    exportgraphics(fig, out_png, 'Resolution', 600);
    fprintf('Saved %s:\n  %s\n  %s\n', name, out_pdf, out_png);
end
