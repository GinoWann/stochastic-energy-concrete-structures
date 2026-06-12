clear; clc; close all;

% ES-style Fig. 12: moving-vehicle response of the PC girder bridge.
% Only the final best-aligned simulation is plotted.

base_dir = fileparts(fileparts(mfilename('fullpath')));
res_dir  = fullfile(base_dir, 'results');
exp_dir  = fullfile(base_dir, 'exp');
fig_dir  = fullfile(base_dir, 'figures');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

set(groot, 'defaultFigureColor',    'w');
set(groot, 'defaultAxesFontName',   'Arial');
set(groot, 'defaultTextFontName',   'Arial');
set(groot, 'defaultLegendFontName', 'Arial');
set(groot, 'defaultAxesFontSize',   9);
set(groot, 'defaultTextFontSize',   9);

make_fig12(res_dir, exp_dir, fig_dir);
fprintf('Done.\n');

%% ------------------------------------------------------------------------
function make_fig12(res_dir, exp_dir, fig_dir)
    c_exp  = [0.00 0.00 0.00];
    c_sim  = [0.00 0.36 0.68];
    lw_exp = 1.05;
    lw_sim = 0.95;

    exp_strain = clean_rows(readmatrix(fullfile(exp_dir, 'vbi_deng_exp_strain.txt')));
    exp_disp   = clean_rows(readmatrix(fullfile(exp_dir, 'vbi_deng_exp_displace.txt')));
    sim_A      = clean_rows(readmatrix(fullfile(res_dir, 'aashto_vbi_s4_setA.txt'), 'FileType', 'text'));
    sim_B      = clean_rows(readmatrix(fullfile(res_dir, 'aashto_vbi_s4_setB.txt'), 'FileType', 'text'));

    % Simulation files: t, disp_incr, disp_total, strain.
    t_str_exp = exp_strain(:, 1);
    e_str_exp = exp_strain(:, 2);
    t_str_sim = sim_A(:, 1);
    e_str_sim = sim_A(:, 4);

    t_dis_exp = exp_disp(:, 1);
    d_dis_exp = -exp_disp(:, 2);  % downward positive, following the diagnostic script
    t_dis_sim = sim_B(:, 1);
    d_dis_sim = -sim_B(:, 2);

    shift_strain = best_shift(t_str_exp, e_str_exp, t_str_sim, e_str_sim);
    shift_disp   = best_shift(t_dis_exp, exp_disp(:, 2), t_dis_sim, sim_B(:, 2));

    fig = figure('Units', 'centimeters', 'Position', [2, 2, 18.0, 6.8]);
    tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'loose');

    ax1 = nexttile(tl, 1); hold(ax1, 'on');
    h_exp_1 = plot(ax1, t_str_exp, e_str_exp, '-', ...
        'Color', c_exp, 'LineWidth', lw_exp);
    h_sim_1 = plot(ax1, t_str_sim + shift_strain, e_str_sim, '--', ...
        'Color', c_sim, 'LineWidth', lw_sim);
    format_axis(ax1, [0 1.6], [-5 40], 0:0.4:1.6, 0:10:40, '(a)');
    xlabel(ax1, 'Time (s)', 'FontSize', 9);
    ylabel(ax1, 'Strain (\mue)', 'FontSize', 9);
    add_legend(ax1, [h_exp_1, h_sim_1]);

    ax2 = nexttile(tl, 2); hold(ax2, 'on');
    h_exp_2 = plot(ax2, t_dis_exp, d_dis_exp, '-', ...
        'Color', c_exp, 'LineWidth', lw_exp);
    h_sim_2 = plot(ax2, t_dis_sim + shift_disp, d_dis_sim, '--', ...
        'Color', c_sim, 'LineWidth', lw_sim);
    format_axis(ax2, [0 1.6], [-0.2 2.0], 0:0.4:1.6, 0:0.5:2.0, '(b)');
    xlabel(ax2, 'Time (s)', 'FontSize', 9);
    ylabel(ax2, 'Deflection (mm)', 'FontSize', 9);

    out_pdf = fullfile(fig_dir, 'Fig. 12. Moving-vehicle response of PC girder bridge.pdf');
    out_png = fullfile(fig_dir, 'Fig. 12. Moving-vehicle response of PC girder bridge.png');
    exportgraphics(fig, out_pdf, 'ContentType', 'vector');
    exportgraphics(fig, out_png, 'Resolution', 600);
    fprintf('Saved:\n  %s\n  %s\n', out_pdf, out_png);
    fprintf('Best shifts: strain %+d ms, deflection %+d ms\n', ...
        round(shift_strain * 1000), round(shift_disp * 1000));
end

%% ------------------------------------------------------------------------
function data = clean_rows(data)
    data = data(all(~isnan(data), 2), :);
end

function shift = best_shift(t_e, y_e, t_s, y_s)
    grid = -0.050:0.005:0.120;
    rms_vals = zeros(size(grid));
    for i = 1:numel(grid)
        rms_vals(i) = residual_percent(t_e, y_e, t_s, y_s, grid(i));
    end
    [~, idx] = min(rms_vals);
    shift = grid(idx);
end

function r = residual_percent(t_e, y_e, t_s, y_s, shift)
    t_shift = t_s + shift;
    y_i = interp1(t_shift, y_s, t_e, 'linear', NaN);
    valid = ~isnan(y_i) & t_e >= max(min(t_e), min(t_shift)) & ...
        t_e <= min(max(t_e), max(t_shift));
    err = y_i(valid) - y_e(valid);
    r = sqrt(mean(err.^2)) / max(abs(y_e)) * 100.0;
end

function add_legend(ax, handles)
    lgd = legend(ax, handles, {'Experiment', 'Simulation'}, ...
        'Location', 'northeast', 'Orientation', 'vertical', ...
        'Box', 'off', 'FontSize', 7);
    lgd.ItemTokenSize = [12, 6];
end

function format_axis(ax, x_lim, y_lim, x_tick, y_tick, panel_label)
    xlim(ax, x_lim);
    ylim(ax, y_lim);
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
    if isprop(ax, 'Toolbar') && ~isempty(ax.Toolbar)
        ax.Toolbar.Visible = 'off';
    end
    ax.XTick = x_tick;
    ax.YTick = y_tick;
    xtickangle(ax, 0);
    yline(ax, 0, '-', 'Color', [0.25 0.25 0.25], ...
        'LineWidth', 0.45, 'HandleVisibility', 'off');
    xline(ax, 0, '-', 'Color', [0.25 0.25 0.25], ...
        'LineWidth', 0.45, 'HandleVisibility', 'off');
    text(ax, -0.11, 1.02, panel_label, 'Units', 'normalized', ...
        'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom', ...
        'FontSize', 10, 'FontWeight', 'bold', 'Clipping', 'off');
end
