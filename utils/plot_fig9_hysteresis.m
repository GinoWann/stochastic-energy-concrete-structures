clear; clc; close all;

% ES-style Fig. 9 for Bousias et al. biaxial RC column examples.
% Left column: S1; right column: S9.
% Rows: force path, x-direction hysteresis, y-direction hysteresis.
%
% Simulation mapping:
%   U(:,3) = x-direction displacement
%   U(:,2) = y-direction displacement
%   Applied force = -(rec1 + rec6) / 1000 [kN]

base_dir = fileparts(fileparts(mfilename('fullpath')));
res_dir  = fullfile(base_dir, 'results');
exp_dir  = fullfile(base_dir, 'exp');
fig_dir  = fullfile(base_dir, 'figures');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

set(groot, 'defaultFigureColor',    'w');
set(groot, 'defaultAxesFontName',   'Arial');
set(groot, 'defaultTextFontName',   'Arial');
set(groot, 'defaultLegendFontName', 'Arial');
set(groot, 'defaultAxesFontSize',   8);
set(groot, 'defaultTextFontSize',   8);

make_fig9(res_dir, exp_dir, fig_dir);
fprintf('Done.\n');

%% ------------------------------------------------------------------------
function make_fig9(res_dir, exp_dir, fig_dir)
    c_exp  = [0.00 0.00 0.00];
    c_sim  = [0.00 0.36 0.68];
    lw_exp = 1.05;
    lw_sim = 0.85;

    S1 = load_case_data(res_dir, exp_dir, 'S1');
    S9 = load_case_data(res_dir, exp_dir, 'S9');

    fig = figure('Units', 'centimeters', 'Position', [2, 2, 13.0, 17.0]);
    tl = tiledlayout(fig, 3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    % Row 1: force paths
    ax1 = nexttile(tl, 1); hold(ax1, 'on');
    [h_exp, h_sim] = plot_pair(ax1, S1.exp_fp(:, 1), S1.exp_fp(:, 2), S1.Fx, S1.Fy, c_exp, c_sim, lw_exp, lw_sim);
    format_axis(ax1, [-80 80], [-80 80], -80:40:80, -80:40:80, '(a)');
    axis(ax1, 'square');
    xlabel(ax1, 'Force F_x (kN)', 'FontSize', 8);
    ylabel(ax1, 'Force F_y (kN)', 'FontSize', 8);
    title(ax1, 'S1', 'FontSize', 8, 'FontWeight', 'normal');
    add_legend(ax1, [h_exp, h_sim]);

    ax2 = nexttile(tl, 2); hold(ax2, 'on');
    plot_pair(ax2, S9.exp_fp(:, 1), S9.exp_fp(:, 2), S9.Fx, S9.Fy, c_exp, c_sim, lw_exp, lw_sim);
    format_axis(ax2, [-80 80], [-80 80], -80:40:80, -80:40:80, '(d)');
    axis(ax2, 'square');
    xlabel(ax2, 'Force F_x (kN)', 'FontSize', 8);
    ylabel(ax2, 'Force F_y (kN)', 'FontSize', 8);
    title(ax2, 'S9', 'FontSize', 8, 'FontWeight', 'normal');

    % Row 2: x-direction force-displacement responses
    ax3 = nexttile(tl, 3); hold(ax3, 'on');
    plot_pair(ax3, S1.exp_x(:, 1), S1.exp_x(:, 2), S1.ux, S1.Fx, c_exp, c_sim, lw_exp, lw_sim);
    format_axis(ax3, [-100 100], [-80 80], -100:50:100, -80:40:80, '(b)');
    xlabel(ax3, 'Displacement u_x (mm)', 'FontSize', 8);
    ylabel(ax3, 'Force F_x (kN)', 'FontSize', 8);

    ax4 = nexttile(tl, 4); hold(ax4, 'on');
    plot_pair(ax4, S9.exp_x(:, 1), S9.exp_x(:, 2), S9.ux, S9.Fx, c_exp, c_sim, lw_exp, lw_sim);
    format_axis(ax4, [-120 120], [-80 80], -120:60:120, -80:40:80, '(e)');
    xlabel(ax4, 'Displacement u_x (mm)', 'FontSize', 8);
    ylabel(ax4, 'Force F_x (kN)', 'FontSize', 8);

    % Row 3: y-direction force-displacement responses
    ax5 = nexttile(tl, 5); hold(ax5, 'on');
    plot_pair(ax5, S1.exp_y(:, 1), S1.exp_y(:, 2), S1.uy, S1.Fy, c_exp, c_sim, lw_exp, lw_sim);
    format_axis(ax5, [-100 100], [-80 80], -100:50:100, -80:40:80, '(c)');
    xlabel(ax5, 'Displacement u_y (mm)', 'FontSize', 8);
    ylabel(ax5, 'Force F_y (kN)', 'FontSize', 8);

    ax6 = nexttile(tl, 6); hold(ax6, 'on');
    plot_pair(ax6, S9.exp_y(:, 1), S9.exp_y(:, 2), S9.uy, S9.Fy, c_exp, c_sim, lw_exp, lw_sim);
    format_axis(ax6, [-120 120], [-80 80], -120:60:120, -80:40:80, '(f)');
    xlabel(ax6, 'Displacement u_y (mm)', 'FontSize', 8);
    ylabel(ax6, 'Force F_y (kN)', 'FontSize', 8);

    out_pdf = fullfile(fig_dir, 'Fig. 9. RC column biaxial hysteresis.pdf');
    out_png = fullfile(fig_dir, 'Fig. 9. RC column biaxial hysteresis.png');
    exportgraphics(fig, out_pdf, 'ContentType', 'vector');
    exportgraphics(fig, out_png, 'Resolution', 600);
    fprintf('Saved:\n  %s\n  %s\n', out_pdf, out_png);
end

%% ------------------------------------------------------------------------
function S = load_case_data(res_dir, exp_dir, case_id)
    U = load(fullfile(res_dir, sprintf('Stathis_U_slip_%s.txt', case_id)));
    rec1 = load(fullfile(res_dir, sprintf('rec1_baseR_slip_%s.txt', case_id)));
    rec6 = load(fullfile(res_dir, sprintf('rec6_baseR_slip_%s.txt', case_id)));

    force = rec1 + rec6;
    S.ux = U(:, 3);
    S.uy = U(:, 2);
    S.Fx = -force(:, 3) * 0.001;
    S.Fy = -force(:, 2) * 0.001;

    S.exp_x  = load(fullfile(exp_dir, sprintf('%s_exp_x_hysteresis.txt', case_id)));
    S.exp_y  = load(fullfile(exp_dir, sprintf('%s_exp_y_hysteresis.txt', case_id)));
    S.exp_fp = load(fullfile(exp_dir, sprintf('%s_exp_force_path.txt', case_id)));
end

function [h_exp, h_sim] = plot_pair(ax, x_exp, y_exp, x_sim, y_sim, c_exp, c_sim, lw_exp, lw_sim)
    h_exp = plot(ax, x_exp, y_exp, '-',  'Color', c_exp, 'LineWidth', lw_exp);
    h_sim = plot(ax, x_sim, y_sim, '--', 'Color', c_sim, 'LineWidth', lw_sim);
end

function add_legend(ax, handles)
    lgd = legend(ax, handles, {'Experiment', 'Simulation'}, ...
        'Location', 'southwest', 'Orientation', 'vertical', ...
        'Box', 'off', 'FontSize', 7);
    lgd.ItemTokenSize = [8, 5];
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
    pbaspect(ax, [1 1 1]);
    xtickangle(ax, 0);
    yline(ax, 0, '-', 'Color', [0.25 0.25 0.25], ...
        'LineWidth', 0.45, 'HandleVisibility', 'off');
    xline(ax, 0, '-', 'Color', [0.25 0.25 0.25], ...
        'LineWidth', 0.45, 'HandleVisibility', 'off');
    text(ax, -0.26, 1.02, panel_label, 'Units', 'normalized', ...
        'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom', ...
        'FontSize', 10, 'FontWeight', 'bold', 'Clipping', 'off');
end
