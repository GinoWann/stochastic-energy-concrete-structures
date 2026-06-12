clear; clc; close all;

% ES-style Fig. 10: 2D girder load-displacement responses.
% (a) PC I-girder; (b) RC T-girder bridge.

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

make_fig10(res_dir, exp_dir, fig_dir);
fprintf('Done.\n');

%% ------------------------------------------------------------------------
function make_fig10(res_dir, exp_dir, fig_dir)
    c_exp  = [0.00 0.00 0.00];
    c_sim  = [0.00 0.36 0.68];
    lw_exp = 1.05;
    lw_sim = 0.85;

    fig = figure('Units', 'centimeters', 'Position', [2, 2, 18.0, 6.5]);
    tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'loose');

    % (a) PC I-girder
    ax1 = nexttile(tl, 1); hold(ax1, 'on');
    exp_I = load(fullfile(exp_dir, 'I_girder_2d_exp.txt'));
    sim_I = load(fullfile(res_dir, 'pc_I_girder_force_disp.txt'));

    h_exp_I = plot(ax1, exp_I(:, 1), exp_I(:, 2), '-', ...
        'Color', c_exp, 'LineWidth', lw_exp);
    h_sim_I = plot(ax1, sim_I(:, 1), sim_I(:, 2) / 2, '--', ...
        'Color', c_sim, 'LineWidth', lw_sim);

    format_axis(ax1, [0 160], [0 70], 0:40:160, 0:10:70, '(a)');
    xlabel(ax1, 'Midspan deflection (mm)', 'FontSize', 9);
    ylabel(ax1, 'Load (kN)', 'FontSize', 9);
    add_legend(ax1, [h_exp_I, h_sim_I]);
    add_section_inset(fig, ax1, 'I');

    % (b) 2D RC T-girder bridge
    ax2 = nexttile(tl, 2); hold(ax2, 'on');
    exp_T = load(fullfile(exp_dir, 'T_girder_2d_exp.txt'));
    sim_T = readmatrix(fullfile(res_dir, 'rc_T_girder_song2002_force_disp.txt'));

    exp_disp_T  = exp_T(:, 1);
    exp_force_T = exp_T(:, 2) * 9.8 - 57;
    sim_disp_T  = -sim_T(:, 1);
    sim_force_T = -sim_T(:, 2);

    h_exp_T = plot(ax2, exp_disp_T, exp_force_T, '-', ...
        'Color', c_exp, 'LineWidth', lw_exp);
    h_sim_T = plot(ax2, sim_disp_T, sim_force_T, '--', ...
        'Color', c_sim, 'LineWidth', lw_sim);

    y_max = ceil(max([exp_force_T; sim_force_T]) / 100) * 100;
    format_axis(ax2, [0 60], [0 y_max], 0:10:60, 0:200:y_max, '(b)');
    xlabel(ax2, 'Midspan deflection (mm)', 'FontSize', 9);
    ylabel(ax2, 'Load (kN)', 'FontSize', 9);
    add_section_inset(fig, ax2, 'T');

    out_pdf = fullfile(fig_dir, 'Fig. 10. Two-dimensional girder load-displacement responses.pdf');
    out_png = fullfile(fig_dir, 'Fig. 10. Two-dimensional girder load-displacement responses.png');
    exportgraphics(fig, out_pdf, 'ContentType', 'vector');
    exportgraphics(fig, out_png, 'Resolution', 600);
    fprintf('Saved:\n  %s\n  %s\n', out_pdf, out_png);
end

%% ------------------------------------------------------------------------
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

function add_legend(ax, handles)
    lgd = legend(ax, handles, {'Experiment', 'Simulation'}, ...
        'Location', 'northwest', 'Orientation', 'vertical', ...
        'Box', 'off', 'FontSize', 7);
    lgd.ItemTokenSize = [12, 6];
end

function add_section_inset(fig, ax, section_type)
    drawnow;
    old_units = ax.Units;
    ax.Units = 'normalized';
    pos = ax.Position;
    ax.Units = old_units;

    if strcmpi(section_type, 'T')
        inset_pos = [pos(1) + 0.600 * pos(3), ...
                     pos(2) + 0.055 * pos(4), ...
                     0.365 * pos(3), ...
                     0.385 * pos(4)];
    else
        inset_pos = [pos(1) + 0.660 * pos(3), ...
                     pos(2) + 0.120 * pos(4), ...
                     0.245 * pos(3), ...
                     0.300 * pos(4)];
    end
    iax = axes(fig, 'Position', inset_pos); %#ok<LAXES>
    hold(iax, 'on');
    iax.Visible = 'off';
    axis(iax, 'equal');

    edge_col = [0.08 0.08 0.08];
    steel_col = [0.02 0.02 0.02];
    pc_fill = [0.62 0.62 0.62];

    if strcmpi(section_type, 'I')
        poly = [-170 504; 170 504; 170 404; 80 354; 80 -226; ...
                 290 -306; 290 -396; -290 -396; -290 -306; ...
                -80 -226; -80 354; -170 404];
        patch(iax, poly(:,1), poly(:,2), 'w', ...
            'EdgeColor', edge_col, 'LineWidth', 0.75);
        z = [   0   60  -60  120 -120  180 -180  240 -240, ...
               60  -60  120 -120  180 -180  240 -240, ...
                0   80  -80];
        y = [-356 -356 -356 -356 -356 -356 -356 -356 -356, ...
             -316 -316 -316 -316 -316 -316 -316 -316, ...
              464  464  464];
        draw_inset_circles(iax, z, y, 99.0 * ones(size(z)), pc_fill, steel_col, 0.45);
        xlim(iax, [-330 330]);
        ylim(iax, [-440 540]);
    else
        poly = [-900 340; 975 340; 975 90; 225 90; ...
                 225 -660; -225 -660; -225 90; -900 90];
        patch(iax, poly(:,1), poly(:,2), 'w', ...
            'EdgeColor', edge_col, 'LineWidth', 0.75);
        z = [-810 -630 -450 -270  -90  810  630  450  270   90, ...
              -70   70 -165  165  -70   70 -163  163];
        y = [ 130  130  130  130  130  130  130  130  130  130, ...
              260  260 -510 -510 -590 -590 -590 -590];
        area = [78.5*ones(1,10), 490.6*ones(1,4), 706.5*ones(1,4)];
        draw_inset_circles(iax, z, y, area, 'w', steel_col, 0.45);
        xlim(iax, [-1035 1035]);
        ylim(iax, [-720 385]);
    end
end

function draw_inset_circles(ax, x, y, area, face_color, edge_color, line_width)
    x = x(:);
    y = y(:);
    area = area(:);
    if numel(area) == 1
        area = repmat(area, size(x));
    end
    th = linspace(0, 2*pi, 48);
    for i = 1:numel(x)
        r = sqrt(area(i) / pi);
        patch(ax, x(i) + r*cos(th), y(i) + r*sin(th), face_color, ...
            'EdgeColor', edge_color, 'LineWidth', line_width);
    end
end
