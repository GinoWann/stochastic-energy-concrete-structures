clear; clc; close all;

% ES-style Fig. 11: 3D RC T-girder bridge load-displacement responses.
% The experimental load is reported in ton/jack and converted to kN/jack.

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

make_fig11(res_dir, exp_dir, fig_dir);
fprintf('Done.\n');

%% ------------------------------------------------------------------------
function make_fig11(res_dir, exp_dir, fig_dir)
    ton_to_kN = 9.8;
    c_exp  = [0.00 0.00 0.00];
    c_sim  = [0.00 0.36 0.68];
    lw_exp = 1.05;
    lw_sim = 0.85;

    girder_labels = {'G1', 'G3', 'G2', 'G4'};
    node_ids = [406, 6, 206, 306];
    panel_labels = {'(a)', '(c)', '(b)', '(d)'};

    load_hist = clean_rows(readmatrix(fullfile(res_dir, '3D_Applied_Loads_History_KRa.txt')));
    sim_load = load_hist(:, 2);

    fig = figure('Units', 'centimeters', 'Position', [2, 2, 18.0, 12.0]);
    tl = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'loose');

    for i = 1:numel(node_ids)
        ax = nexttile(tl, i); hold(ax, 'on');
        node_id = node_ids(i);

        sim_u = clean_rows(readmatrix(fullfile(res_dir, sprintf('3D_Girder_KRa_U_%d.txt', node_id))));
        exp_data = clean_rows(readmatrix(fullfile(exp_dir, sprintf('3D_T_girder_%d_exp.txt', node_id))));

        n_sim = min(numel(sim_load), size(sim_u, 1));
        sim_defl = abs(sim_u(1:n_sim, 2));
        sim_force = sim_load(1:n_sim);

        exp_defl = exp_data(:, 1);
        exp_force = exp_data(:, 2) * ton_to_kN;

        h_exp = plot(ax, exp_defl, exp_force, '-', ...
            'Color', c_exp, 'LineWidth', lw_exp);
        h_sim = plot(ax, sim_defl, sim_force, '--', ...
            'Color', c_sim, 'LineWidth', lw_sim);

        format_axis(ax, [0 40], [0 1050], 0:10:40, 0:250:1000, panel_labels{i});
        xlabel(ax, 'Deflection (mm)', 'FontSize', 9);
        ylabel(ax, 'Load per jack (kN)', 'FontSize', 9);
        title(ax, girder_labels{i}, 'FontSize', 9, 'FontWeight', 'normal');
        add_bridge_inset(fig, ax, girder_labels{i});

        if i == 1
            add_legend(ax, [h_exp, h_sim]);
        end
    end

    out_pdf = fullfile(fig_dir, 'Fig. 11. 3D RC T-girder bridge load-displacement responses.pdf');
    out_png = fullfile(fig_dir, 'Fig. 11. 3D RC T-girder bridge load-displacement responses.png');
    exportgraphics(fig, out_pdf, 'ContentType', 'vector');
    exportgraphics(fig, out_png, 'Resolution', 600);
    fprintf('Saved:\n  %s\n  %s\n', out_pdf, out_png);
end

%% ------------------------------------------------------------------------
function data = clean_rows(data)
    data = data(all(~isnan(data), 2), :);
end

function add_legend(ax, handles)
    lgd = legend(ax, handles, {'Experiment', 'Simulation'}, ...
        'Location', 'northwest', 'Orientation', 'vertical', ...
        'Box', 'off', 'FontSize', 7);
    lgd.ItemTokenSize = [12, 6];
end

function add_bridge_inset(fig, ax, girder_label)
    drawnow;
    old_units = ax.Units;
    ax.Units = 'normalized';
    pos = ax.Position;
    ax.Units = old_units;

    inset_pos = [pos(1) + 0.390 * pos(3), ...
                 pos(2) + 0.050 * pos(4), ...
                 0.575 * pos(3), ...
                 0.345 * pos(4)];
    iax = axes(fig, 'Position', inset_pos); %#ok<LAXES>
    hold(iax, 'on');
    iax.Visible = 'off';
    axis(iax, 'equal');

    edge_col = [0.12 0.12 0.12];
    deck_half_width = 3250;  % mm, total bridge width = 6500 mm
    flange_thick = 260;      % mm
    web_height = 630;        % mm, excluding the flange/deck thickness
    web_width = 350;         % mm
    deck_bot = web_height;
    deck_top = web_height + flange_thick;
    web_half = web_width / 2;
    girder_z = containers.Map({'G1', 'G2', 'G3', 'G4'}, {-2400, -800, 800, 2400});

    centers = [-2400, -800, 800, 2400];
    px = [-deck_half_width,  deck_half_width,  deck_half_width];
    py = [ deck_top,        deck_top,        deck_bot];
    for k = numel(centers):-1:1
        zc = centers(k);
        px = [px, zc + web_half, zc + web_half, zc - web_half, zc - web_half]; %#ok<AGROW>
        py = [py, deck_bot,      0,             0,             deck_bot];      %#ok<AGROW>
    end
    px = [px, -deck_half_width, -deck_half_width];
    py = [py, deck_bot,          deck_top];
    patch(iax, px, py, 'w', 'EdgeColor', edge_col, 'LineWidth', 0.70);

    load_z = [-2400, -800];  % loads applied above G1 and G2
    for k = 1:numel(load_z)
        quiver(iax, load_z(k), 1420, 0, -500, 0, ...
            'Color', edge_col, 'LineWidth', 1.30, ...
            'MaxHeadSize', 7.50, 'HandleVisibility', 'off');
    end

    if isKey(girder_z, girder_label)
        dot_z = girder_z(girder_label);
    else
        dot_z = 2400;
    end
    plot(iax, dot_z, 0, 'o', ...
        'Color', [0.75 0.00 0.00], 'MarkerFaceColor', [0.90 0.00 0.00], ...
        'MarkerSize', 4.0, 'LineWidth', 0.55);

    xlim(iax, [-3350, 3350]);
    ylim(iax, [-90, 1470]);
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
    text(ax, -0.12, 1.02, panel_label, 'Units', 'normalized', ...
        'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom', ...
        'FontSize', 10, 'FontWeight', 'bold', 'Clipping', 'off');
end
