clear; clc; close all;

% Fig. 3: section subdomains and Gauss-Lobatto integration points.
% Except for the rectangular section, the subdomain layouts follow the
% section discretizations used in the numerical examples.

base_dir = fileparts(fileparts(mfilename('fullpath')));
fig_dir  = fullfile(base_dir, 'figures');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

fig = figure('Color', 'w', 'Units', 'centimeters', ...
             'Position', [2, 2, 18.0, 5.8]);

sty.edge   = [0.05, 0.05, 0.05];
sty.mesh   = [0.62, 0.62, 0.62];
sty.gp     = [0.00, 0.25, 0.85];
sty.rebar  = [0.00, 0.00, 0.00];
sty.pcfill = [0.60, 0.60, 0.60];

ax_pos = [
    0.035, 0.185, 0.205, 0.760;
    0.275, 0.185, 0.135, 0.760;
    0.445, 0.185, 0.205, 0.760;
    0.690, 0.185, 0.285, 0.760
];

%% (a) Circular RC section
ax = axes(fig, 'Position', ax_pos(1, :)); hold(ax, 'on');
R = 305.0; r_core = 290.0; r_small = 5.0;
d_radial = 6; d_circular = 8;
draw_circular_lobatto_section(ax, R, r_core, r_small, d_radial, d_circular, sty);

n_bar = 22;
r_bar = R - 19.0 - 6.0 - 16.0/2.0;
th_bar = linspace(0, 2*pi, n_bar + 1); th_bar(end) = [];
draw_rebars(ax, r_bar*cos(th_bar), r_bar*sin(th_bar), 200.0*ones(1, n_bar), sty);
format_section_axis(ax, [-345 345], [-345 345], '(a)');

%% (b) Rectangular PC section, schematic subdomain layout
ax = axes(fig, 'Position', ax_pos(2, :)); hold(ax, 'on');
b = 150.0; h = 280.0;
draw_rect_lobatto_section(ax, -h/2, h/2, -b/2, b/2, 8, 3, sty);
draw_pc_tendons(ax, 0, -280.0/2 + 93.0, pi/4*15.0^2, sty);
format_section_axis(ax, [-98 98], [-168 168], '(b)');

%% (c) PC I-girder section
ax = axes(fig, 'Position', ax_pos(3, :)); hold(ax, 'on');
draw_i_girder_lobatto_section(ax, sty);
plot_i_girder_tendons(ax, sty);
format_section_axis(ax, [-345 345], [-430 540], '(c)');

%% (d) RC T-girder section
ax = axes(fig, 'Position', ax_pos(4, :)); hold(ax, 'on');
draw_t_girder_lobatto_section(ax, sty);
plot_t_girder_bars(ax, sty);
format_section_axis(ax, [-1035 1035], [-720 385], '(d)');

%% In-figure legend
legend_ax = axes(fig, 'Position', [0.285, 0.025, 0.43, 0.095], 'Visible', 'off');
hold(legend_ax, 'on');
h_gp = plot(legend_ax, nan, nan, 'x', 'Color', sty.gp, ...
            'MarkerSize', 4.0, 'LineWidth', 0.75);
h_rb = scatter(legend_ax, nan, nan, 24, 'o', ...
               'MarkerEdgeColor', sty.rebar, 'MarkerFaceColor', 'w', ...
               'LineWidth', 0.75);
h_pc = scatter(legend_ax, nan, nan, 28, 'o', ...
               'MarkerEdgeColor', sty.rebar, 'MarkerFaceColor', sty.pcfill, ...
               'LineWidth', 0.75);
legend(legend_ax, [h_gp h_rb h_pc], ...
       {'Gauss-Lobatto point', 'Reinforcing bar', 'Prestressing tendon'}, ...
       'Orientation', 'horizontal', 'Box', 'off', ...
       'FontName', 'Times New Roman', 'FontSize', 8);

apply_es_style(fig);

out_pdf = fullfile(fig_dir, 'Fig. 3. Section discretization and material components.pdf');
out_png = fullfile(fig_dir, 'Fig. 3. Section discretization and material components.png');
print(fig, out_pdf, '-dpdf', '-painters');
print(fig, out_png, '-dpng', '-r600');
fprintf('Figure saved:\n  %s\n  %s\n', out_pdf, out_png);

%% Local functions
function draw_circular_lobatto_section(ax, R, r_core, r_small, nr, nt, sty)
    th_plot = linspace(0, 2*pi, 420);
    th_edges = linspace(0, 2*pi, nt + 1);
    r_edges = linspace(r_small, r_core, nr + 1);

    % Section boundaries and subdomain lines.
    plot(ax, R*cos(th_plot), R*sin(th_plot), '-', 'Color', sty.edge, 'LineWidth', 0.80);
    plot(ax, r_core*cos(th_plot), r_core*sin(th_plot), '-', 'Color', sty.edge, 'LineWidth', 0.70);
    for r = r_edges
        plot(ax, r*cos(th_plot), r*sin(th_plot), '-', 'Color', sty.mesh, 'LineWidth', 0.42);
    end
    for th = th_edges
        plot(ax, [r_small*cos(th), R*cos(th)], [r_small*sin(th), R*sin(th)], '-', ...
             'Color', sty.mesh, 'LineWidth', 0.42);
    end

    % Actual Lobatto-like nodes used in the circular section generator.
    th_nodes = zeros(1, 2*nt);
    for j = 1:nt
        th_nodes(2*j - 1) = th_edges(j);
        th_nodes(2*j)     = 0.5 * (th_edges(j) + th_edges(j+1));
    end
    r_nodes = zeros(1, 2*nr + 1);
    for i = 1:nr
        r_nodes(2*i - 1) = r_edges(i);
        r_nodes(2*i)     = 0.5 * (r_edges(i) + r_edges(i+1));
    end
    r_nodes(end) = r_edges(end);
    r_cover = [r_core, 0.5*(r_core + R), R];

    [THc, Rc] = meshgrid(th_nodes, r_nodes);
    [THv, Rv] = meshgrid(th_nodes, r_cover);
    z = [0; Rc(:).*cos(THc(:)); Rv(:).*cos(THv(:))];
    y = [0; Rc(:).*sin(THc(:)); Rv(:).*sin(THv(:))];
    plot_lobatto_points(ax, z, y, sty);
end

function draw_rect_lobatto_section(ax, y_lo, y_hi, z_lo, z_hi, ny, nz, sty)
    poly = [z_lo y_lo; z_hi y_lo; z_hi y_hi; z_lo y_hi];
    draw_quad_lobatto_patch(ax, poly, ny, nz, sty);
end

function draw_i_girder_lobatto_section(ax, sty)
    patches = {
        [-170 404;  170 404;  170 504; -170 504], 3, 2;
        [ -80 354;   80 354;  170 404; -170 404], 2, 2;
        [ -80 -226;  80 -226;  80 354;  -80 354], 8, 2;
        [-290 -306; 290 -306;  80 -226; -80 -226], 2, 2;
        [-290 -396; 290 -396; 290 -306; -290 -306], 3, 2
    };
    for i = 1:size(patches, 1)
        draw_quad_lobatto_patch(ax, patches{i,1}, patches{i,2}, patches{i,3}, sty);
    end
end

function draw_t_girder_lobatto_section(ax, sty)
    patches = {
        [-900   90; -225   90; -225  340; -900  340], 3, 1;
        [ 225   90;  975   90;  975  340;  225  340], 3, 1;
        [-225 -660; -185 -660; -185  340; -225  340], 6, 1;
        [ 185 -660;  225 -660;  225  340;  185  340], 6, 1;
        [-185  130;  185  130;  185  340; -185  340], 2, 1;
        [-185 -660;  185 -660;  185 -612; -185 -612], 1, 1;
        [-185 -612;  185 -612;  185  130; -185  130], 6, 1
    };
    for i = 1:size(patches, 1)
        draw_quad_lobatto_patch(ax, patches{i,1}, patches{i,2}, patches{i,3}, sty);
    end
end

function draw_quad_lobatto_patch(ax, poly, ny, nz, sty)
    s_edges = linspace(-1, 1, nz + 1);
    t_edges = linspace(-1, 1, ny + 1);
    fine = linspace(-1, 1, 60);

    for s = s_edges
        [x, y] = map_quad(poly, s*ones(size(fine)), fine);
        plot(ax, x, y, '-', 'Color', sty.mesh, 'LineWidth', 0.42);
    end
    for t = t_edges
        [x, y] = map_quad(poly, fine, t*ones(size(fine)));
        plot(ax, x, y, '-', 'Color', sty.mesh, 'LineWidth', 0.42);
    end
    plot(ax, [poly(:,1); poly(1,1)], [poly(:,2); poly(1,2)], '-', ...
         'Color', sty.edge, 'LineWidth', 0.80);

    nodes = lobatto_nodes(ny, nz);
    [x, y] = map_quad(poly, nodes(:,1), nodes(:,2));
    plot_lobatto_points(ax, x, y, sty);
end

function nodes = lobatto_nodes(ny, nz)
    s_edges = linspace(-1, 1, nz + 1);
    t_edges = linspace(-1, 1, ny + 1);
    nodes = [];
    for iz = 1:nz
        ss = [s_edges(iz), 0.5*(s_edges(iz) + s_edges(iz+1)), s_edges(iz+1)];
        for iy = 1:ny
            tt = [t_edges(iy), 0.5*(t_edges(iy) + t_edges(iy+1)), t_edges(iy+1)];
            [SS, TT] = meshgrid(ss, tt);
            nodes = [nodes; SS(:), TT(:)]; %#ok<AGROW>
        end
    end
    nodes = unique(round(nodes, 10), 'rows', 'stable');
end

function [x, y] = map_quad(poly, s, t)
    n1 = 0.25*(1 - s).*(1 - t);
    n2 = 0.25*(1 + s).*(1 - t);
    n3 = 0.25*(1 + s).*(1 + t);
    n4 = 0.25*(1 - s).*(1 + t);
    x = n1*poly(1,1) + n2*poly(2,1) + n3*poly(3,1) + n4*poly(4,1);
    y = n1*poly(1,2) + n2*poly(2,2) + n3*poly(3,2) + n4*poly(4,2);
end

function plot_lobatto_points(ax, x, y, sty)
    pts = unique(round([x(:), y(:)], 6), 'rows', 'stable');
    plot(ax, pts(:,1), pts(:,2), 'x', 'Color', sty.gp, ...
         'MarkerSize', 2.15, 'LineWidth', 0.50);
end

function draw_rebars(ax, x, y, area, sty)
    draw_area_circles(ax, x, y, area, 'w', sty.rebar, 0.72);
end

function draw_pc_tendons(ax, x, y, area, sty)
    draw_area_circles(ax, x, y, area, sty.pcfill, sty.rebar, 0.72);
end

function draw_area_circles(ax, x, y, area, face_color, edge_color, line_width)
    x = x(:);
    y = y(:);
    area = area(:);
    if numel(area) == 1
        area = repmat(area, size(x));
    end
    th = linspace(0, 2*pi, 80);
    for i = 1:numel(x)
        r = sqrt(area(i) / pi);
        patch(ax, x(i) + r*cos(th), y(i) + r*sin(th), face_color, ...
              'EdgeColor', edge_color, 'LineWidth', line_width);
    end
end

function plot_i_girder_tendons(ax, sty)
    y = [-356 -356 -356 -356 -356 -356 -356 -356 -356, ...
         -316 -316 -316 -316 -316 -316 -316 -316, ...
          464  464  464];
    z = [   0   60  -60  120 -120  180 -180  240 -240, ...
           60  -60  120 -120  180 -180  240 -240, ...
            0   80  -80];
    area = 99.0 * ones(size(z));
    draw_pc_tendons(ax, z, y, area, sty);
end

function plot_t_girder_bars(ax, sty)
    z = [-810 -630 -450 -270  -90  810  630  450  270   90, ...
          -70   70 -165  165  -70   70 -163  163];
    y = [ 130  130  130  130  130  130  130  130  130  130, ...
          260  260 -510 -510 -590 -590 -590 -590];
    area = [78.5*ones(1,10), 490.6*ones(1,4), 706.5*ones(1,4)];
    draw_rebars(ax, z, y, area, sty);
end

function format_section_axis(ax, xlim_val, ylim_val, label_text)
    axis(ax, 'equal');
    xlim(ax, xlim_val);
    ylim(ax, ylim_val);
    ax.XTick = [];
    ax.YTick = [];
    ax.Visible = 'off';
    text(ax, -0.055, 1.045, label_text, ...
         'Units', 'normalized', 'Clipping', 'off', ...
         'FontName', 'Times New Roman', 'FontSize', 8, ...
         'FontWeight', 'normal', 'HorizontalAlignment', 'left', ...
         'VerticalAlignment', 'top');
end

function apply_es_style(fig)
    set(findall(fig, '-property', 'FontName'), 'FontName', 'Times New Roman');
    set(findall(fig, '-property', 'FontSize'), 'FontSize', 8);
end
