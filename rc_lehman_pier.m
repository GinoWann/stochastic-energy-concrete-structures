clc
clearvars
close all

% Add utils subfolder (helper functions and data files)
script_dir = fileparts(mfilename('fullpath'));
addpath(fullfile(script_dir, 'utils'));

% ----------------- materials ---------------------------------------------

% Load fiber parameters for cover concrete
mat_cover = load(fullfile(script_dir, 'utils', 'fiber_params_lehman_cover.mat'));
n                 = double(mat_cover.n);
strain0_pos_cover = mat_cover.strain0_pos(:);
strain0_neg_cover = mat_cover.strain0_neg(:);
alpha_pos_cover   = mat_cover.alpha_pos(:);
alpha_neg_cover   = mat_cover.alpha_neg(:);
W_total_pos_cover = mat_cover.W_total_pos_base(:);
W_total_neg_cover = mat_cover.W_total_neg_base(:);
f_peak_pos_cover  = mat_cover.f_peak_pos_base(:);
strain_peak_pos_cover = mat_cover.strain_peak_pos(:);

% Load fiber parameters for core concrete
mat_core = load(fullfile(script_dir, 'utils', 'fiber_params_lehman_core.mat'));
strain0_pos_core = mat_core.strain0_pos(:);
strain0_neg_core = mat_core.strain0_neg(:);
alpha_pos_core   = mat_core.alpha_pos(:);
alpha_neg_core   = mat_core.alpha_neg(:);
W_total_pos_core = mat_core.W_total_pos_base(:);
W_total_neg_core = mat_core.W_total_neg_base(:);
f_peak_pos_core  = mat_core.f_peak_pos_base(:);
strain_peak_pos_core = mat_core.strain_peak_pos(:);

% Core concrete elastic modulus and per-fiber modulus (read from mat)
Ec = double(mat_core.Ec0_base);
E0 = Ec / n;

f_thre_max_core = E0 * strain0_pos_core;
f_thre_min_core = E0 * strain0_neg_core;

% Cover concrete elastic modulus and per-fiber modulus (read from mat)
Ec_cover = double(mat_cover.Ec0_base);
E0_cover = Ec_cover / n;

f_thre_max_cover = E0_cover * strain0_pos_cover;
f_thre_min_cover = E0_cover * strain0_neg_cover;
% -------------------------------------------------------------------------



% ----------------- cross-sections ----------------------------------------

% Define the dimensions
h_column = 4877;     %unit:mm
rhos_column = 305;     %unit:mm
cover = 19;  %unit:mm
R_spiral_steel = 6;  %unit:mm
d_spiral_steel = 32;   %unit:mm
r_con_cor = 290;  % match Python fem_cuda.py setting (cover_con = 15mm)
cover_con = rhos_column - r_con_cor;
A = pi*rhos_column^2;
I = pi*rhos_column^4/4;

% divide the section — pure 3-point Gauss-Lobatto quadrature for both regions
% Inner core:  r in [rhos_small_cir, r_con_cor],  (2*d_radial+1)x(2*d_circular) = 13x16 = 208 unique GPs
% Cover:       r in [r_con_cor,      rhos_column], 3x(2*d_circular)              =  3x16 =  48 unique GPs
% Core/cover boundary NOT shared; independent GPs at r = r_con_cor.
rhos_small_cir = 5;
area_small_cir = pi*rhos_small_cir^2;
d_circular = 8;
d_radial = 6;
[gaussPos_sec, elem2gp_core, elem2gp_cover, n_arc_core, n_arc_cover] = ...
    f_generate_circular_gauss_points_lobatto(rhos_column, rhos_small_cir, cover_con, d_radial, d_circular);
gaussCon = [0 0; gaussPos_sec];
sin_theta_concrete = sin(gaussCon(:,2));
y_concrete = gaussCon(:,1) .* sin_theta_concrete;
num_core  = (2*d_radial + 1)*(2*d_circular) + 1;   % = 209 (includes center)
num_cover = 3*(2*d_circular);                        % = 48
% Area Jacobian: dr * dtheta / 4  (3x3 Lobatto weight product already included in weight_lab)
area_arc_core  = (r_con_cor - rhos_small_cir) / d_radial * 2*pi / d_circular / 4;
area_arc_cover = cover_con * 2*pi / d_circular / 4;

% properties of steel
E = 2.02e5;  % Mpa
stress0 = 497;   % Mpa  480
strain0 = stress0 / E;
b_E = 0.012;    
R0 = 20;
cR1 = 0.9;
cR2 = 0.08;
a1 = 0.039;
a2 = 1;
a3 = 0.029;
a4 = 1;
num_steel = 22;
r_steel = 16;   %unit:mm
As = 200; %area of steel, mm^2
rhos_steel = rhos_column-cover-R_spiral_steel-r_steel/2; % y coordinate of the steel in compression, mm
theta_steel = linspace(0, 2*pi, num_steel+1)';
theta_steel = theta_steel(1:end-1);
sin_theta_steel = sin(theta_steel);
y_steel = rhos_steel * sin_theta_steel;

gauss_points = num_core + num_cover + num_steel;

strain_cu = -0.1;
strain_su = 0.05;
% -------------------------------------------------------------------------



% ----------------- beam element settings ---------------------------------

% Numbers of nodes
NNODE = 6;
IDNODE = (1:NNODE)';
% Coordinates of nodes
COORD = [0 800 1800 2800 3800 h_column]';  % x-coordinates, mm

% Numbers of elements
NELE = NNODE-1;
IDELE = (1:NELE)';

%Number of Restraints
RESTRAINT = 3;
%Location of Restraints (Node, Direction)
NODE_DIR = [1 1;1 2;1 3];

%Information of DOF (Number of DOF, Positon of DOF)
IDOF = zeros(3,NNODE); %DOF of nodes
for i = 1:RESTRAINT
    IDOF(NODE_DIR(i,2),NODE_DIR(i,1)) = -1;
end
NDOF = nnz(~IDOF);  %Number of DOF
IDOF(IDOF==0) = 1:NDOF; %DOF of each nodes

n_gp_ele  = [7, 5, 5, 5, 5];
cro_start = [0, 6, 10, 14, 18];   % 0-indexed, same as Python reference

% 5-point GL (elements 2-5)
sqrt37 = sqrt(3/7);
xi_list_5 = [0, (1-sqrt37)/2, 0.5, (1+sqrt37)/2, 1.0];
w_ELE_5   = [1/10, 49/90, 32/45, 49/90, 1/10];

% 7-point GL (element 1, 0->800 mm)
sqrt15 = sqrt(15);
u1 = (105 - 14*sqrt15) / 231;
u2 = (105 + 14*sqrt15) / 231;
xi_list_7 = [0, (1-sqrt(u2))/2, (1-sqrt(u1))/2, 0.5, (1+sqrt(u1))/2, (1+sqrt(u2))/2, 1.0];
w_ELE_7   = [1/21, (124-7*sqrt15)/350, (124+7*sqrt15)/350, 256/525, ...
             (124+7*sqrt15)/350, (124-7*sqrt15)/350, 1/21];

xi_list_per = {xi_list_7, xi_list_5, xi_list_5, xi_list_5, xi_list_5};
w_ELE_per   = {w_ELE_7,   w_ELE_5,   w_ELE_5,   w_ELE_5,   w_ELE_5};

% -------------------------------------------------------------------------



% --------------------- initial stiffness matrix --------------------------

ST_STRUT = zeros(NDOF,NDOF);              %Structural stiffness matrix
ST_ELE = zeros(6*NELE,6);                 %Stiffness matrix for each element
L_ELE = zeros(NELE,1);                    %length of each element

B_ELE_list = cell(1, NELE);
for NE = 1:NELE
    N1 = NE;  % NODE i,j of element NE
    N2 = NE+1;
    L_ELE(NE) = COORD(N2) - COORD(N1);  %Length of element NE
    L_NE = L_ELE(NE);
    NCODE = zeros(6,1);      %DOF Number of element NE
    NCODE(1:3) = IDOF(1:3,N1);
    NCODE(4:6) = IDOF(1:3,N2);
    FLAG = find(NCODE>0);
    [ST_NE] = f_MKK(L_NE,A,I,Ec);
    ST_ELE((6*NE-5):6*NE,:) = ST_NE;
    ST_STRUT(NCODE(FLAG),NCODE(FLAG)) = ST_STRUT(NCODE(FLAG),NCODE(FLAG)) + ST_NE(FLAG,FLAG);
    % compatibility matrix for mixed-point GL quadrature
    xi_list = xi_list_per{NE};
    n_gp = n_gp_ele(NE);
    B_NE = zeros(2*n_gp, 6);
    for i = 1:n_gp
        xi = xi_list(i);
        B_NE(2*i-1:2*i, :) = [-1/L_NE, 0, 0, 1/L_NE, 0, 0;
                                0, (-6+12*xi)/L_NE^2, (-4+6*xi)/L_NE, ...
                                0, (6-12*xi)/L_NE^2, (6*xi-2)/L_NE];
    end
    B_ELE_list{NE} = B_NE;
end

% -------------------------------------------------------------------------

%define each concrete point
n_cro = 23;
F_prev = zeros(n,gauss_points,n_cro);
u_prev = zeros(gauss_points,n_cro);
u_pl = zeros(n,gauss_points,n_cro);
u_pl_min = zeros(n,gauss_points,n_cro);
u_pl_max = zeros(n,gauss_points,n_cro);
d_c = zeros(n,gauss_points,n_cro);
d_t = zeros(n,gauss_points,n_cro);

% x_max / x_min: core and cover use their own independent strain0 parameters
x_max = zeros(n, gauss_points, n_cro);
x_min = zeros(n, gauss_points, n_cro);
x_max(:, 1:num_core, :)                    = repmat(strain0_pos_core,  1, num_core,  n_cro);
x_max(:, num_core+1:num_core+num_cover, :) = repmat(strain0_pos_cover, 1, num_cover, n_cro);
x_min(:, 1:num_core, :)                    = repmat(strain0_neg_core,  1, num_core,  n_cro);
x_min(:, num_core+1:num_core+num_cover, :) = repmat(strain0_neg_cover, 1, num_cover, n_cro);

% f_thre: core and cover independent
f_thre_max = cat(2, repmat(f_thre_max_core,  1, num_core,              n_cro), ...
                    repmat(f_thre_max_cover, 1, num_cover + num_steel, n_cro));
f_thre_min = cat(2, repmat(f_thre_min_core,  1, num_core,              n_cro), ...
                    repmat(f_thre_min_cover, 1, num_cover + num_steel, n_cro));

% Energy capacity: core and cover independent
W_total_pos = cat(2, repmat(W_total_pos_core,  1, num_core,              n_cro), ...
                     repmat(W_total_pos_cover, 1, num_cover + num_steel, n_cro));
W_total_neg = cat(2, repmat(W_total_neg_core,  1, num_core,              n_cro), ...
                     repmat(W_total_neg_cover, 1, num_cover + num_steel, n_cro));

% Peak stress: core and cover independent
f_peak_pos = cat(2, repmat(f_peak_pos_core,  1, num_core,              n_cro), ...
                    repmat(f_peak_pos_cover, 1, num_cover + num_steel, n_cro));

% strain_peak_pos: core and cover independent
strain_peak_pos_rep = cat(2, repmat(strain_peak_pos_core,  1, num_core,              n_cro), ...
                             repmat(strain_peak_pos_cover, 1, num_cover + num_steel, n_cro));

W_dissipated_pos = zeros(n, gauss_points, n_cro);
W_dissipated_neg = zeros(n, gauss_points, n_cro);
W_friction_pos = zeros(n, gauss_points, n_cro);
W_friction_neg = zeros(n, gauss_points, n_cro);
W_plastic_pos = zeros(n, gauss_points, n_cro);
W_plastic_neg = zeros(n, gauss_points, n_cro);
energy_direction = ones(n, gauss_points, n_cro);  % Initialize to 1 (positive direction)

seta_group = [0.8 0.2 0.4 0.8 0.4 0.8 0.6];   % s_c  s_t  s_friction_pos  s_friction_neg  s_u_pl_pos  s_u_pl_neg  p_decay

k_con_prev = zeros(gauss_points, n_cro);
k_con_prev(1:num_core, :)     = Ec;
k_con_prev(num_core+1:end, :) = Ec_cover;

F_prev_trial = F_prev;
u_pl_trial = u_pl;
u_pl_max_trial = u_pl_max;
u_pl_min_trial = u_pl_min;
x_max_trial = x_max;
x_min_trial = x_min;
f_thre_max_trial = f_thre_max;
f_thre_min_trial = f_thre_min;
d_c_trial = d_c;
d_t_trial = d_t;
W_dissipated_pos_trial = W_dissipated_pos;
W_dissipated_neg_trial = W_dissipated_neg;
W_friction_pos_trial = W_friction_pos;
W_friction_neg_trial = W_friction_neg;
W_plastic_pos_trial = W_plastic_pos;
W_plastic_neg_trial = W_plastic_neg;
energy_direction_trial = energy_direction;
f_peak_pos_trial = f_peak_pos;

%define each steel point
strain_pre = zeros(num_steel,n_cro);
inc_strain_pre = zeros(num_steel,n_cro);
stress_pre = zeros(num_steel,n_cro);
strain_r = zeros(num_steel,n_cro);
stress_r = zeros(num_steel,n_cro);
strain_0 = strain0*ones(num_steel,n_cro);
stress_0 = stress0*ones(num_steel,n_cro);
R = R0*ones(num_steel,n_cro);
yield_status = zeros(num_steel,n_cro);
stiffness_pre = E*ones(num_steel,n_cro);
strain_pre_trial = strain_pre;
inc_strain_pre_trial = inc_strain_pre;
stress_pre_trial = stress_pre;
strain_r_trial = strain_r;
stress_r_trial = stress_r;
strain_0_trial = -strain_0;
stress_0_trial = -stress_0;
R_trial = R;
yield_status_trial = yield_status;
stiffness_pre_trial = stiffness_pre;



% ------------------------ pre loads ----------------------------------

N_load = 654500;  %unit:N
delta_N = N_load*h_column/Ec/A;
% 3x3 Gauss-Lobatto weights — used for both inner core and cover
weight_lab = [1/3*1/3 1/3*4/3 1/3*1/3 1/3*4/3 4/3*4/3 1/3*4/3 1/3*1/3 1/3*4/3 1/3*1/3];
weight_y_core = zeros(n_arc_core, 9);
weight_yy_core = zeros(n_arc_core, 9);
for i = 1:n_arc_core
    gauss_ids = elem2gp_core(i, :);
    weight_y_core(i, :)  = -1 * weight_lab .* y_concrete(gauss_ids)';
    weight_yy_core(i, :) = weight_lab .* y_concrete(gauss_ids)' .* y_concrete(gauss_ids)';
end
weight_y_cover = zeros(n_arc_cover, 9);
weight_yy_cover = zeros(n_arc_cover, 9);
for i = 1:n_arc_cover
    gauss_ids = elem2gp_cover(i, :);
    weight_y_cover(i, :)  = -1 * weight_lab .* y_concrete(gauss_ids)';
    weight_yy_cover(i, :) = weight_lab .* y_concrete(gauss_ids)' .* y_concrete(gauss_ids)';
end

NLOADS_STRUT = zeros(NDOF,1);            %Structural load matrix
NLOADS_STRUT(IDOF(1,NNODE)) = -N_load;

VDISP = ST_STRUT\NLOADS_STRUT;

tolerance = 1e-6;   % the iteration condition for Newton-Raphson condition
max_iterations = 1000;
iteration = 0;

while iteration < max_iterations
    iteration = iteration + 1;

    ST_STRUT = zeros(NDOF,NDOF);
    ITE_RFORCES = zeros(NDOF,1);                %Restoring force vector for iteration
    STRAIN_STRUT = zeros(gauss_points,n_cro);   %Strain at each point of the structure
    STRESS_STRUT_con = zeros(gauss_points,n_cro);   %Stress at each point of the concrete
    STRESS_STRUT_ste = zeros(num_steel,n_cro);   %Stress at each point of the steel
    TAN_STRUT_con = zeros(gauss_points,n_cro);      %Stiffness at each point of the concrete
    TAN_STRUT_ste = zeros(num_steel,n_cro);      %Stiffness at each point of the steel
    Dis_cro = zeros(n_cro*2,1);
    RFORCES_cro = zeros(n_cro*2,1);                %Restoring force for the cross-section
    Tangent_modulus_cro = zeros(n_cro*2,2);        %Stiffness matrix for the cross-section
    
    tic
    for NE = 1:NELE
        N1 = NE;                      %NODE i,j of element NE
        N2 = NE+1;
        NCODE = zeros(6,1);           %DOF Number of element NE
        NCODE(1:3) = IDOF(1:3,N1);
        NCODE(4:6) = IDOF(1:3,N2);
        FLAG = find(NCODE>0);
        DISP_NE = zeros(6,1);         %Nodal displacements of element NE
        DISP_NE(FLAG) = VDISP(NCODE(FLAG));
        n_gp = n_gp_ele(NE);
        STRAIN_ELE = B_ELE_list{NE} * DISP_NE;
        n_fill = (n_gp - 1) * 2;
        Dis_cro(2*cro_start(NE)+1 : 2*cro_start(NE)+n_fill) = STRAIN_ELE(1:n_fill);
    end
    Dis_cro(n_cro*2-1:n_cro*2) = STRAIN_ELE(end-1:end);
    toc
    tic
    for cro = 1:n_cro
        strain_00 = Dis_cro(2*cro-1);
        zeta = Dis_cro(2*cro);
        STRAIN_STRUT(:,cro) = strain_00 - [y_concrete;y_steel] * zeta;   %Strain at each point of the structure
        %concrete — core (pure Gauss-Lobatto, independent core parameters)
        for i = 1:num_core
            [STRESS_STRUT_con(i,cro),TAN_STRUT_con(i,cro),F_prev_trial(:,i,cro),d_c_trial(:,i,cro),d_t_trial(:,i,cro),u_pl_trial(:,i,cro),u_pl_max_trial(:,i,cro),u_pl_min_trial(:,i,cro),f_thre_max_trial(:,i,cro),f_thre_min_trial(:,i,cro),x_max_trial(:,i,cro),x_min_trial(:,i,cro),W_dissipated_pos_trial(:,i,cro),W_dissipated_neg_trial(:,i,cro),W_friction_pos_trial(:,i,cro),W_friction_neg_trial(:,i,cro),W_plastic_pos_trial(:,i,cro),W_plastic_neg_trial(:,i,cro),energy_direction_trial(:,i,cro),f_peak_pos_trial(:,i,cro)] = f_concrete_consititutive_model(STRAIN_STRUT(i,cro),u_prev(i,cro),F_prev(:,i,cro),k_con_prev(i,cro),E0,n,strain0_pos_core,alpha_pos_core,strain0_neg_core,alpha_neg_core,d_c(:,i,cro),d_t(:,i,cro),u_pl(:,i,cro),u_pl_max(:,i,cro),u_pl_min(:,i,cro),f_thre_max(:,i,cro),f_thre_min(:,i,cro),x_max(:,i,cro),x_min(:,i,cro),seta_group,W_total_pos(:,i,cro),W_total_neg(:,i,cro),W_dissipated_pos(:,i,cro),W_dissipated_neg(:,i,cro),W_friction_pos(:,i,cro),W_friction_neg(:,i,cro),W_plastic_pos(:,i,cro),W_plastic_neg(:,i,cro),energy_direction(:,i,cro),f_peak_pos(:,i,cro),strain_peak_pos_rep(:,i,cro));
        end
        % cover + steel-hole smear (independent cover parameters)
        for i = num_core+1:gauss_points
            [STRESS_STRUT_con(i,cro),TAN_STRUT_con(i,cro),F_prev_trial(:,i,cro),d_c_trial(:,i,cro),d_t_trial(:,i,cro),u_pl_trial(:,i,cro),u_pl_max_trial(:,i,cro),u_pl_min_trial(:,i,cro),f_thre_max_trial(:,i,cro),f_thre_min_trial(:,i,cro),x_max_trial(:,i,cro),x_min_trial(:,i,cro),W_dissipated_pos_trial(:,i,cro),W_dissipated_neg_trial(:,i,cro),W_friction_pos_trial(:,i,cro),W_friction_neg_trial(:,i,cro),W_plastic_pos_trial(:,i,cro),W_plastic_neg_trial(:,i,cro),energy_direction_trial(:,i,cro),f_peak_pos_trial(:,i,cro)] = f_concrete_consititutive_model(STRAIN_STRUT(i,cro),u_prev(i,cro),F_prev(:,i,cro),k_con_prev(i,cro),E0_cover,n,strain0_pos_cover,alpha_pos_cover,strain0_neg_cover,alpha_neg_cover,d_c(:,i,cro),d_t(:,i,cro),u_pl(:,i,cro),u_pl_max(:,i,cro),u_pl_min(:,i,cro),f_thre_max(:,i,cro),f_thre_min(:,i,cro),x_max(:,i,cro),x_min(:,i,cro),seta_group,W_total_pos(:,i,cro),W_total_neg(:,i,cro),W_dissipated_pos(:,i,cro),W_dissipated_neg(:,i,cro),W_friction_pos(:,i,cro),W_friction_neg(:,i,cro),W_plastic_pos(:,i,cro),W_plastic_neg(:,i,cro),energy_direction(:,i,cro),f_peak_pos(:,i,cro),strain_peak_pos_rep(:,i,cro));
        end
        %integer each arc section (pure Gauss-Lobatto for both regions)
        for i = 1:n_arc_core
            gauss_ids = elem2gp_core(i, :);
            RFORCES_cro(cro*2-1:cro*2) = RFORCES_cro(cro*2-1:cro*2) + area_arc_core * ([weight_lab;weight_y_core(i, :)] * (STRESS_STRUT_con(gauss_ids,cro) .* gaussCon(gauss_ids,1)));
            int_ele_tangent_modulus = [weight_lab;weight_y_core(i, :);weight_yy_core(i, :)] * (TAN_STRUT_con(gauss_ids,cro) .* gaussCon(gauss_ids,1));
            Tangent_modulus_cro(cro*2-1:cro*2,:) = Tangent_modulus_cro(cro*2-1:cro*2,:) + area_arc_core * [int_ele_tangent_modulus(1) int_ele_tangent_modulus(2);int_ele_tangent_modulus(2) int_ele_tangent_modulus(3)];
        end
        for i = 1:n_arc_cover
            gauss_ids = elem2gp_cover(i, :);
            RFORCES_cro(cro*2-1:cro*2) = RFORCES_cro(cro*2-1:cro*2) + area_arc_cover * ([weight_lab;weight_y_cover(i, :)] * (STRESS_STRUT_con(gauss_ids,cro) .* gaussCon(gauss_ids,1)));
            int_ele_tangent_modulus = [weight_lab;weight_y_cover(i, :);weight_yy_cover(i, :)] * (TAN_STRUT_con(gauss_ids,cro) .* gaussCon(gauss_ids,1));
            Tangent_modulus_cro(cro*2-1:cro*2,:) = Tangent_modulus_cro(cro*2-1:cro*2,:) + area_arc_cover * [int_ele_tangent_modulus(1) int_ele_tangent_modulus(2);int_ele_tangent_modulus(2) int_ele_tangent_modulus(3)];
        end
        RFORCES_cro(cro*2-1) = RFORCES_cro(cro*2-1) + area_small_cir * STRESS_STRUT_con(1,cro);
        Tangent_modulus_cro(cro*2-1,1) = Tangent_modulus_cro(cro*2-1,1) + area_small_cir * TAN_STRUT_con(1,cro);
        %integer each steels
        for i = 1:num_steel
            [STRESS_STRUT_ste(i,cro), TAN_STRUT_ste(i,cro), strain_pre_trial(i,cro), inc_strain_pre_trial(i,cro), stress_pre_trial(i,cro), strain_r_trial(i,cro), stress_r_trial(i,cro), strain_0_trial(i,cro), stress_0_trial(i,cro), R_trial(i,cro), yield_status_trial(i,cro), stiffness_pre_trial(i,cro)] = f_steel_model(STRAIN_STRUT(i+num_core+num_cover,cro), strain_pre(i,cro), inc_strain_pre(i,cro), stress_pre(i,cro), strain0, stress0, E, b_E, R0, cR1, cR2, a1, a2, a3, a4, strain_r(i,cro), stress_r(i,cro), strain_0(i,cro), stress_0(i,cro), R(i,cro), yield_status(i,cro), stiffness_pre(i,cro));
            RFORCES_cro(cro*2-1) = RFORCES_cro(cro*2-1) + (STRESS_STRUT_ste(i,cro)-STRESS_STRUT_con(num_core+num_cover+i,cro)) * As;
            RFORCES_cro(cro*2) = RFORCES_cro(cro*2) - y_steel(i) * (STRESS_STRUT_ste(i,cro)-STRESS_STRUT_con(num_core+num_cover+i,cro)) * As;
            Tangent_modulus_cro(cro*2-1:cro*2,:) = Tangent_modulus_cro(cro*2-1:cro*2,:) + (TAN_STRUT_ste(i,cro)-TAN_STRUT_con(num_core+num_cover+i,cro)) * As * [1 -y_steel(i);-y_steel(i) y_steel(i)^2];
        end 
    end
    toc
    tic
    for NE = 1:NELE
        N1 = NE;                      %NODE i,j of element NE
        N2 = NE+1;
        NCODE = zeros(6,1);           %DOF Number of element NE
        NCODE(1:3) = IDOF(1:3,N1);
        NCODE(4:6) = IDOF(1:3,N2);
        FLAG = find(NCODE>0);
        ST_ELE_local = zeros(6,6);
        ITE_RFORCES_ELE = zeros(6,1);
        for ic = 1:n_gp_ele(NE)
            n_cor_int = (cro_start(NE) + ic) * 2;
            ST_ELE_local = ST_ELE_local + L_ELE(NE)/2 * w_ELE_per{NE}(ic) * B_ELE_list{NE}(2*ic-1:2*ic,:)' * Tangent_modulus_cro(n_cor_int-1:n_cor_int,:) * B_ELE_list{NE}(2*ic-1:2*ic,:);
            ITE_RFORCES_ELE = ITE_RFORCES_ELE + L_ELE(NE)/2 * w_ELE_per{NE}(ic) * B_ELE_list{NE}(2*ic-1:2*ic,:)' * RFORCES_cro(n_cor_int-1:n_cor_int);
        end
        ST_STRUT(NCODE(FLAG),NCODE(FLAG)) = ST_STRUT(NCODE(FLAG),NCODE(FLAG)) + ST_ELE_local(FLAG,FLAG);
        ITE_RFORCES(NCODE(FLAG)) = ITE_RFORCES(NCODE(FLAG)) + ITE_RFORCES_ELE(FLAG);
    end
    toc

    res_f = NLOADS_STRUT - ITE_RFORCES;
    fprintf('The result is: %.8f\n', norm(res_f))
    if norm(res_f) < tolerance 
        break
    end

    ST_STRUT_f = ST_STRUT;
    delta = ST_STRUT_f \ res_f;

    VDISP = VDISP + delta;
end

u_prev = STRAIN_STRUT;
F_prev = F_prev_trial;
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
strain_pre = strain_pre_trial;
inc_strain_pre = inc_strain_pre_trial;
stress_pre = stress_pre_trial;
strain_r = strain_r_trial;
stress_r = stress_r_trial;
strain_0 = strain_0_trial;
stress_0 = stress_0_trial;
R = R_trial;
yield_status = yield_status_trial;
stiffness_pre = stiffness_pre_trial;
k_con_prev = TAN_STRUT_con;

% -------------------------------------------------------------------------




% ------------------------ initial loads ----------------------------------
dis_P = 1000;   %Imposed Absolute load at the P load point (unit:N)
%Property of Imposed Absolute Displacements (Node, Direction, Displacement)
CIM_DIS = [NNODE 2 dis_P];

w = IDOF(CIM_DIS(2),CIM_DIS(1));

NLOADS_STRUT(w) = dis_P;


VDISP = ST_STRUT\NLOADS_STRUT;

% for i = 1:NNODE-1
%     VDISP(IDOF(1,i)) = VDISP(IDOF(1,i)) + delta_N;
% end

tolerance = 1e-6;   % the iteration condition for Newton-Raphson condition
max_iterations = 1000;
iteration = 0;

while iteration < max_iterations
    iteration = iteration + 1;

    ST_STRUT = zeros(NDOF,NDOF);
    ITE_RFORCES = zeros(NDOF,1);                %Restoring force vector for iteration
    STRAIN_STRUT = zeros(gauss_points,n_cro);   %Strain at each point of the structure
    STRESS_STRUT_con = zeros(gauss_points,n_cro);   %Stress at each point of the concrete
    STRESS_STRUT_ste = zeros(num_steel,n_cro);   %Stress at each point of the steel
    TAN_STRUT_con = zeros(gauss_points,n_cro);      %Stiffness at each point of the concrete
    TAN_STRUT_ste = zeros(num_steel,n_cro);      %Stiffness at each point of the steel
    Dis_cro = zeros(n_cro*2,1);
    RFORCES_cro = zeros(n_cro*2,1);                %Restoring force for the cross-section
    Tangent_modulus_cro = zeros(n_cro*2,2);        %Stiffness matrix for the cross-section
    
    tic
    for NE = 1:NELE
        N1 = NE;                      %NODE i,j of element NE
        N2 = NE+1;
        NCODE = zeros(6,1);           %DOF Number of element NE
        NCODE(1:3) = IDOF(1:3,N1);
        NCODE(4:6) = IDOF(1:3,N2);
        FLAG = find(NCODE>0);
        DISP_NE = zeros(6,1);         %Nodal displacements of element NE
        DISP_NE(FLAG) = VDISP(NCODE(FLAG));
        n_gp = n_gp_ele(NE);
        STRAIN_ELE = B_ELE_list{NE} * DISP_NE;
        n_fill = (n_gp - 1) * 2;
        Dis_cro(2*cro_start(NE)+1 : 2*cro_start(NE)+n_fill) = STRAIN_ELE(1:n_fill);
    end
    Dis_cro(n_cro*2-1:n_cro*2) = STRAIN_ELE(end-1:end);
    toc
    tic
    for cro = 1:n_cro
        strain_00 = Dis_cro(2*cro-1);
        zeta = Dis_cro(2*cro);
        STRAIN_STRUT(:,cro) = strain_00 - [y_concrete;y_steel] * zeta;   %Strain at each point of the structure
        %concrete — core (pure Gauss-Lobatto, independent core parameters)
        for i = 1:num_core
            [STRESS_STRUT_con(i,cro),TAN_STRUT_con(i,cro),F_prev_trial(:,i,cro),d_c_trial(:,i,cro),d_t_trial(:,i,cro),u_pl_trial(:,i,cro),u_pl_max_trial(:,i,cro),u_pl_min_trial(:,i,cro),f_thre_max_trial(:,i,cro),f_thre_min_trial(:,i,cro),x_max_trial(:,i,cro),x_min_trial(:,i,cro),W_dissipated_pos_trial(:,i,cro),W_dissipated_neg_trial(:,i,cro),W_friction_pos_trial(:,i,cro),W_friction_neg_trial(:,i,cro),W_plastic_pos_trial(:,i,cro),W_plastic_neg_trial(:,i,cro),energy_direction_trial(:,i,cro),f_peak_pos_trial(:,i,cro)] = f_concrete_consititutive_model(STRAIN_STRUT(i,cro),u_prev(i,cro),F_prev(:,i,cro),k_con_prev(i,cro),E0,n,strain0_pos_core,alpha_pos_core,strain0_neg_core,alpha_neg_core,d_c(:,i,cro),d_t(:,i,cro),u_pl(:,i,cro),u_pl_max(:,i,cro),u_pl_min(:,i,cro),f_thre_max(:,i,cro),f_thre_min(:,i,cro),x_max(:,i,cro),x_min(:,i,cro),seta_group,W_total_pos(:,i,cro),W_total_neg(:,i,cro),W_dissipated_pos(:,i,cro),W_dissipated_neg(:,i,cro),W_friction_pos(:,i,cro),W_friction_neg(:,i,cro),W_plastic_pos(:,i,cro),W_plastic_neg(:,i,cro),energy_direction(:,i,cro),f_peak_pos(:,i,cro),strain_peak_pos_rep(:,i,cro));
        end
        % cover + steel-hole smear (independent cover parameters)
        for i = num_core+1:gauss_points
            [STRESS_STRUT_con(i,cro),TAN_STRUT_con(i,cro),F_prev_trial(:,i,cro),d_c_trial(:,i,cro),d_t_trial(:,i,cro),u_pl_trial(:,i,cro),u_pl_max_trial(:,i,cro),u_pl_min_trial(:,i,cro),f_thre_max_trial(:,i,cro),f_thre_min_trial(:,i,cro),x_max_trial(:,i,cro),x_min_trial(:,i,cro),W_dissipated_pos_trial(:,i,cro),W_dissipated_neg_trial(:,i,cro),W_friction_pos_trial(:,i,cro),W_friction_neg_trial(:,i,cro),W_plastic_pos_trial(:,i,cro),W_plastic_neg_trial(:,i,cro),energy_direction_trial(:,i,cro),f_peak_pos_trial(:,i,cro)] = f_concrete_consititutive_model(STRAIN_STRUT(i,cro),u_prev(i,cro),F_prev(:,i,cro),k_con_prev(i,cro),E0_cover,n,strain0_pos_cover,alpha_pos_cover,strain0_neg_cover,alpha_neg_cover,d_c(:,i,cro),d_t(:,i,cro),u_pl(:,i,cro),u_pl_max(:,i,cro),u_pl_min(:,i,cro),f_thre_max(:,i,cro),f_thre_min(:,i,cro),x_max(:,i,cro),x_min(:,i,cro),seta_group,W_total_pos(:,i,cro),W_total_neg(:,i,cro),W_dissipated_pos(:,i,cro),W_dissipated_neg(:,i,cro),W_friction_pos(:,i,cro),W_friction_neg(:,i,cro),W_plastic_pos(:,i,cro),W_plastic_neg(:,i,cro),energy_direction(:,i,cro),f_peak_pos(:,i,cro),strain_peak_pos_rep(:,i,cro));
        end
        %integer each arc section (pure Gauss-Lobatto for both regions)
        for i = 1:n_arc_core
            gauss_ids = elem2gp_core(i, :);
            RFORCES_cro(cro*2-1:cro*2) = RFORCES_cro(cro*2-1:cro*2) + area_arc_core * ([weight_lab;weight_y_core(i, :)] * (STRESS_STRUT_con(gauss_ids,cro) .* gaussCon(gauss_ids,1)));
            int_ele_tangent_modulus = [weight_lab;weight_y_core(i, :);weight_yy_core(i, :)] * (TAN_STRUT_con(gauss_ids,cro) .* gaussCon(gauss_ids,1));
            Tangent_modulus_cro(cro*2-1:cro*2,:) = Tangent_modulus_cro(cro*2-1:cro*2,:) + area_arc_core * [int_ele_tangent_modulus(1) int_ele_tangent_modulus(2);int_ele_tangent_modulus(2) int_ele_tangent_modulus(3)];
        end
        for i = 1:n_arc_cover
            gauss_ids = elem2gp_cover(i, :);
            RFORCES_cro(cro*2-1:cro*2) = RFORCES_cro(cro*2-1:cro*2) + area_arc_cover * ([weight_lab;weight_y_cover(i, :)] * (STRESS_STRUT_con(gauss_ids,cro) .* gaussCon(gauss_ids,1)));
            int_ele_tangent_modulus = [weight_lab;weight_y_cover(i, :);weight_yy_cover(i, :)] * (TAN_STRUT_con(gauss_ids,cro) .* gaussCon(gauss_ids,1));
            Tangent_modulus_cro(cro*2-1:cro*2,:) = Tangent_modulus_cro(cro*2-1:cro*2,:) + area_arc_cover * [int_ele_tangent_modulus(1) int_ele_tangent_modulus(2);int_ele_tangent_modulus(2) int_ele_tangent_modulus(3)];
        end
        RFORCES_cro(cro*2-1) = RFORCES_cro(cro*2-1) + area_small_cir * STRESS_STRUT_con(1,cro);
        Tangent_modulus_cro(cro*2-1,1) = Tangent_modulus_cro(cro*2-1,1) + area_small_cir * TAN_STRUT_con(1,cro);
        %integer each steels
        for i = 1:num_steel
            [STRESS_STRUT_ste(i,cro), TAN_STRUT_ste(i,cro), strain_pre_trial(i,cro), inc_strain_pre_trial(i,cro), stress_pre_trial(i,cro), strain_r_trial(i,cro), stress_r_trial(i,cro), strain_0_trial(i,cro), stress_0_trial(i,cro), R_trial(i,cro), yield_status_trial(i,cro), stiffness_pre_trial(i,cro)] = f_steel_model(STRAIN_STRUT(i+num_core+num_cover,cro), strain_pre(i,cro), inc_strain_pre(i,cro), stress_pre(i,cro), strain0, stress0, E, b_E, R0, cR1, cR2, a1, a2, a3, a4, strain_r(i,cro), stress_r(i,cro), strain_0(i,cro), stress_0(i,cro), R(i,cro), yield_status(i,cro), stiffness_pre(i,cro));
            RFORCES_cro(cro*2-1) = RFORCES_cro(cro*2-1) + (STRESS_STRUT_ste(i,cro)-STRESS_STRUT_con(num_core+num_cover+i,cro)) * As;
            RFORCES_cro(cro*2) = RFORCES_cro(cro*2) - y_steel(i) * (STRESS_STRUT_ste(i,cro)-STRESS_STRUT_con(num_core+num_cover+i,cro)) * As;
            Tangent_modulus_cro(cro*2-1:cro*2,:) = Tangent_modulus_cro(cro*2-1:cro*2,:) + (TAN_STRUT_ste(i,cro)-TAN_STRUT_con(num_core+num_cover+i,cro)) * As * [1 -y_steel(i);-y_steel(i) y_steel(i)^2];
        end 
    end
    toc
    tic
    for NE = 1:NELE
        N1 = NE;                      %NODE i,j of element NE
        N2 = NE+1;
        NCODE = zeros(6,1);           %DOF Number of element NE
        NCODE(1:3) = IDOF(1:3,N1);
        NCODE(4:6) = IDOF(1:3,N2);
        FLAG = find(NCODE>0);
        ST_ELE_local = zeros(6,6);
        ITE_RFORCES_ELE = zeros(6,1);
        for ic = 1:n_gp_ele(NE)
            n_cor_int = (cro_start(NE) + ic) * 2;
            ST_ELE_local = ST_ELE_local + L_ELE(NE)/2 * w_ELE_per{NE}(ic) * B_ELE_list{NE}(2*ic-1:2*ic,:)' * Tangent_modulus_cro(n_cor_int-1:n_cor_int,:) * B_ELE_list{NE}(2*ic-1:2*ic,:);
            ITE_RFORCES_ELE = ITE_RFORCES_ELE + L_ELE(NE)/2 * w_ELE_per{NE}(ic) * B_ELE_list{NE}(2*ic-1:2*ic,:)' * RFORCES_cro(n_cor_int-1:n_cor_int);
        end
        ST_STRUT(NCODE(FLAG),NCODE(FLAG)) = ST_STRUT(NCODE(FLAG),NCODE(FLAG)) + ST_ELE_local(FLAG,FLAG);
        ITE_RFORCES(NCODE(FLAG)) = ITE_RFORCES(NCODE(FLAG)) + ITE_RFORCES_ELE(FLAG);
    end
    toc

    res_f = NLOADS_STRUT - ITE_RFORCES;
    fprintf('The result is: %.8f\n', norm(res_f))
    if norm(res_f) < tolerance 
        break
    end

    ST_STRUT_f = ST_STRUT;
    delta = ST_STRUT_f \ res_f;

    VDISP = VDISP + delta;
end

u_prev = STRAIN_STRUT;
F_prev = F_prev_trial;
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
strain_pre = strain_pre_trial;
inc_strain_pre = inc_strain_pre_trial;
stress_pre = stress_pre_trial;
strain_r = strain_r_trial;
stress_r = stress_r_trial;
strain_0 = strain_0_trial;
stress_0 = stress_0_trial;
R = R_trial;
yield_status = yield_status_trial;
stiffness_pre = stiffness_pre_trial;
k_con_prev = TAN_STRUT_con;
% -------------------------------------------------------------------------

data = load(fullfile(script_dir, 'utils', 'c815.txt'));
xx1 = data(:,1)*25.4; 
yy1 = data(:,2)*4.44822;
load_cycles = xx1*0.6; 

count_steel_strain = zeros(num_steel,length(load_cycles)+1);
count_steel_stress = zeros(num_steel,length(load_cycles)+1);
count_R = zeros(num_steel,length(load_cycles)+1);

count_steel_strain(:,1) = strain_pre(:,1);
count_steel_stress(:,1) = stress_pre(:,1);
count_R(:,1) = R(:,1);
% ------------------ incremental displacement -----------------------------

F_ref_inc = ITE_RFORCES(w);     % the reference load force
Dis_ref_inc = VDISP(w);            % the reference load displacement
F_OUT = zeros(length(load_cycles)+1,1);
x_dis = zeros(length(load_cycles)+1,1);
F_OUT(2) = ITE_RFORCES(w);
x_dis(2) = VDISP(w);
x_prev = VDISP(w);
F_OUT0 = F_OUT(2);
% Nd = 20;

for i = 2:1:length(load_cycles)

    Dis_inc = load_cycles(i)-x_prev;
    NLOADS_STRUT_inc = zeros(NDOF,1);
    NLOADS_STRUT_inc(w) = F_ref_inc;
    VDISP_inc = ST_STRUT \ NLOADS_STRUT_inc;
    par_inc = Dis_inc / VDISP_inc(w);
    VDISP_STRUT_inc = par_inc * VDISP_inc;
    
    [VDISP,NLOADS_STRUT,ST_STRUT,D,iteration,F_prev,u_prev,u_pl,u_pl_max,u_pl_min,f_thre_max,f_thre_min,x_max,x_min,d_c,d_t,W_dissipated_pos,W_dissipated_neg,W_friction_pos,W_friction_neg,W_plastic_pos,W_plastic_neg,energy_direction,f_peak_pos,strain_pre,inc_strain_pre,stress_pre,strain_r,stress_r,strain_0,stress_0,R, yield_status, stiffness_pre, k_con_prev] = f_nonlinear_beam_dis_based(NLOADS_STRUT_inc,VDISP_STRUT_inc,F_OUT0,F_ref_inc,par_inc,NDOF,NELE,IDOF,VDISP,w,B_ELE_list,w_ELE_per,n_gp_ele,cro_start,weight_lab,weight_y_core,weight_yy_core,weight_y_cover,weight_yy_cover,gaussCon,elem2gp_core,elem2gp_cover,area_arc_core,area_arc_cover,n_arc_core,n_arc_cover,y_concrete,num_steel,y_steel,As,E,stress0,strain0,b_E,R0,cR1,cR2,a1,a2,a3,a4,strain_pre,inc_strain_pre,stress_pre,strain_r,stress_r,strain_0,stress_0,R,L_ELE,F_prev,u_prev,u_pl,u_pl_max,u_pl_min,f_thre_max,f_thre_min,x_max,x_min,d_c,d_t,W_total_pos,W_total_neg,W_dissipated_pos,W_dissipated_neg,W_friction_pos,W_friction_neg,W_plastic_pos,W_plastic_neg,energy_direction,f_peak_pos,strain_peak_pos_rep,strain0_pos_core,alpha_pos_core,strain0_neg_core,alpha_neg_core,strain0_pos_cover,alpha_pos_cover,strain0_neg_cover,alpha_neg_cover,E0,E0_cover,n,gauss_points,n_cro, yield_status, stiffness_pre,strain_cu,strain_su,seta_group,N_load,area_small_cir,num_core,num_cover,k_con_prev);

    x_dis(i+1) = VDISP(w);
    F_OUT(i+1) = NLOADS_STRUT(w);
    F_OUT0 = F_OUT(i+1);
    x_prev = x_dis(i+1);
    % Dis_ref_inc = Dis_ref_inc * (Nd/iteration)^0.5;

    % if abs(Dis_ref_inc) > 0.1
    %     Dis_ref_inc = -0.1;
    % end

    if max(D) > 0   % set the end condition
        disp(['structural failure, dis = ', num2str(x_dis(i+1))]);
        break;
    end
    count_steel_strain(:,i) = strain_pre(:,1);
    count_steel_stress(:,i) = stress_pre(:,1);
    count_R(:,i) = R(:,1);
end
% -------------------------------------------------------------------------

F = F_OUT*10^-3;
x = x_dis;

results_dir = fullfile(script_dir, 'results');
if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end
writematrix([x, F], fullfile(results_dir, 'lehman_rc_pier_force_disp_matlab.txt'), 'Delimiter', ' ');

figure
plot(x, F, 'k--', 'LineWidth', 1.5);
hold on
plot(xx1*0.6, yy1, 'b-', 'LineWidth', 0.5)

xlabel('Midspan deflection / mm', 'FontSize', 20);
ylabel('Load P / kN', 'FontSize', 20);
legend('MATLAB', 'Experimental', 'FontSize', 20);
grid on

% exportgraphics(gcf, 'figure1.png', 'Resolution', 300);
