function [VDISP,NLOADS_STRUT,ST_STRUT,D,iteration,F_prev,u_prev,u_pl,u_pl_max,u_pl_min,f_thre_max,f_thre_min,x_max,x_min,d_c,d_t,W_dissipated_pos,W_dissipated_neg,W_friction_pos,W_friction_neg,W_plastic_pos,W_plastic_neg,energy_direction,f_peak_pos,strain_pre,inc_strain_pre,stress_pre,strain_r,stress_r,strain_0,stress_0,R, yield_status, stiffness_pre, k_con_prev] = f_nonlinear_beam_dis_based(NLOADS_STRUT_inc,VDISP_STRUT_inc,F_OUT0,F_ref_inc,par_inc,NDOF,NELE,IDOF,VDISP,w,B_ELE_list,w_ELE_per,n_gp_ele,cro_start,weight_lab,weight_y_core,weight_yy_core,weight_y_cover,weight_yy_cover,gaussCon,elem2gp_core,elem2gp_cover,area_arc_core,area_arc_cover,n_arc_core,n_arc_cover,y_concrete,num_steel,y_steel,As,E,stress0,strain0,b_E,R0,cR1,cR2,a1,a2,a3,a4,strain_pre,inc_strain_pre,stress_pre,strain_r,stress_r,strain_0,stress_0,R,L_ELE,F_prev,u_prev,u_pl,u_pl_max,u_pl_min,f_thre_max,f_thre_min,x_max,x_min,d_c,d_t,W_total_pos,W_total_neg,W_dissipated_pos,W_dissipated_neg,W_friction_pos,W_friction_neg,W_plastic_pos,W_plastic_neg,energy_direction,f_peak_pos,strain_peak_pos_rep,strain0_pos_core,alpha_pos_core,strain0_neg_core,alpha_neg_core,strain0_pos_cover,alpha_pos_cover,strain0_neg_cover,alpha_neg_cover,E0,E0_cover,n,gauss_points,n_cro, yield_status, stiffness_pre,strain_cu,strain_su,seta_group,N_load,area_small_cir,num_core,num_cover,k_con_prev)

D = zeros(1,2);
VDISP = VDISP + VDISP_STRUT_inc;       %structural displacement
NLOADS_STRUT =  zeros(NDOF,1);         %structural force load
NLOADS_STRUT(IDOF(1,end)) = -N_load;
NLOADS_STRUT(w) = par_inc * F_ref_inc + F_OUT0; 

F_prev_trial = zeros(n,gauss_points,n_cro);
u_pl_trial = zeros(n,gauss_points,n_cro);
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
strain_pre_trial = zeros(num_steel,n_cro);
inc_strain_pre_trial = zeros(num_steel,n_cro);
stress_pre_trial = zeros(num_steel,n_cro);
strain_r_trial = zeros(num_steel,n_cro);
stress_r_trial = zeros(num_steel,n_cro);
strain_0_trial = strain0*ones(num_steel,n_cro);
stress_0_trial = stress0*ones(num_steel,n_cro);
R_trial = R0*ones(num_steel,n_cro);
yield_status_trial = zeros(num_steel,n_cro);
stiffness_pre_trial = E*ones(num_steel,n_cro);

tolerance = 1e-2;   % the iteration condition for Newton-Raphson condition
max_iterations = 100;
iteration = 0;
% res_f2_pre = 1e10;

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
    res_f2 = res_f/ NLOADS_STRUT(w);
    % res_f2(w) = res_f(w) / NLOADS_STRUT(w);

    % ITE_RFORCES_f = ITE_RFORCES;
    % ITE_RFORCES_f(w) = [];
    % ST_STRUT_f = ST_STRUT;
    % ST_STRUT_f(w, :) = []; % Delete the specified row
    % ST_STRUT_f(:, w) = []; % Delete the specified column
    % delta = - ST_STRUT_f \ ITE_RFORCES_f;

    fprintf('The result is: %.8f\n', norm(res_f2))
    if norm(res_f2) < tolerance 
        break
    end

    % if norm(res_f2_pre) < norm(res_f2) 
    %     break
    % end
    % res_f2_pre = res_f2;

    

    d_dis_T = ST_STRUT \ NLOADS_STRUT_inc;
    
    d_dis_R = ST_STRUT \ res_f;
    
    % d_par_inc = - VDISP_STRUT_inc' * d_dis_R / (VDISP_STRUT_inc' * d_dis_T);
    d_par_inc = - d_dis_R(w) / d_dis_T(w);
    % d_par_inc = 0;

    NLOADS_STRUT(w) = NLOADS_STRUT(w) + d_par_inc * F_ref_inc;

    d_VDISP_STRUT_inc = d_par_inc * d_dis_T + d_dis_R;

    VDISP = VDISP + d_VDISP_STRUT_inc;

end
clc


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

if  min(STRAIN_STRUT(:)) < strain_cu   % set the end condition
    [row, col] = find(STRAIN_STRUT < strain_cu);
    D = [row, col];
end

if  max(STRAIN_STRUT(gauss_points-num_steel+1:gauss_points,:)) > strain_su  % set the end condition
    [row, col] = find(STRAIN_STRUT(gauss_points-num_steel+1:gauss_points,:) > strain_su);
    D = [row, col];
end

