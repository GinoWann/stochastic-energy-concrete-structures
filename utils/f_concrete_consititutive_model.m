function [F_total,k,F_trial,d_c,d_t,u_pl,u_pl_max,u_pl_min,f_thre_max,f_thre_min,x_max,x_min,W_dissipated_pos,W_dissipated_neg,W_friction_pos,W_friction_neg,W_plastic_pos,W_plastic_neg,energy_direction,f_peak_pos] = f_concrete_consititutive_model(u,u_prev,F_prev,k_prev,E0,n,strain0_pos,alpha_pos,strain0_neg,alpha_neg,d_c,d_t,u_pl,u_pl_max,u_pl_min,f_thre_max,f_thre_min,x_max,x_min,seta_group,W_total_pos,W_total_neg,W_dissipated_pos,W_dissipated_neg,W_friction_pos,W_friction_neg,W_plastic_pos,W_plastic_neg,energy_direction,f_peak_pos,strain_peak_pos)

s_c = seta_group(1);
s_t = seta_group(2);
s_friction_pos = seta_group(3);
s_friction_neg = seta_group(4);
s_u_pl_pos = seta_group(5);
s_u_pl_neg = seta_group(6);
p_decay = seta_group(7);

delta = u - u_prev;

% Skip if displacement increment is negligible
if abs(delta) < 1e-12
    F_trial = F_prev;
    F_total = sum(F_trial);
    k = k_prev;
    return;
end

F_trial = F_prev + E0 * delta;  % Trial force

% ========== Friction damage indicators for envelope strength degradation ==========
d_friction_envelope_pos = W_friction_pos ./ W_total_pos;
d_friction_envelope_pos = min(d_friction_envelope_pos, 0.9999);
f_thre_max_new = (1 - s_c * d_c) .* f_thre_max .* (1 - d_friction_envelope_pos);

d_friction_envelope_neg = W_friction_neg ./ W_total_neg;
d_friction_envelope_neg = min(d_friction_envelope_neg, 0.9999);
f_thre_min_new = (1 - s_t * d_t) .* f_thre_min .* (1 - d_friction_envelope_neg);

% Select friction coefficient based on energy_direction, considering failure state
friction = zeros(n, 1);
% Positive friction: only active when tension is not failed (d_t < 0.99)
friction(energy_direction == 1 & d_t < 0.99) = s_friction_pos * (1 - s_c * d_c(energy_direction == 1 & d_t < 0.99)) .* f_peak_pos(energy_direction == 1 & d_t < 0.99) ;
% Negative friction: only active when compression is not failed (d_c < 0.99)
friction(energy_direction == 0 & d_c < 0.99) = s_friction_neg * (1 - s_c * d_c(energy_direction == 0 & d_c < 0.99)) .* f_peak_pos(energy_direction == 0 & d_c < 0.99) ;


u_pl_trial = zeros(n, 1);
e_state = zeros(n, 1);


if delta > 0    % Positive displacement
    state0 = u_pl == u_pl_max;
    if any(state0)
        [x_max(state0),f_thre_max(state0),F_trial(state0),d_t(state0),u_pl_max(state0),u_pl(state0),u_pl_min(state0),e_state(state0),W_dissipated_pos(state0),W_plastic_pos(state0),energy_direction(state0),f_peak_pos(state0)] = f_concrete_cons_model_pos(F_trial(state0),f_thre_max_new(state0),x_max(state0),delta,F_prev(state0),E0,f_thre_max(state0),strain0_pos(state0),alpha_pos(state0),s_c,d_c(state0),d_t(state0),u_pl_max(state0),u_pl(state0),s_u_pl_pos,u_pl_min(state0),e_state(state0),W_dissipated_pos(state0),W_plastic_pos(state0),W_total_pos(state0),W_friction_pos(state0),energy_direction(state0),f_peak_pos(state0),strain_peak_pos(state0),p_decay);
    end

    idx0 = ~state0;
    if any(idx0)
        state1 = zeros(n, 1);
        state2 = zeros(n, 1);
        delta_new = zeros(n, 1);
        state1(idx0) = F_trial(idx0) > friction(idx0);
        state1 = state1 ~= 0;
        e_state(idx0 & ~state1) = 1;
        u_pl_trial(state1) = u_pl(state1) + delta - (friction(state1) - F_prev(state1)) / E0;
        state2(state1) = u_pl_trial(state1) <= u_pl_max(state1);
        state2 = state2 ~= 0;

        % ========== Friction zone (state2) energy dissipation ==========
        if any(state2)
            d_t_prev_state2 = d_t;
            d_c_prev_state2 = d_c;
            for idx = find(state2)'
                friction_work = abs(friction(idx)) * abs(u_pl_trial(idx) - u_pl(idx));
                if energy_direction(idx) == 1
                    W_friction_pos(idx) = W_friction_pos(idx) + friction_work;
                    W_dissipated_pos(idx) = W_dissipated_pos(idx) + friction_work;
                    d_t(idx) = W_dissipated_pos(idx) / W_total_pos(idx);
                    d_t(idx) = min(d_t(idx), 0.9999);  % Cap maximum damage at 0.9999
                else
                    W_friction_neg(idx) = W_friction_neg(idx) + friction_work;
                    W_dissipated_neg(idx) = W_dissipated_neg(idx) + friction_work;
                    d_c(idx) = W_dissipated_neg(idx) / W_total_neg(idx);
                    d_c(idx) = min(d_c(idx), 0.9999);  % Cap maximum damage at 0.9999
                end
            end
            d_t_avg_state2(state2) = (d_t_prev_state2(state2) + d_t(state2)) / 2;
            d_c_avg_state2(state2) = (d_c_prev_state2(state2) + d_c(state2)) / 2;
        end
        F_trial(state2) = friction(state2);

        state2_indices = find(state2);
        for i = 1:length(state2_indices)
            idx = state2_indices(i);
            if energy_direction(idx) == 1
                u_pl_min(idx) = u_pl_min(idx) + s_u_pl_pos * (1 - d_t_avg_state2(idx))^p_decay * (u_pl_trial(idx) - u_pl(idx));
            else
                u_pl_min(idx) = u_pl_min(idx) + s_u_pl_neg * (1 - d_c_avg_state2(idx))^p_decay * (u_pl_trial(idx) - u_pl(idx));
            end
        end
        u_pl(state2) = u_pl_trial(state2);

        idx1 = state1 & ~state2;
        if any(idx1)
            % Save damage values before friction sliding
            d_t_before_friction = d_t;
            d_c_before_friction = d_c;

            % ========== Step 1: Friction sliding energy dissipation ==========
            for idx = find(idx1)'
                % Slip distance: from current position to historical extreme
                slip_distance = u_pl_max(idx) - u_pl(idx);
                friction_work = abs(friction(idx)) * abs(slip_distance);

                % Dissipate energy in the direction indicated by current energy_direction
                if energy_direction(idx) == 1
                    W_friction_pos(idx) = W_friction_pos(idx) + friction_work;
                    W_dissipated_pos(idx) = W_dissipated_pos(idx) + friction_work;
                    d_t(idx) = W_dissipated_pos(idx) / W_total_pos(idx);
                    d_t(idx) = min(d_t(idx), 0.9999);  % Cap maximum damage at 0.9999
                else
                    W_friction_neg(idx) = W_friction_neg(idx) + friction_work;
                    W_dissipated_neg(idx) = W_dissipated_neg(idx) + friction_work;
                    d_c(idx) = W_dissipated_neg(idx) / W_total_neg(idx);
                    d_c(idx) = min(d_c(idx), 0.9999);  % Cap maximum damage at 0.9999
                end
            end

            % Average damage over friction zone and update u_pl_min
            d_t_avg_friction = (d_t_before_friction(idx1) + d_t(idx1)) / 2;
            d_c_avg_friction = (d_c_before_friction(idx1) + d_c(idx1)) / 2;

            idx1_indices = find(idx1);
            for i = 1:length(idx1_indices)
                idx = idx1_indices(i);
                slip_distance = u_pl_max(idx) - u_pl(idx);
                if energy_direction(idx) == 1
                    u_pl_min(idx) = u_pl_min(idx) + s_u_pl_pos * (1 - d_t_avg_friction(i))^p_decay * slip_distance;
                else
                    u_pl_min(idx) = u_pl_min(idx) + s_u_pl_neg * (1 - d_c_avg_friction(i))^p_decay * slip_distance;
                end
            end

            % ========== Step 2: Enter damage zone (updates energy_direction) ==========
            delta_new(idx1) = u_pl_trial(idx1) - u_pl_max(idx1);
            F_trial(idx1) = friction(idx1) + E0 * delta_new(idx1);
            [x_max(idx1),f_thre_max(idx1),F_trial(idx1),d_t(idx1),u_pl_max(idx1),u_pl(idx1),u_pl_min(idx1),e_state(idx1), W_dissipated_pos(idx1),W_plastic_pos(idx1),energy_direction(idx1),f_peak_pos(idx1)] = f_concrete_cons_model_pos2(F_trial(idx1),f_thre_max_new(idx1),x_max(idx1),delta,delta_new(idx1),F_prev(idx1),E0,f_thre_max(idx1),strain0_pos(idx1),alpha_pos(idx1),s_c,d_c(idx1),d_t(idx1),u_pl(idx1),s_u_pl_pos,u_pl_min(idx1),friction(idx1),e_state(idx1),W_dissipated_pos(idx1),W_plastic_pos(idx1),W_total_pos(idx1),W_friction_pos(idx1),energy_direction(idx1),f_peak_pos(idx1),strain_peak_pos(idx1),p_decay);
        end
    end


else       % Negative displacement

    state0 = u_pl == u_pl_min;
    if any(state0)
        [x_min(state0),f_thre_min(state0),F_trial(state0),d_c(state0),u_pl_min(state0),u_pl(state0),u_pl_max(state0),e_state(state0),W_dissipated_neg(state0),W_plastic_neg(state0),energy_direction(state0)] = f_concrete_cons_model_neg(F_trial(state0),f_thre_min(state0),f_thre_min_new(state0),x_min(state0),delta,F_prev(state0),E0,strain0_neg(state0),alpha_neg(state0),d_c(state0),u_pl_max(state0),u_pl(state0),s_u_pl_neg,u_pl_min(state0),e_state(state0),s_t,d_t(state0),W_dissipated_neg(state0),W_plastic_neg(state0),W_total_neg(state0),W_friction_neg(state0),energy_direction(state0),p_decay);
    end
    idx0 = ~state0;
    if any(idx0)
        state1 = zeros(n, 1);
        state2 = zeros(n, 1);
        delta_new = zeros(n, 1);
        state1(idx0) = F_trial(idx0) < -friction(idx0);
        state1 = state1 ~= 0;
        e_state(idx0 & ~state1) = 1;
        u_pl_trial(state1) = u_pl(state1) + delta - (-friction(state1) - F_prev(state1)) / E0;
        state2(state1) = u_pl_trial(state1) >= u_pl_min(state1);
        state2 = state2 ~= 0;

        % ========== Friction zone (state2) energy dissipation ==========
        if any(state2)
            d_t_prev_state2 = d_t;
            d_c_prev_state2 = d_c;
            for idx = find(state2)'
                friction_work = abs(friction(idx)) * abs(u_pl_trial(idx) - u_pl(idx));
                if energy_direction(idx) == 1
                    W_friction_pos(idx) = W_friction_pos(idx) + friction_work;
                    W_dissipated_pos(idx) = W_dissipated_pos(idx) + friction_work;
                    d_t(idx) = W_dissipated_pos(idx) / W_total_pos(idx);
                    d_t(idx) = min(d_t(idx), 0.9999);  % Cap maximum damage at 0.9999
                else
                    W_friction_neg(idx) = W_friction_neg(idx) + friction_work;
                    W_dissipated_neg(idx) = W_dissipated_neg(idx) + friction_work;
                    d_c(idx) = W_dissipated_neg(idx) / W_total_neg(idx);
                    d_c(idx) = min(d_c(idx), 0.9999);  % Cap maximum damage at 0.9999
                end
            end
            d_t_avg_state2(state2) = (d_t_prev_state2(state2) + d_t(state2)) / 2;
            d_c_avg_state2(state2) = (d_c_prev_state2(state2) + d_c(state2)) / 2;
        end

        state2_indices = find(state2);
        for i = 1:length(state2_indices)
            idx = state2_indices(i);
            if energy_direction(idx) == 1
                u_pl_max(idx) = u_pl_max(idx) + s_u_pl_pos * (1 - d_t_avg_state2(idx))^p_decay * (u_pl_trial(idx) - u_pl(idx));
            else
                u_pl_max(idx) = u_pl_max(idx) + s_u_pl_neg * (1 - d_c_avg_state2(idx))^p_decay * (u_pl_trial(idx) - u_pl(idx));
            end
        end
        F_trial(state2) = -friction(state2);
        u_pl(state2) = u_pl_trial(state2);
        idx1 = state1 & ~state2;
        if any(idx1)
            % Save damage values before friction sliding
            d_t_before_friction = d_t;
            d_c_before_friction = d_c;

            % ========== Step 1: Friction sliding energy dissipation ==========
            for idx = find(idx1)'
                % Slip distance: from current position to historical extreme
                slip_distance = u_pl_min(idx) - u_pl(idx);
                friction_work = abs(friction(idx)) * abs(slip_distance);

                % Dissipate energy in the direction indicated by current energy_direction
                if energy_direction(idx) == 1
                    W_friction_pos(idx) = W_friction_pos(idx) + friction_work;
                    W_dissipated_pos(idx) = W_dissipated_pos(idx) + friction_work;
                    d_t(idx) = W_dissipated_pos(idx) / W_total_pos(idx);
                    d_t(idx) = min(d_t(idx), 0.9999);  % Cap maximum damage at 0.9999
                else
                    W_friction_neg(idx) = W_friction_neg(idx) + friction_work;
                    W_dissipated_neg(idx) = W_dissipated_neg(idx) + friction_work;
                    d_c(idx) = W_dissipated_neg(idx) / W_total_neg(idx);
                    d_c(idx) = min(d_c(idx), 0.9999);  % Cap maximum damage at 0.9999
                end
            end

            % Average damage over friction zone and update u_pl_max
            d_t_avg_friction = (d_t_before_friction(idx1) + d_t(idx1)) / 2;
            d_c_avg_friction = (d_c_before_friction(idx1) + d_c(idx1)) / 2;

            idx1_indices = find(idx1);
            for i = 1:length(idx1_indices)
                idx = idx1_indices(i);
                slip_distance = u_pl_min(idx) - u_pl(idx);
                if energy_direction(idx) == 1
                    u_pl_max(idx) = u_pl_max(idx) + s_u_pl_pos * (1 - d_t_avg_friction(i))^p_decay * slip_distance;
                else
                    u_pl_max(idx) = u_pl_max(idx) + s_u_pl_neg * (1 - d_c_avg_friction(i))^p_decay * slip_distance;
                end
            end

            % ========== Step 2: Enter damage zone (updates energy_direction) ==========
            delta_new(idx1) = u_pl_trial(idx1) - u_pl_min(idx1);
            F_trial(idx1) = -friction(idx1) + E0 * delta_new(idx1);
            [x_min(idx1),f_thre_min(idx1),F_trial(idx1),d_c(idx1),u_pl_min(idx1),u_pl(idx1),u_pl_max(idx1),e_state(idx1),W_dissipated_neg(idx1),W_plastic_neg(idx1),energy_direction(idx1)] = f_concrete_cons_model_neg2(F_trial(idx1),f_thre_min(idx1),f_thre_min_new(idx1),x_min(idx1),delta,delta_new(idx1),F_prev(idx1),E0,strain0_neg(idx1),alpha_neg(idx1),d_c(idx1),u_pl_max(idx1),u_pl(idx1),s_u_pl_neg,friction(idx1),e_state(idx1),s_t,d_t(idx1),W_dissipated_neg(idx1),W_plastic_neg(idx1),W_total_neg(idx1),W_friction_neg(idx1),energy_direction(idx1),p_decay);
        end
    end


end


% Update elastic state
k = sum(e_state)*E0;

% Calculate total force response at each time step
F_total = sum(F_trial);
