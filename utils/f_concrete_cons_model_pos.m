function [x_max,f_thre_max,F_trial,d_t,u_pl_max,u_pl,u_pl_min,e_state,W_dissipated,W_plastic,energy_direction,f_peak_pos] = f_concrete_cons_model_pos(F_trial,f_thre_max_new,x_max,delta,F_prev,E0,f_thre_max,strain0_pos,alpha_pos,s_c,d_c,d_t,u_pl_max,u_pl,s_u_pl_pos,u_pl_min,e_state,W_dissipated,W_plastic,W_total,W_friction,energy_direction,f_peak_pos,strain_peak_pos,p_decay)

% Handle fully failed fibers (tension damage >= 0.99)
broken = d_t >= 0.99;
F_trial(broken) = 0;
e_state(broken) = 0;
u_pl(broken) = u_pl(broken) + delta + F_prev(broken)/E0;  % Accumulate plastic displacement for failed fibers
u_pl_max(broken) = u_pl(broken);
energy_direction(broken) = 1;

d_t_prev = d_t;
state = F_trial > f_thre_max_new;
state(broken) = false;  % Exclude failed fibers from damage computation

e_state(~state & ~broken) = 1;

delta_x_max = x_max;
delta_x_max(state) = delta - (f_thre_max_new(state)-F_prev(state))/E0;

delta_u_pl = u_pl;

x_max(state) = x_max(state) + delta_x_max(state);
f_thre_max(state) = E0 * x_max(state) .* exp((1-x_max(state)./strain0_pos(state)).*alpha_pos(state));
d_friction_pos = W_friction ./ W_total;
F_trial(state) = (1 - s_c * d_c(state)) .* f_thre_max(state) .* (1 - d_friction_pos(state));

% Energy dissipation for yielding fibers (state == true)
if any(state)
    state_indices = find(state);
    for idx = state_indices'
        % External work increment
        W_external = delta_x_max(idx) * (f_thre_max_new(idx) + F_trial(idx)) / 2;

        % Elastic energy change
        W_elastic_start = 0.5 * f_thre_max_new(idx)^2 / E0;
        W_elastic_end = 0.5 * F_trial(idx)^2 / E0;
        delta_W_elastic = W_elastic_end - W_elastic_start;

        % Plastic dissipation = external work - elastic energy change
        delta_W_plastic = W_external - delta_W_elastic;
        W_plastic(idx) = W_plastic(idx) + delta_W_plastic;

        % Total dissipated energy = plastic + friction
        W_dissipated(idx) = W_plastic(idx) + W_friction(idx);

        % Update peak stress if entering softening branch
        if x_max(idx) >= strain_peak_pos(idx)
            f_peak_pos(idx) = f_thre_max(idx);
        end
    end
end
energy_direction(state) = 1;
d_t(state) = W_dissipated(state) ./ W_total(state);
d_t(state) = min(d_t(state), 0.9999);  % Cap maximum damage at 0.9999

% Additional check: strength-based damage criterion
d_t_strength = 1 - f_thre_max(state) ./ (x_max(state) * E0);
over_limit_in_state = d_t_strength > 0.9999;
if any(over_limit_in_state)
    state_indices = find(state);
    over_idx = state_indices(over_limit_in_state);
    d_t(over_idx) = 0.9999;
    % Sync W_dissipated and W_plastic so broken state persists in all
    % energy-based updates (prevents d_t being overwritten back to W_dis/W_tot)
    W_dissipated(over_idx) = 0.9999 * W_total(over_idx);
    W_plastic(over_idx)    = W_dissipated(over_idx) - W_friction(over_idx);
end

delta_u_pl(state) = delta - (F_trial(state)-F_prev(state))/E0;
u_pl(state) = u_pl(state) + delta_u_pl(state);
u_pl_max(state) = u_pl(state);

u_pl_min(state) = u_pl_min(state) + s_u_pl_pos * ((1-(d_t(state)+d_t_prev(state))/2).^p_decay) .* delta_u_pl(state);
