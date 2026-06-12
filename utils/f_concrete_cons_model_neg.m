function [x_min,f_thre_min,F_trial,d_c,u_pl_min,u_pl,u_pl_max,e_state,W_dissipated,W_plastic,energy_direction] = f_concrete_cons_model_neg(F_trial,f_thre_min,f_thre_min_new,x_min,delta,F_prev,E0,strain0_neg,alpha_neg,d_c,u_pl_max,u_pl,s_u_pl_neg,u_pl_min,e_state,s_t,d_t,W_dissipated,W_plastic,W_total,W_friction,energy_direction,p_decay)

% Handle fully failed fibers (compression damage >= 0.99)
broken = d_c >= 0.99;
F_trial(broken) = 0;
e_state(broken) = 0;
u_pl(broken) = u_pl(broken) + delta + F_prev(broken)/E0;  % Accumulate plastic displacement for failed fibers
u_pl_min(broken) = u_pl(broken);
energy_direction(broken) = 0;

d_c_prev = d_c;
state = F_trial < f_thre_min_new;
state(broken) = false;  % Exclude failed fibers from damage computation

e_state(~state & ~broken) = 1;

delta_x_min = x_min;
delta_x_min(state) = delta - (f_thre_min_new(state)-F_prev(state))/E0;

delta_u_pl = u_pl;

x_min(state) = x_min(state) + delta_x_min(state);
f_thre_min(state) = E0 * x_min(state) .* exp((1-x_min(state)./strain0_neg(state)).*alpha_neg(state));
d_friction_neg = W_friction ./ W_total;
F_trial(state) = (1 - s_t * d_t(state)) .* f_thre_min(state) .* (1 - d_friction_neg(state));

% Energy dissipation for yielding fibers (state == true)
if any(state)
    state_indices = find(state);
    for idx = state_indices'
        % External work increment (negative loading, use absolute values)
        W_external = abs(delta_x_min(idx)) * (abs(f_thre_min_new(idx)) + abs(F_trial(idx))) / 2;

        % Elastic energy change
        W_elastic_start = 0.5 * f_thre_min_new(idx)^2 / E0;
        W_elastic_end = 0.5 * F_trial(idx)^2 / E0;
        delta_W_elastic = W_elastic_end - W_elastic_start;

        % Plastic dissipation = external work - elastic energy change
        delta_W_plastic = W_external - delta_W_elastic;
        W_plastic(idx) = W_plastic(idx) + delta_W_plastic;

        % Total dissipated energy = plastic + friction
        W_dissipated(idx) = W_plastic(idx) + W_friction(idx);
    end
end
energy_direction(state) = 0;
d_c(state) = W_dissipated(state) ./ W_total(state);
d_c(state) = min(d_c(state), 0.9999);  % Cap maximum damage at 0.9999

% Additional check: strength-based damage criterion
d_c_strength = 1 - abs(f_thre_min(state)) ./ (abs(x_min(state)) * E0);
over_limit_in_state = d_c_strength > 0.9999;
if any(over_limit_in_state)
    state_indices = find(state);
    over_idx = state_indices(over_limit_in_state);
    d_c(over_idx) = 0.9999;
    % Sync W_dissipated and W_plastic so broken state persists in all
    % energy-based updates (prevents d_c being overwritten back to W_dis/W_tot)
    W_dissipated(over_idx) = 0.9999 * W_total(over_idx);
    W_plastic(over_idx)    = W_dissipated(over_idx) - W_friction(over_idx);
end

delta_u_pl(state) = delta - (F_trial(state)-F_prev(state))/E0;
u_pl(state) = u_pl(state) + delta_u_pl(state);
u_pl_min(state) = u_pl(state);

u_pl_max(state) = u_pl_max(state) + s_u_pl_neg * ((1-(d_c(state)+d_c_prev(state))/2).^p_decay) .* delta_u_pl(state);
