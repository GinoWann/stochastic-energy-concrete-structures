function [stress, stiffness, strain_pre, inc_strain_pre, stress_pre, strain_r, stress_r, strain_0, stress_0, R, yield_status, stiffness_pre] = f_steel_model(strain, strain_pre, inc_strain_pre, stress_pre, strain0, stress0, E, b_E, R0, cR1, cR2, a1, a2, a3, a4, strain_r, stress_r, strain_0, stress_0, R, yield_status, stiffness_pre)


if yield_status == 0 && abs(strain) >= strain0
    yield_status = 1;
    if strain < 0
        strain_0 = -strain_0;
        stress_0 = -stress_0;
    end
end

inc_strain = strain - strain_pre;

if inc_strain == 0
    stress = stress_pre;
    stiffness = stiffness_pre;
else
    if yield_status == 1 && inc_strain * inc_strain_pre < 0
        seta = abs((strain_pre-strain_0)/strain0);
        R = R0 * (1 - cR1*seta/(cR2+seta));

        if inc_strain_pre > 0
            shft = a3 * stress0 * (abs(strain_pre-strain_r)/(2*a4*strain0))^0.8;
            stress_0 = -stress0 - shft;

        else
            shft = a1 * stress0 * (abs(strain_r-strain_pre)/(2*a2*strain0))^0.8;
            stress_0 = stress0 + shft;
            
        end
        strain_0 = strain_pre + (stress_0-stress_pre)/E;
        strain_r = strain_pre;
        stress_r = stress_pre;
    end


    strain_x = (strain - strain_r) / (strain_0 - strain_r);
    dum = 1+abs(strain_x)^R;

    stress_x = b_E * strain_x + (1-b_E) * strain_x / dum^(1/R);
    stress = stress_x * (stress_0 - stress_r) + stress_r;

    stiffness = (stress_0 - stress_r) / (strain_0 - strain_r) * (b_E + (1-b_E) / dum^(1/R) / dum);

    strain_pre = strain;
    inc_strain_pre = inc_strain;
    stress_pre = stress;
    stiffness_pre = stiffness;
end

