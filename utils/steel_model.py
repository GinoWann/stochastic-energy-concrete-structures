def f_steel_model(
    strain, strain_pre, inc_strain_pre, stress_pre,
    strain0, stress0, E, b_E, R0, cR1, cR2, a1, a2, a3, a4,
    strain_r, stress_r, strain_0, stress_0, R,
    yield_status, stiffness_pre
):
    """
    Steel constitutive model with isotropic and kinematic hardening.

    Parameters:
        strain: current strain
        strain_pre: previous strain
        inc_strain_pre: previous strain increment
        stress_pre: previous stress
        strain0, stress0: initial yield point
        E: Young's modulus
        b_E: strain hardening ratio
        R0, cR1, cR2: isotropic hardening parameters
        a1~a4: back stress evolution parameters
        strain_r, stress_r: back stress reference point
        strain_0, stress_0: current yield point
        R: current isotropic radius
        yield_status: 0 if elastic, 1 if yielded
        stiffness_pre: previous tangent stiffness

    Returns:
        stress, stiffness, updated state variables...
    """

    # Elastic to plastic transition
    if yield_status == 0 and abs(strain) >= strain0:
        yield_status = 1
        if strain < 0:
            strain_0 = -strain_0
            stress_0 = -stress_0

    # Current strain increment
    inc_strain = strain - strain_pre

    if abs(inc_strain) < 1e-14:
        # No strain change → stress and stiffness remain
        stress = stress_pre
        stiffness = stiffness_pre
    else:
        # Reverse loading → update yield surface and back stress
        if yield_status == 1 and inc_strain * inc_strain_pre < 0:
            seta = abs((strain_pre - strain_0) / strain0)
            R = R0 * (1 - cR1 * seta / (cR2 + seta))

            if inc_strain_pre > 0:  # loading reversal: + → -
                shft = a3 * stress0 * (abs(strain_pre - strain_r) / (2 * a4 * strain0))**0.8
                stress_0 = -stress0 - shft
            else:  # loading reversal: - → +
                shft = a1 * stress0 * (abs(strain_r - strain_pre) / (2 * a2 * strain0))**0.8
                stress_0 = stress0 + shft

            strain_0 = strain_pre + (stress_0 - stress_pre) / E
            strain_r = strain_pre
            stress_r = stress_pre

        # Normalized strain difference
        strain_x = (strain - strain_r) / (strain_0 - strain_r)
        dum = 1 + abs(strain_x)**R

        # Stress computation using transition function
        stress_x = b_E * strain_x + (1 - b_E) * strain_x / dum**(1 / R)
        stress = stress_x * (stress_0 - stress_r) + stress_r

        # Tangent stiffness
        stiffness = (stress_0 - stress_r) / (strain_0 - strain_r) * \
                    (b_E + (1 - b_E) / dum**(1 / R) / dum)

        # Update state variables
        strain_pre = strain
        inc_strain_pre = inc_strain
        stress_pre = stress
        stiffness_pre = stiffness

    return (
        stress, stiffness, strain_pre, inc_strain_pre, stress_pre,
        strain_r, stress_r, strain_0, stress_0, R,
        yield_status, stiffness_pre
    )
