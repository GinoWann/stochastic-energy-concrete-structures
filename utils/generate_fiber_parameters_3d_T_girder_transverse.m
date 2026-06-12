clear; clc; close all;

n = 1e3;   % Number of friction units
Ec0_base = 37000;  % Base elastic modulus (MPa)
E0_base = Ec0_base / n;

% Generate TENSION parameters
lambda = 1e-04; k = 1.1; theta = 2e-05;
alpha_a = 1.2; alpha_b = 10; rho = 0.9;
rng(6);

% Generate correlated Weibull and Beta distributed samples
R = [1, rho; rho, 1]; % Correlation matrix
L = chol(R, 'lower'); % Cholesky decomposition
Z = randn(n, 2); % Independent standard normal variables
correlated = Z * L'; % Correlated normal variables

weibull_std = normcdf(correlated(:,1)); % Transform to uniform distribution
beta_std = normcdf(correlated(:,2));    % Transform to uniform distribution

strain0 = wblinv(weibull_std, lambda, k) + theta; % Transform to Weibull
alpha = betainv(beta_std, alpha_a, alpha_b) * 10; % Transform to Beta distribution in range [0, 10]

% Save unsorted data for energy calculation
strain0_pos_unsorted = strain0;
alpha_pos_unsorted = alpha;

% Generate COMPRESSION parameters
lambda = 1.6e-03; k = 1.4; theta = 5e-5;
alpha_a = 2.4; alpha_b = 10; rho = 0.9;
rng(6);

% Generate strain0 and alpha
R = [1, rho; rho, 1]; % Correlation matrix
L = chol(R, 'lower'); % Cholesky decomposition
Z = randn(n, 2); % Independent standard normal variables
correlated = Z * L'; % Correlated normal variables

weibull_std = normcdf(correlated(:,1)); % Transform to uniform distribution
beta_std = normcdf(correlated(:,2));    % Transform to uniform distribution

strain0 = wblinv(weibull_std, lambda, k) + theta; % Transform to Weibull
alpha = betainv(beta_std, alpha_a, alpha_b) * 10; % Beta scaled to [0, 10]

% Save unsorted data for energy calculation
strain0_neg_unsorted = -strain0;  % Convert to negative values
alpha_neg_unsorted = alpha;

% Cutoff values for energy calculation
x_cutoff_pos = 3.5e-3;
x_cutoff_neg = -7e-3;

% Calculate total energy for TENSION
W_total_pos_unsorted = zeros(n, 1);
f_peak_pos_unsorted = zeros(n, 1);
strain_peak_pos_unsorted = zeros(n, 1);
x_int_range_pos = linspace(0, x_cutoff_pos, 500);

for j = 1:n
    % Full envelope for peak detection
    f_int = E0_base * x_int_range_pos .* exp((1 - x_int_range_pos/strain0_pos_unsorted(j)) .* alpha_pos_unsorted(j));
    [f_peak_pos_unsorted(j), peak_idx] = max(f_int);
    strain_peak_pos_unsorted(j) = x_int_range_pos(peak_idx);
    % Effective total energy = elastic energy at activation + post-activation envelope area
    x_post = linspace(strain0_pos_unsorted(j), x_cutoff_pos, 400);
    f_post = E0_base * x_post .* exp((1 - x_post/strain0_pos_unsorted(j)) .* alpha_pos_unsorted(j));
    W_total_pos_unsorted(j) = 0.5 * E0_base * strain0_pos_unsorted(j)^2 + trapz(x_post, f_post);
end
% Sort by energy
[W_total_pos_base, sort_idx] = sort(W_total_pos_unsorted);
strain0_pos = strain0_pos_unsorted(sort_idx);
alpha_pos = alpha_pos_unsorted(sort_idx);
f_peak_pos_base = f_peak_pos_unsorted(sort_idx);
strain_peak_pos = strain_peak_pos_unsorted(sort_idx);

% Calculate total energy for COMPRESSION
W_total_neg_unsorted = zeros(n, 1);
x_int_range_neg = linspace(x_cutoff_neg, 0, 500);

for j = 1:n
    % Effective total energy = elastic energy at activation + post-activation envelope area
    x_post = linspace(x_cutoff_neg, strain0_neg_unsorted(j), 400);
    f_post = E0_base * x_post .* exp((1 - x_post/strain0_neg_unsorted(j)) .* alpha_neg_unsorted(j));
    W_total_neg_unsorted(j) = 0.5 * E0_base * strain0_neg_unsorted(j)^2 + abs(trapz(x_post, f_post));
end
% Sort by energy
[W_total_neg_base, sort_idx] = sort(W_total_neg_unsorted);
strain0_neg = strain0_neg_unsorted(sort_idx);
alpha_neg = alpha_neg_unsorted(sort_idx);


save('fiber_params_3d_T_girder_transverse.mat', ...
     'n', 'Ec0_base', ...
     'strain0_pos', 'alpha_pos', 'strain_peak_pos', ...
     'strain0_neg', 'alpha_neg', ...
     'f_peak_pos_base', 'W_total_pos_base', 'W_total_neg_base', ...
     'x_cutoff_pos', 'x_cutoff_neg');

%% Plot monotonic backbone curves
n_pts = 300;
u_ten = linspace(0, x_cutoff_pos, n_pts);
u_com = linspace(0, x_cutoff_neg, n_pts);

stress_ten = backbone(u_ten, E0_base, strain0_pos, alpha_pos);
stress_com = backbone(u_com, E0_base, strain0_neg, alpha_neg);

figure('Position', [100, 100, 1000, 420]);

subplot(1, 2, 1); hold on;
plot(u_ten, stress_ten, 'r-', 'LineWidth', 1.5);
grid on; box on;
xlabel('Strain (10^{-3})');
ylabel('Stress (MPa)');
title('Tension');
set(gca, 'XTick', 0:0.5e-3:x_cutoff_pos, ...
         'XTickLabel', arrayfun(@(x) sprintf('%.1f', x * 1e3), ...
         0:0.5e-3:x_cutoff_pos, 'UniformOutput', false));

subplot(1, 2, 2); hold on;
plot(u_com, stress_com, 'b-', 'LineWidth', 1.5);
grid on; box on;
xlabel('Strain (10^{-3})');
ylabel('Stress (MPa)');
title('Compression');
set(gca, 'XTick', x_cutoff_neg:1e-3:0, ...
         'XTickLabel', arrayfun(@(x) sprintf('%.0f', x * 1e3), ...
         x_cutoff_neg:1e-3:0, 'UniformOutput', false));

sgtitle('Monotonic backbone curves of the generated Lehman concrete material');

function stress_total = backbone(u, E0, strain0, alpha)
    n_fiber = length(strain0);
    n_pts = length(u);

    U = repmat(u(:)', n_fiber, 1);
    S = repmat(strain0(:), 1, n_pts);
    A = repmat(alpha(:), 1, n_pts);

    stress = E0 * U .* exp((1 - U ./ S) .* A);
    elastic_mask = abs(U) < abs(S);
    stress(elastic_mask) = E0 * U(elastic_mask);

    stress_total = sum(stress, 1);
end
