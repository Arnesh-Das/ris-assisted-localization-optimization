%% RIS-ASSISTED LOCALIZATION WITH SSA + DNN CORRECTION
%  Course project: Wireless Mobile Communication
%
%  Pipeline
%    1) Single-UE demo: grid search vs SSA
%    2) DNN training: learns the systematic error of SSA estimates
%    3) RMSE vs SNR: grid search, SSA, SSA + DNN
%    4) CDF of localization error
%    5) RMSE vs number of RIS elements
%    6) RMSE vs number of snapshots
%
%  Requirements: MATLAB with the Deep Learning (Neural Network) Toolbox.
%  Figures are saved in the "results" folder next to this script.
%  Runtime is a few minutes (mostly DNN data generation).

clc; clear; close all;
rng(2026);                                    % reproducible results

out_dir = fullfile(fileparts(mfilename('fullpath')), 'results');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

P = ris_params(64);
true_UE = [12 1];

num_train      = 6000;                        % DNN training samples
retrain_dnn    = true;                        % false: load trained_dnn.mat
trials_snr     = 100;                         % trials per SNR point
trials_cdf     = 200;
trials_sweep   = 60;
SNR_dB         = 0:5:30;
snr_cdf        = 10;

%% 1) Single-UE demo -------------------------------------------------------
y = generate_rx_signal(true_UE, 10, P, 1);
[est_grid, n_grid] = grid_search_localize(y, P.elem_nominal, P.lambda, P.area_lb, P.area_ub);
[est_ssa,  n_ssa ] = ssa_localize(y, P.elem_nominal, P.lambda, P.area_lb, P.area_ub);

fprintf('True UE position : (%.2f, %.2f)\n', true_UE(1), true_UE(2));
fprintf('Grid estimate    : (%.2f, %.2f)  error %.2f m  [%d metric evaluations]\n', ...
        est_grid(1), est_grid(2), norm(est_grid - true_UE), n_grid);
fprintf('SSA estimate     : (%.2f, %.2f)  error %.2f m  [%d metric evaluations]\n', ...
        est_ssa(1), est_ssa(2), norm(est_ssa - true_UE), n_ssa);

fig = figure; hold on; grid on;
plot(true_UE(1), true_UE(2), 'ro', 'MarkerSize', 10, 'LineWidth', 2);
plot(est_grid(1), est_grid(2), 'bx', 'MarkerSize', 10, 'LineWidth', 2);
plot(est_ssa(1),  est_ssa(2),  'mo', 'MarkerSize', 12, 'LineWidth', 2);
plot(P.BS_pos(1), P.BS_pos(2), 'ks', 'MarkerSize', 10, 'LineWidth', 2);
plot(P.elem_nominal([1 end],1), P.elem_nominal([1 end],2), 'g-', 'LineWidth', 4);
xlabel('X (m)'); ylabel('Y (m)');
title('RIS Localization using Grid Search vs SSA (SNR = 10 dB)');
legend('True UE', 'Grid Estimate', 'SSA Estimate', 'BS', 'RIS');
axis([0 20 0 12]);
saveas(fig, fullfile(out_dir, 'localization_grid_vs_ssa.png'));

%% 2) DNN training ---------------------------------------------------------
%  Training pairs: (SSA estimate, true position) for random UE positions
%  and random SNR in [0, 30] dB.
dnn_file = fullfile(fileparts(mfilename('fullpath')), 'trained_dnn.mat');

if retrain_dnn || ~exist(dnn_file, 'file')
    fprintf('Generating %d DNN training samples...\n', num_train);
    X_train = zeros(num_train, 2);            % SSA estimates
    Y_train = zeros(num_train, 2);            % true positions
    for n = 1:num_train
        ue  = P.area_lb + rand(1,2) .* (P.area_ub - P.area_lb);
        snr = 30 * rand;
        [~, X_train(n,:)] = run_trial(ue, snr, P, 1, false);
        Y_train(n,:) = ue;
    end

    fprintf('Training DNN...\n');
    [net, tr] = train_dnn_correction(X_train, Y_train);
    save(dnn_file, 'net');

    % Held-out test samples (never used for training or validation)
    te = tr.testInd;
    e_ssa_te = sqrt(mean(sum((X_train(te,:) - Y_train(te,:)).^2, 2)));
    X_corr   = apply_dnn_correction(net, X_train(te,:), P.area_lb, P.area_ub);
    e_dnn_te = sqrt(mean(sum((X_corr - Y_train(te,:)).^2, 2)));
    fprintf('DNN test-set RMSE: SSA %.3f m -> SSA+DNN %.3f m\n', e_ssa_te, e_dnn_te);
else
    S_ = load(dnn_file, 'net');  net = S_.net;
end

%% 3) RMSE vs SNR ----------------------------------------------------------
rmse_grid = zeros(numel(SNR_dB), 1);
rmse_ssa  = zeros(numel(SNR_dB), 1);
rmse_dnn  = zeros(numel(SNR_dB), 1);

for s = 1:numel(SNR_dB)
    eg = zeros(trials_snr,1);  es = eg;  ed = eg;
    for t = 1:trials_snr
        ue = P.area_lb + rand(1,2) .* (P.area_ub - P.area_lb);
        [pg, ps_] = run_trial(ue, SNR_dB(s), P, 1, true);
        pd = apply_dnn_correction(net, ps_, P.area_lb, P.area_ub);
        eg(t) = norm(pg  - ue);
        es(t) = norm(ps_ - ue);
        ed(t) = norm(pd  - ue);
    end
    rmse_grid(s) = sqrt(mean(eg.^2));
    rmse_ssa(s)  = sqrt(mean(es.^2));
    rmse_dnn(s)  = sqrt(mean(ed.^2));
    fprintf('SNR %2d dB | RMSE grid %.3f | SSA %.3f | SSA+DNN %.3f m\n', ...
            SNR_dB(s), rmse_grid(s), rmse_ssa(s), rmse_dnn(s));
end

fig = figure;
plot(SNR_dB, rmse_grid, '-o', 'LineWidth', 2); hold on;
plot(SNR_dB, rmse_ssa,  '-s', 'LineWidth', 2);
plot(SNR_dB, rmse_dnn,  '-^', 'LineWidth', 2);
grid on; xlabel('SNR (dB)'); ylabel('RMSE (m)');
title('Localization RMSE vs SNR');
legend('Grid Search', 'SSA', 'SSA + DNN');
saveas(fig, fullfile(out_dir, 'rmse_vs_snr.png'));

fprintf('Metric evaluations per localization: grid %d, SSA %d (%.1fx fewer)\n', ...
        n_grid, n_ssa, n_grid / n_ssa);

%% 4) CDF of localization error (SNR = snr_cdf dB) -------------------------
eg = zeros(trials_cdf,1);  es = eg;  ed = eg;
for t = 1:trials_cdf
    ue = P.area_lb + rand(1,2) .* (P.area_ub - P.area_lb);
    [pg, ps_] = run_trial(ue, snr_cdf, P, 1, true);
    pd = apply_dnn_correction(net, ps_, P.area_lb, P.area_ub);
    eg(t) = norm(pg - ue);  es(t) = norm(ps_ - ue);  ed(t) = norm(pd - ue);
end

fig = figure; hold on; grid on;
cdf_x = (1:trials_cdf) / trials_cdf;
stairs(sort(eg), cdf_x, 'LineWidth', 2);
stairs(sort(es), cdf_x, 'LineWidth', 2);
stairs(sort(ed), cdf_x, 'LineWidth', 2);
xlabel('Localization Error (m)'); ylabel('CDF');
title(sprintf('CDF of Localization Error (SNR = %d dB)', snr_cdf));
legend('Grid Search', 'SSA', 'SSA + DNN', 'Location', 'southeast');
saveas(fig, fullfile(out_dir, 'error_cdf.png'));

%% 5) RMSE vs number of RIS elements (SNR = 10 dB) -------------------------
%  The DNN is trained for N = 64, so only grid search and SSA are compared.
N_list = [8 16 32 64 128];
rg = zeros(numel(N_list),1);  rs = rg;
for k = 1:numel(N_list)
    Pk = ris_params(N_list(k));
    eg = zeros(trials_sweep,1);  es = eg;
    for t = 1:trials_sweep
        ue = Pk.area_lb + rand(1,2) .* (Pk.area_ub - Pk.area_lb);
        [pg, ps_] = run_trial(ue, 10, Pk, 1, true);
        eg(t) = norm(pg - ue);  es(t) = norm(ps_ - ue);
    end
    rg(k) = sqrt(mean(eg.^2));  rs(k) = sqrt(mean(es.^2));
    fprintf('N = %3d | RMSE grid %.3f | SSA %.3f m\n', N_list(k), rg(k), rs(k));
end

fig = figure;
plot(N_list, rg, '-o', 'LineWidth', 2); hold on;
plot(N_list, rs, '-s', 'LineWidth', 2);
grid on; xlabel('Number of RIS Elements'); ylabel('RMSE (m)');
title('Localization RMSE vs RIS Elements (SNR = 10 dB)');
legend('Grid Search', 'SSA');
saveas(fig, fullfile(out_dir, 'rmse_vs_ris_elements.png'));

%% 6) RMSE vs number of snapshots (SNR = 0 dB) -----------------------------
L_list = [1 2 5 10 20 50];
rg = zeros(numel(L_list),1);  rs = rg;
for k = 1:numel(L_list)
    eg = zeros(trials_sweep,1);  es = eg;
    for t = 1:trials_sweep
        ue = P.area_lb + rand(1,2) .* (P.area_ub - P.area_lb);
        [pg, ps_] = run_trial(ue, 0, P, L_list(k), true);
        eg(t) = norm(pg - ue);  es(t) = norm(ps_ - ue);
    end
    rg(k) = sqrt(mean(eg.^2));  rs(k) = sqrt(mean(es.^2));
    fprintf('L = %2d | RMSE grid %.3f | SSA %.3f m\n', L_list(k), rg(k), rs(k));
end

fig = figure;
plot(L_list, rg, '-o', 'LineWidth', 2); hold on;
plot(L_list, rs, '-s', 'LineWidth', 2);
grid on; xlabel('Number of Snapshots'); ylabel('RMSE (m)');
title('Localization RMSE vs Number of Snapshots (SNR = 0 dB)');
legend('Grid Search', 'SSA');
saveas(fig, fullfile(out_dir, 'rmse_vs_snapshots.png'));
