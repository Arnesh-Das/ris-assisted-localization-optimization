function [est_grid, est_ssa, n_grid, n_ssa] = run_trial(ue, snr_dB, P, L, do_grid)
% RUN_TRIAL  One localization trial: simulate the received signal, then
% estimate the UE position with SSA (and optionally grid search). The
% estimators assume the nominal RIS geometry.
if nargin < 4, L = 1; end
if nargin < 5, do_grid = true; end
y = generate_rx_signal(ue, snr_dB, P, L);
[est_ssa, n_ssa] = ssa_localize(y, P.elem_nominal, P.lambda, P.area_lb, P.area_ub);
if do_grid
    [est_grid, n_grid] = grid_search_localize(y, P.elem_nominal, P.lambda, P.area_lb, P.area_ub);
else
    est_grid = [NaN NaN];  n_grid = 0;
end
end
