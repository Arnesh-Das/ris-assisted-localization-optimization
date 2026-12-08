function est_corr = apply_dnn_correction(net, est, lb, ub)
% APPLY_DNN_CORRECTION  Refine SSA estimates (K x 2) with the trained DNN.
est_corr = est + net(est')';
est_corr = min(max(est_corr, lb), ub);
end
