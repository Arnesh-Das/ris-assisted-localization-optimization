function [est, num_evals] = grid_search_localize(y, elems, lambda, lb, ub, step)
% GRID_SEARCH_LOCALIZE  Exhaustive grid search over the UE area (baseline).
if nargin < 6, step = 0.1; end
[X, Y] = meshgrid(lb(1):step:ub(1), lb(2):step:ub(2));
pos = [X(:), Y(:)];
f = compute_metric(pos, elems, lambda, y);
[~, idx] = max(f);
est = pos(idx, :);
num_evals = size(pos, 1);
end
