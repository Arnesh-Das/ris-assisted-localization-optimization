function f = compute_metric(pos, elems, lambda, y)
% COMPUTE_METRIC  Matched-filter (maximum-likelihood) localization metric.
%   pos : S x 2 candidate positions; y : N x 1 observation.
%   f   : S x 1, f(s) = |a(pos_s)' * y| / N, where a is the nominal
%         spherical-wave steering vector. Larger is better.
A = ris_steering(pos, elems, lambda);     % S x N
f = abs(conj(A) * y) / numel(y);
end
