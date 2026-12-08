function A = ris_steering(pos, elems, lambda)
% RIS_STEERING  Spherical-wave phase response between positions and RIS elements.
%   pos   : S x 2 candidate positions (m)
%   elems : N x 2 RIS element positions (m)
%   A     : S x N matrix, A(s,n) = exp(-j*2*pi*|pos_s - elem_n|/lambda)
dx = pos(:,1) - elems(:,1).';
dy = pos(:,2) - elems(:,2).';
A  = exp(-1j * 2*pi * sqrt(dx.^2 + dy.^2) / lambda);
end
