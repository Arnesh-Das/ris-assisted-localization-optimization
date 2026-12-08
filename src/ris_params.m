function P = ris_params(N)
% RIS_PARAMS  System parameters for the RIS-assisted localization simulation.
%   P = ris_params(N) returns a struct for an RIS with N reflecting elements.
%
%   Geometry (metres): BS at (0,0); RIS is a uniform linear array on the
%   horizontal line y = 10 centred at x = 10; the UE lies in front of the
%   RIS wall, in the region 0 <= x <= 20, 0 <= y <= 6 (at least 4 m from the RIS).
%
%   Two effects make the problem non-ideal (NLOS-like):
%     1) Multipath: scattered paths UE -> scatterer -> RIS (random per trial).
%     2) Model mismatch: the true RIS is slightly rotated/shifted compared
%        with the nominal geometry assumed by the estimator (installation
%        error). This gives a systematic, position-dependent bias that the
%        DNN stage is trained to compensate.

if nargin < 1, N = 64; end

P.c      = 3e8;
P.fc     = 3e9;
P.lambda = P.c / P.fc;            % 0.1 m

P.BS_pos  = [0 0];
P.RIS_pos = [10 10];
P.N       = N;

P.area_lb = [0 0];                % UE search / deployment area
P.area_ub = [20 6];

% Nominal element positions (what the estimator assumes), spacing lambda/2
x = ((0:N-1) - (N-1)/2) * P.lambda / 2;
P.elem_nominal = [P.RIS_pos(1) + x(:), P.RIS_pos(2) * ones(N,1)];

% True element positions: small rotation and offset (installation error)
P.tilt_deg = 2;
P.offset   = [0.25 -0.15];
th  = P.tilt_deg * pi / 180;
Rot = [cos(th) -sin(th); sin(th) cos(th)];
P.elem_true = (P.elem_nominal - P.RIS_pos) * Rot' + P.RIS_pos + P.offset;

% Multipath (NLOS) model
P.num_scatter = 3;                % scatterers per trial
P.kappa       = 0.3;              % total multipath amplitude relative to the RIS-UE path
end
