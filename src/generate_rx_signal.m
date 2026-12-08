function y = generate_rx_signal(ue_pos, snr_dB, P, num_snapshots)
% GENERATE_RX_SIGNAL  Received RIS-element observations for a UE position.
%   y = generate_rx_signal(ue_pos, snr_dB, P, L) returns an N x 1 vector.
%   The BS-RIS link is static and assumed known, so its phase is removed
%   and the observation is the RIS-UE phase pattern (true, mismatched
%   geometry) + static multipath + complex Gaussian noise.
%   SNR is per element relative to the unit-amplitude RIS-UE path.
%   L noisy snapshots of the same channel are averaged.
if nargin < 4, num_snapshots = 1; end
N = P.N;

% Direct RIS-UE path (true geometry)
a = ris_steering(ue_pos, P.elem_true, P.lambda).';       % N x 1

% Static multipath: UE -> scatterer -> RIS element
mp = zeros(N,1);
for k = 1:P.num_scatter
    s  = 20 * rand(1,2);                                 % random scatterer in the 20 x 20 m room
    d  = sqrt(sum((P.elem_true - s).^2, 2)) + norm(ue_pos - s);
    mp = mp + (P.kappa/sqrt(P.num_scatter)) * exp(1j*2*pi*rand) * exp(-1j*2*pi*d/P.lambda);
end

% Noise
noise_var = 10^(-snr_dB/10);
noise = sqrt(noise_var/2) * (randn(N,num_snapshots) + 1j*randn(N,num_snapshots));

y = mean((a + mp) + noise, 2);
end
