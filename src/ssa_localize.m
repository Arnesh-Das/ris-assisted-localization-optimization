function [best_pos, num_evals] = ssa_localize(y, elems, lambda, lb, ub, S, T)
% SSA_LOCALIZE  Sparrow Search Algorithm (Xue & Shen, 2020) for UE localization.
%   Maximizes the matched-filter metric over the 2-D area [lb, ub].
%   S : number of sparrows (default 80), T : iterations (default 100).
%   Roles: producers (discoverers, 20%), scroungers (followers), and
%   scouts (20%, danger-aware). Greedy selection keeps the better of the
%   old and new position of every sparrow.
if nargin < 6, S = 80; end
if nargin < 7, T = 100; end
PD = 0.2;  SD = 0.2;  ST = 0.8;  alpha = 0.5;
nPD = round(PD*S);  nSD = round(SD*S);
tiny = 1e-12;

pop = lb + rand(S,2) .* (ub - lb);
f   = compute_metric(pop, elems, lambda, y);
num_evals = S;
[fbest, ib] = max(f);
best_pos = pop(ib,:);

for t = 1:T
    [f, order] = sort(f, 'descend');            % rank: best first
    pop = pop(order,:);
    Xbest = pop(1,:);   Xworst = pop(end,:);
    fg = f(1);          fw = f(end);
    new = pop;
    R2 = rand;                                  % alarm value

    % Producers
    for k = 1:nPD
        if R2 < ST
            new(k,:) = pop(k,:) * exp(-k / (alpha*T*rand + tiny));
        else
            new(k,:) = pop(k,:) + randn * [1 1];
        end
    end
    Xp = new(1,:);

    % Scroungers
    for k = nPD+1:S
        if k > S/2
            new(k,:) = randn * exp((Xworst - pop(k,:)) / k^2);
        else
            A = 2*(rand(1,2) > 0.5) - 1;        % random +/-1 vector
            new(k,:) = Xp + abs(pop(k,:) - Xp) .* A / 2;
        end
    end

    % Scouts (aware of danger)
    idx = randperm(S, nSD);
    for k = idx
        if f(k) < fg
            new(k,:) = Xbest + randn(1,2) .* abs(pop(k,:) - Xbest);
        else
            new(k,:) = pop(k,:) + (2*rand - 1) * (abs(pop(k,:) - Xworst) / ((f(k) - fw) + tiny));
        end
    end

    new = min(max(new, lb), ub);                % keep inside the area
    fn  = compute_metric(new, elems, lambda, y);
    num_evals = num_evals + S;

    better = fn > f;                            % greedy selection
    pop(better,:) = new(better,:);
    f(better)     = fn(better);

    [fm, im] = max(f);
    if fm > fbest
        fbest = fm;
        best_pos = pop(im,:);
    end
end
end
