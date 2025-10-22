% lasso_unlocbox_demo.m
% LASSO (sparse recovery) using UNLocBoX (Forward-Backward / FISTA)
% Adjust the path to your UNLocBoX installation before running:
% addpath(genpath('chemin/vers/unlocbox'))

rng(0);
n = 200;   % number of measurements
p = 500;   % signal dimension
k = 10;    % sparsity level

A = randn(n,p);
x_true = zeros(p,1);
idx = randperm(p,k);
x_true(idx(1:k)) = randn(k,1);

sigma = 0.01;
y = A*x_true + sigma*randn(n,1);

lambda = 0.1; % regularization parameter (tune)

% Define the smooth term f(x) = 0.5 * ||A x - y||^2
f.eval = @(x) 0.5 * norm(A*x - y)^2;
f.grad = @(x) A'*(A*x - y);
f.beta = norm(A)^2; % Lipschitz constant (||A||_2^2)

% Define the non-smooth term g(x) = lambda * ||x||_1 via its proximal operator
g.eval = @(x) lambda * norm(x,1);
g.prox = @(x, T) prox_l1(x, lambda * T);

% Algorithm parameters
param.gamma = 1 / f.beta;   % step-size (1/beta is safe for forward-backward)
param.maxit = 500;
param.tol = 1e-6;
param.verbose = 1;

x0 = zeros(p,1);

% Solve the problem
[sol, info, objective] = solvep(x0, {f, g}, param);

fprintf('\nRelative error  ||sol - x_true|| / ||x_true|| = %g\n', norm(sol - x_true)/norm(x_true));

% (Optional) compare supports
support_recovered = find(abs(sol) > 1e-3);
fprintf('Recovered support (indices): ');
disp(support_recovered);

% Plot (requires statistics toolbox / or basic plots)
figure;
subplot(3,1,1); stem(x_true); title('x\_true (ground truth)');
subplot(3,1,2); stem(sol); title('sol (recovered)');
subplot(3,1,3); plot(objective); title('Objective history');
