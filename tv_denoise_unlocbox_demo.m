% tv_denoise_unlocbox_demo.m
% Image denoising with Total Variation regularization using UNLocBoX
% Adjust the path to your UNLocBoX installation before running:
% addpath(genpath('chemin/vers/unlocbox'))

% Load example image (cameraman is usually available in MATLAB)
im = double(imread('cameraman.tif'));
im = im(1:256,1:256); % ensure reasonable size

% Add Gaussian noise
sigma = 20;
noisy = im + sigma * randn(size(im));

lambda = 0.12; % TV regularization weight (tune)

% Define fidelity f(x) = 0.5 * ||x - noisy||^2
f.eval = @(x) 0.5 * norm(x(:) - noisy(:))^2;
f.grad = @(x) (x - noisy);
f.beta = 1; % gradient Lipschitz of 0.5||x-noisy||^2 is 1

% Define g via prox_tv
% prox_tv expects gamma scaled parameter, signature prox_TV(x, gamma, param)
g.prox = @(x, T) prox_tv(x, lambda * T);
g.eval = @(x) 0; % optional (not needed by solver)

param.gamma = 1; % safe step-size here (depends on f.beta)
param.maxit = 300;
param.tol = 1e-4;
param.verbose = 1;

x0 = noisy;

% Solve
[sol, info] = solvep(x0, {f, g}, param);

fprintf('\nDenoising finished. Iterations: %d, Time: %g s\n', info.iter, info.time);

% Display results
figure;
subplot(1,3,1); imshow(uint8(im)); title('Original');
subplot(1,3,2); imshow(uint8(noisy)); title('Noisy');
subplot(1,3,3); imshow(uint8(sol)); title('Denoised (UNLocBoX)');
