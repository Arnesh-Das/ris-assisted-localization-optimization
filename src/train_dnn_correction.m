function [net, tr] = train_dnn_correction(X, Y)
% TRAIN_DNN_CORRECTION  Train a 3-hidden-layer DNN that predicts the SSA error.
%   X : M x 2 SSA position estimates, Y : M x 2 true UE positions.
%   The network input is the SSA estimate and the target is the correction
%   (true - SSA). Requires the Deep Learning (Neural Network) Toolbox.
net = fitnet([80 60 40], 'trainscg');
net.trainParam.epochs   = 1000;
net.trainParam.max_fail = 30;
net.divideParam.trainRatio = 0.8;
net.divideParam.valRatio   = 0.1;
net.divideParam.testRatio  = 0.1;
[net, tr] = train(net, X', (Y - X)');
end
