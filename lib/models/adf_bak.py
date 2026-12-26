import torch
from torch import nn
from torch.nn import functional as F

import numpy as np

import time


class ADFSoftmax(nn.Module):
    def __init__(self, dim=1, min_variance=1e-4):
        super(ADFSoftmax, self).__init__()
        self.dim = dim
        self.min_variance = min_variance

    def keep_variance(self, x):
        return torch.clamp(x, min=self.min_variance, max=32000)
        # return x + self.min_variance


    # def forward(self, features_mean, features_variance, eps=1e-5):
    #     """Softmax function applied to a multivariate Gaussian distribution.
    #     It works under the assumption that features_mean and features_variance
    #     are the parameters of a the indepent gaussians that contribute to the
    #     multivariate gaussian.
    #     Mean and variance of the log-normal distribution are computed following
    #     https://en.wikipedia.org/wiki/Log-normal_distribution."""
    #     # make sure the minumum variance is present
    #     features_variance = self.keep_variance(features_variance)
    #     log_gaussian_mean = features_mean + 0.5 * features_variance
    #     log_gaussian_variance = 2 * log_gaussian_mean

    #     log_gaussian_mean = torch.exp(log_gaussian_mean)
    #     log_gaussian_variance = torch.exp(log_gaussian_variance)
    #     log_gaussian_variance = log_gaussian_variance*(torch.exp(features_variance)-1)

    #     constant = torch.sum(log_gaussian_mean, dim=self.dim) + eps
    #     constant = constant.unsqueeze(self.dim)
    #     outputs_mean = log_gaussian_mean/constant
    #     outputs_variance = log_gaussian_variance/(constant**2)

    #     # again make sure output variance is kept
    #     outputs_variance = self.keep_variance(outputs_variance)
    #     return outputs_mean, outputs_variance

    # def squeeze(self, x, s=24, b=0, k=1.0):
    #     # https://math.stackexchange.com/questions/3720511/how-can-i-scale-a-sigmoid-curve-to-fit-the-criteria-i-would-like
    #     return s / (1 +  torch.exp(-k * x + b/2)) - s/2
    #     # return b / (1 +  (x - b) - 5.29831)

    def squeeze(self, x, s=24, b=10, k=1.0):
        return s / (1 +  torch.exp(-k * x + b/2))

        
    def forward(self, features_mean, features_variance, eps=1e-3):
        """Softmax function applied to a multivariate Gaussian distribution.
        It works under the assumption that features_mean and features_variance
        are the parameters of a the indepent gaussians that contribute to the
        multivariate gaussian.
        Mean and variance of the log-normal distribution are computed following
        https://en.wikipedia.org/wiki/Log-normal_distribution."""
        # make sure the minumum variance is present
        # import time
        # time.sleep(10)
        # print(features_variance)
        features_variance = self.keep_variance(features_variance)
        # print(np.sum(features_variance.cpu().numpy() < 0))
        log_gaussian_mean = features_mean + 0.5 * features_variance
        htanh = torch.nn.Hardtanh(min_val=0, max_val=15)

        # log_gaussian_var = features_mean / torch.max(features_mean) + 0.5 * features_variance
        # log_gaussian_var = htanh(features_mean) + 0.5 * features_variance
        log_gaussian_var = features_mean + 0.5 * features_variance

        # log_gaussian_variance = 2.0 * log_gaussian_mean
        # want to avoid overflow, so will subtract by the maximum value
        # This won't affect the output, since this will essentially be applied to
        # the softmax operator, which is invariant to scalar shifts
        log_gaussian_variance = 2.0 * log_gaussian_var
        print('log mean')
        print(torch.max(log_gaussian_mean))
        print(torch.min(log_gaussian_mean))
        # time.sleep(10)
        log_gaussian_mean = torch.exp(log_gaussian_mean - 10)#torch.max(log_gaussian_mean))

        
        # log_gaussian_mean = torch.exp(log_gaussian_mean)
        # log_gaussian_variance = 2 * (htanh(features_mean) + 0.5 * features_variance)

        # exponent = torch.nn.functional.relu6(log_gaussian_variance)
        # log_gaussian_variance = self.squeeze(log_gaussian_variance, s=60, k=0.075)
        # print(torch.max(log_gaussian_variance))
        
        # time.sleep(10)
        # exponent = htanh(log_gaussian_variance)
        # exponent = htanh(self.squeeze(log_gaussian_variance, s=10, b=15, k=0.5))
        # exponent = htanh(self.squeeze(log_gaussian_variance, s=10, b=15, k=0.5))

        
        exponent = log_gaussian_variance
        # exponent = torch.clamp(exponent, max=16)
        exponent = torch.clamp(exponent, max=6)
        # exponent = exponent - torch.max(exponent)
        # exponent = F.sigmoid(exponent)
        # exponent = exponent - torch.max(exponent)

        log_gaussian_variance = torch.exp(exponent) * (torch.exp(features_variance) - 1)
        # log_gaussian_variance = self.squeeze(log_gaussian_variance)
        # log_gaussian_variance = htanh(log_gaussian_variance)
                                             
        # # log_gaussian_variance = log_gaussian_variance / torch.max(log_gaussian_variance)
        # log_gaussian_variance = htanh(log_gaussian_variance)
        # log_gaussian_variance = log_gaussian_variance * 1e-6
        # now find the mean and variance of the denominator of the softmax
        denominator_mean = torch.sum(log_gaussian_mean, dim=self.dim, keepdim=True)
        denominator_variance = torch.sum(log_gaussian_variance, dim=self.dim, keepdim=True)
        # now approximate the mean and variance of this using taylor expansion approx.
        outputs_mean = log_gaussian_mean / (denominator_mean + eps)
        print(features_mean.shape)
        print(denominator_mean.shape)
        
        # for i in range(0, outputs_mean.shape[0]):
        #     print(f'out_mean {i} max = {np.max(outputs_mean[:, i, :, :])}')
        # print(denominator_variance)
        # print(denominator_variance.shape)
        # print(log_gaussian_variance)
        # print(np.sum(log_gaussian_variance.cpu().numpy() < 0))
        # print(np.sum(denominator_variance.cpu().numpy() < 0))
        # print(np.sum(( log_gaussian_variance + denominator_variance).cpu().numpy() < 0))
        # time.sleep(10 )
        outputs_variance = outputs_mean * torch.sqrt(log_gaussian_variance + denominator_variance + eps)
        
        # outputs_variance = outputs_mean * torch.sqrt(log_gaussian_variance  + denominator_variance + eps)
        # outputs_variance = outputs_mean * torch.sqrt(log_gaussian_variance / log_gaussian_mean + denominator_variance / denominator_mean + eps)
        
        # outputs_variance = (outputs_mean ** 2.0) * (log_gaussian_variance / log_gaussian_mean + denominator_variance / denominator_mean + eps)

        
        print(torch.max(log_gaussian_variance + denominator_variance + eps))
        # time.sleep(10)
        print(torch.mean(log_gaussian_variance))
        print(torch.mean(denominator_variance))
        # print(log_gaussian_variance)
        print(torch.mean(features_variance))
        print(torch.max(features_variance))
        print(torch.min(features_variance))
        print(torch.max(features_mean))
        print(torch.mean(features_mean))
        print(torch.min(features_mean))
        # print(log_gaussian_variance)
        print(torch.sum(torch.isnan(log_gaussian_variance)))
        print(torch.sum(torch.isnan(denominator_variance)))
        print(torch.sum(torch.isnan(outputs_variance)))
        print(torch.sum(torch.isnan(log_gaussian_mean)))
        print(torch.sum(torch.isnan(log_gaussian_variance + denominator_variance + eps)))
        print(torch.sum(torch.isnan(outputs_mean)))

        print('here')
        print(features_variance)
        print('var max')
        print(torch.max(features_variance))
        print(torch.max(denominator_variance))
        print(torch.max(log_gaussian_variance))
        print(torch.max(log_gaussian_mean))

        print('log_gaussian_variance')
        print(log_gaussian_variance)

        print('log_gaussian_mean')

        print(log_gaussian_mean)
        # time.sleep(10)
        print(torch.max(log_gaussian_variance + denominator_variance + eps))
        print(log_gaussian_variance + denominator_variance + eps)
        print(torch.max(log_gaussian_variance + denominator_variance + eps))
        print(torch.mean(log_gaussian_variance + denominator_variance + eps))
        print(torch.min(log_gaussian_variance + denominator_variance + eps))
        # print(torch.sqrt(log_gaussian_variance + denominator_variance + eps))
        # constant = torch.sum(log_gaussian_mean, dim=self.dim) + eps
        # constant = constant.unsqueeze(self.dim)
        # outputs_mean = log_gaussian_mean/constant
        # outputs_variance = log_gaussian_variance/(constant**2)
        # again make sure output variance is kept
        # outputs_variance = self.keep_variance(outputs_variance)
        print('here')
        print(torch.max(outputs_mean))
        # time.sleep(10)
        return outputs_mean, outputs_variance
