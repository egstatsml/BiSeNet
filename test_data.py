from configs import set_cfg_from_file
from lib.data import get_data_loader

import numpy as np
import matplotlib.pyplot as plt


cfg = set_cfg_from_file("./configs/bayes_pidnet_cityscapes.py")
dl = get_data_loader(cfg, mode='val')


cfg.dataset = "CityScapes"
cfg.im_root ='/home/ethan/hdd/ethan/data/cityscapes/'
dl2 = get_data_loader(cfg, mode='val')

iter1 = iter(dl)
iter2 = iter(dl2)
sample1 = next(iter1)
sample2 = next(iter2)
sample1 = next(iter1)
sample2 = next(iter2)

print(sample1[0].shape)
print(sample2[0].shape)

print(sample1[0].shape)
print(sample2[0].shape)

print(sample1[0])
print(sample2[0])

print('here')
print(sample2[0].shape)

im1 = sample1[0].squeeze().numpy().transpose((1, 2, 0))
im2 = sample2[0].squeeze().numpy().transpose((1, 2, 0))


print(im1.shape)
print(im2.shape)
fig, axs = plt.subplots(1, 2)

def scale(data):
     return (data - np.min(data)) / (np.max(data) - np.min(data))
 
axs[0].imshow(scale(im1))
axs[1].imshow(scale(im2))
plt.savefig('plottest.png')


print(np.sum(sample1[1].numpy() == 255))
print(np.sum(sample2[1].numpy() == 255))
