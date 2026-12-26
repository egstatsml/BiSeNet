#!/usr/bin/env python3

# this script will create new base weights for ppliteseg from
# the cityscapes model that can be finetuned
import os
os.environ['PYTHONPATH'] = '/home/ethan/code/BiSeNet'
import sys
sys.path.insert(0, '.')
from lib.models.bisenetv1 import BiSeNetV1
import torch

if __name__ == '__main__':
    # load in the weights
    model = BiSeNetV1(19, aux_mode='train')
    loaded_state = torch.load('models/model_final_v1_city_new.pth', map_location='cpu')
    # remove the params for seg_head.conv_out.weight
    # del loaded_state['seg_head.conv_out.weight']
    model.load_state_dict(loaded_state, strict=True)
    model.conv_out.conv_out = torch.nn.Conv2d(256, 11, kernel_size=1, bias=True)
    model.conv_out16.conv_out = torch.nn.Conv2d(64, 11, kernel_size=1, bias=True)
    model.conv_out32.conv_out = torch.nn.Conv2d(64, 11, kernel_size=1, bias=True)
    # now save this model state dict
    torch.save(model.state_dict(), 'models/bisenetv1_camvid.pth')
