#!/usr/bin/env python3

# this script will create new base weights for ppliteseg from
# the cityscapes model that can be finetuned
import os
os.environ['PYTHONPATH'] = '/home/ethan/code/BiSeNet'
import sys
sys.path.insert(0, '.')
from lib.models.bisenetv2 import BiSeNetV2
import torch

if __name__ == '__main__':
    # load in the weights
    model = BiSeNetV2(19, aux_mode='train')
    loaded_state = torch.load('models/model_init_swag_v2_city.pth', map_location='cpu')
    # remove the params for seg_head.conv_out.weight
    # del loaded_state['seg_head.conv_out.weight']
    model.load_state_dict(loaded_state, strict=True)
    # 128, 1024
    model.head.conv_out = torch.nn.Conv2d(1024, 11, 1, 1, 0,  bias=True)
    model.aux2.conv_out = torch.nn.Conv2d(16, 11, 1, 1, 0,  bias=True)
    model.aux3.conv_out = torch.nn.Conv2d(64, 11, 1, 1, 0,  bias=True)
    model.aux4.conv_out = torch.nn.Conv2d(256, 11, 1, 1, 0, bias=True)
    model.aux5_4.conv_out = torch.nn.Conv2d(1024, 11, 1, 1, 0,   bias=True)
    # now save this model state dict
    torch.save(model.state_dict(), 'models/bisenetv2_camvid.pth')
