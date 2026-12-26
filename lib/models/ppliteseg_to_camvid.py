#!/usr/bin/env python3

# this script will create new base weights for ppliteseg from
# the cityscapes model that can be finetuned
import os
os.environ['PYTHONPATH'] = '/home/ethan/code/BiSeNet'
import sys
sys.path.insert(0, '.')
from lib.models.ppliteseg import PPLiteSegT, PPLiteSegB
import torch

if __name__ == '__main__':
    # load in the weights
    model = PPLiteSegT(19, aux_mode='train')
    loaded_state = torch.load('models/ppliteseg_cityscapes.pth', map_location='cpu')
    # remove the params for seg_head.conv_out.weight
    # del loaded_state['seg_head.conv_out.weight']
    model.load_state_dict(loaded_state, strict=True)
    model.seg_head.conv_out =  torch.nn.Conv2d(32, 11, kernel_size=1, bias=False)
    # now save this model state dict
    torch.save(model.state_dict(), 'models/ppliteseg_camvid.pth')
