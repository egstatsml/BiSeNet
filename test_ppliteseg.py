#!/usr/bin/env python3


from super_gradients.training import models
from super_gradients.common.object_names import Models
import torch
from tools.format_state import ppliteseg_supergradients_to_mine

from lib.models.ppliteseg import PPLiteSegT, PPLiteSegB

# net = models.get(Models.PP_LITE_T_SEG50, num_classes=19)
# state = torch.load('models/average_model.pth', map_location='cpu')
# state = format_state_params(state, 'ppliteseg')
# msg = net.load_state_dict(state, strict=True)

net = PPLiteSegB(19)
state = torch.load('models/original_pplitesegb_cityscapes.pth', map_location='cpu')
state = ppliteseg_supergradients_to_mine(state)
msg = net.load_state_dict(state, strict=True)
torch.save(state, 'models/pplitesegb_cityscapes.pth')
