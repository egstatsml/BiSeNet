
'''
NOTE: replace torchrun with torch.distributed.launch if you use older version of pytorch. I suggest you use the same version as I do since I have not tested compatibility with older version after updating.
'''


## bisenetv1 cityscapes
export CUDA_VISIBLE_DEVICES=0
NGPUS=1

# torchrun tools/train_amp_map.py --config ./configs/enet_camvid.py

# torchrun tools/train_amp_map.py --config ./configs/enet_city.py
#
#
# cfg_file=configs/bayes_enet_camvid.py
# torchrun --nproc_per_node=$NGPUS tools/train_amp.py --config $cfg_file --finetune-from ./res/enet_PIDNetCamVid_model_final.pth
#
# cfg_file=configs/bayes_enet_city.py
# torchrun --nproc_per_node=$NGPUS tools/train_amp.py --config $cfg_file --finetune-from ./res/enet_PIDNetCityScapes_model_final.pth
#
#
# # cfg_file=configs/bayes_bisenetv1_city.py
# # torchrun --nproc_per_node=$NGPUS tools/train_amp.py --config $cfg_file --finetune-from ./models/model_final_v1_city_new.pth
# #
# # cfg_file=configs/bayes_bisenetv2_city.py
# # torchrun --nproc_per_node=$NGPUS tools/train_amp.py --config $cfg_file --finetune-from ./models/model_final_v2_city.pth
#
# cfg_file=configs/bayes_pidnet_cityscapes.py
# NGPUS=1
# torchrun --nproc_per_node=$NGPUS tools/train_amp.py --config $cfg_file --finetune-from ./models/PIDNet_S_Cityscapes_val.pt
#
cfg_file=configs/bayes_ppliteseg_cityscapes.py
torchrun --nproc_per_node=$NGPUS tools/train_amp.py --config $cfg_file --finetune-from ./models/ppliteseg_cityscapes.pth

# cfg_file=configs/bayes_pplitesegb_cityscapes.py
# torchrun --nproc_per_node=$NGPUS tools/train_amp.py --config $cfg_file --finetune-from ./models/pplitesegb_cityscapes.pth
#
# ## bisenetv1 cocostuff
# cfg_file=configs/bayes_bisenetv1_coco.py
# torchrun --nproc_per_node=$NGPUS tools/train_amp.py --config $cfg_file --finetune-from ./models/model_final_v1_coco_new.pth
#
# bisenetv2 cocostuff
# cfg_file=configs/bayes_bisenetv2_coco.py
# torchrun --nproc_per_node=$NGPUS tools/train_amp.py --config $cfg_file --finetune-from ./models/model_final_v2_coco.pth
#
# ## bisenetv1 ade20k
# cfg_file=configs/bayes_bisenetv1_ade20k.py
# torchrun --nproc_per_node=$NGPUS tools/train_amp.py --config $cfg_file --finetune-from ./models/model_final_v1_ade20k.pth
#
# ## bisenetv2 ade20k
# cfg_file=configs/bayes_bisenetv2_ade20k.py
# torchrun --nproc_per_node=$NGPUS tools/train_amp.py --config $cfg_file --finetune-from ./models/model_final_v2_ade20k.pth


# cfg_file=configs/bayes_pidnet_cityscapes.py
# NGPUS=1
# torchrun --nproc_per_node=$NGPUS tools/train_amp.py --config $cfg_file --finetune-from ./models/PIDNet_S_Cityscapes_val.pt
