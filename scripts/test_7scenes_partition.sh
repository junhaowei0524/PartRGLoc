export PYTHONPATH="JamMa:$PYTHONPATH"

## scr-init-partition+fgs-refine-partition
CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc_partition.py -m map/7scenes_p4/chess \
    --scr_init results/init_pose/7scenes/chess/init_pose_p4.txt \
    --cluster_path partition/7scenes/chess --cfg configs/partrgloc_7scenes.yaml \
    --main_cfg_path JamMa/configs/jamma/indoor/test.py --block_num 4

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc_partition.py -m map/7scenes_p4/fire \
    --scr_init results/init_pose/7scenes/fire/init_pose_p4.txt \
    --cluster_path partition/7scenes/fire --cfg configs/partrgloc_7scenes.yaml \
    --main_cfg_path JamMa/configs/jamma/indoor/test.py --block_num 4

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc_partition.py -m map/7scenes_p4/heads \
    --scr_init results/init_pose/7scenes/heads/init_pose_p4.txt \
    --cluster_path partition/7scenes/heads --cfg configs/partrgloc_7scenes.yaml \
    --main_cfg_path JamMa/configs/jamma/indoor/test.py --block_num 4

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc_partition.py -m map/7scenes_p4/office \
    --scr_init results/init_pose/7scenes/office/init_pose_p4.txt \
    --cluster_path partition/7scenes/office --cfg configs/partrgloc_7scenes.yaml \
    --main_cfg_path JamMa/configs/jamma/indoor/test.py --block_num 4

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc_partition.py -m map/7scenes_p4/pumpkin \
    --scr_init results/init_pose/7scenes/pumpkin/init_pose_p4.txt \
    --cluster_path partition/7scenes/pumpkin --cfg configs/partrgloc_7scenes.yaml \
    --main_cfg_path JamMa/configs/jamma/indoor/test.py --block_num 4

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc_partition.py -m map/7scenes_p4/redkitchen \
    --scr_init results/init_pose/7scenes/redkitchen/init_pose_p4.txt \
    --cluster_path partition/7scenes/redkitchen --cfg configs/partrgloc_7scenes.yaml \
    --main_cfg_path JamMa/configs/jamma/indoor/test.py --block_num 4

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc_partition.py -m map/7scenes_p4/stairs \
    --scr_init results/init_pose/7scenes/stairs/init_pose_p4.txt \
    --cluster_path partition/7scenes/stairs --cfg configs/partrgloc_7scenes.yaml \
    --main_cfg_path JamMa/configs/jamma/indoor/test.py --block_num 4
