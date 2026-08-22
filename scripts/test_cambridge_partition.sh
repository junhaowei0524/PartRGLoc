export PYTHONPATH="JamMa:$PYTHONPATH"


CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc_partition.py -m map/cambridge_c4/GreatCourt \
    --scr_init results/init_pose/cambridge/GreatCourt/init_pose_p4.txt \
    --cluster_path partition/cambridge/GreatCourt --cfg configs/partrgloc_cambridge.yaml \
    --main_cfg_path JamMa/configs/jamma/outdoor/test.py --block_num 4

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc_partition.py -m map/cambridge_c4/KingsCollege \
    --scr_init results/init_pose/cambridge/KingsCollege/init_pose_p4.txt \
    --cluster_path partition/cambridge/KingsCollege --cfg configs/partrgloc_cambridge.yaml \
    --main_cfg_path JamMa/configs/jamma/outdoor/test.py --block_num 4

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc_partition.py -m map/cambridge_c4/OldHospital \
    --scr_init results/init_pose/cambridge/OldHospital/init_pose_p4.txt \
    --cluster_path partition/cambridge/OldHospital --cfg configs/partrgloc_cambridge.yaml \
    --main_cfg_path JamMa/configs/jamma/outdoor/test.py --block_num 4

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc_partition.py -m map/cambridge_c4/ShopFacade \
    --scr_init results/init_pose/cambridge/ShopFacade/init_pose_p4.txt \
    --cluster_path partition/cambridge/ShopFacade --cfg configs/partrgloc_cambridge.yaml \
    --main_cfg_path JamMa/configs/jamma/outdoor/test.py --block_num 4

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc_partition.py -m map/cambridge_c4/StMarysChurch \
    --scr_init results/init_pose/cambridge/StMarysChurch/init_pose_p4.txt \
    --cluster_path partition/cambridge/StMarysChurch --cfg configs/partrgloc_cambridge.yaml \
    --main_cfg_path JamMa/configs/jamma/outdoor/test.py --block_num 4



