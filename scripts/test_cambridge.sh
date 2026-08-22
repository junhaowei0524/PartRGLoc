export PYTHONPATH="JamMa:$PYTHONPATH"


# scr-init+fgs-refine
CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc.py -m map/cambridge/GreatCourt \
    --cfg configs/partrgloc_cambridge.yaml --main_cfg_path JamMa/configs/jamma/outdoor/test.py \
    --scr_init results/init_pose/cambridge/GreatCourt/init_pose.txt

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc.py -m map/cambridge/KingsCollege \
    --cfg configs/partrgloc_cambridge.yaml --main_cfg_path JamMa/configs/jamma/outdoor/test.py \
    --scr_init results/init_pose/cambridge/KingsCollege/init_pose.txt

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc.py -m map/cambridge/OldHospital \
    --cfg configs/partrgloc_cambridge.yaml --main_cfg_path JamMa/configs/jamma/outdoor/test.py \
    --scr_init results/init_pose/cambridge/OldHospital/init_pose.txt

CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc.py -m map/cambridge/ShopFacade \
    --cfg configs/partrgloc_cambridge.yaml --main_cfg_path JamMa/configs/jamma/outdoor/test.py \
    --scr_init results/init_pose/cambridge/ShopFacade/init_pose.txt
#
CUDA_VISIBLE_DEVICES=0 python -W ignore partrgloc.py -m map/cambridge/StMarysChurch \
    --cfg configs/partrgloc_cambridge.yaml --main_cfg_path JamMa/configs/jamma/outdoor/test.py \
    --scr_init results/init_pose/cambridge/StMarysChurch/init_pose.txt
