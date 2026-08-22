export PYTHONPATH="JamMa:$PYTHONPATH"

## scr-init+fgs-refine
python  partrgloc.py -m map/7scenes/chess \
--cfg configs/partrgloc_7scenes.yaml --main_cfg_path JamMa/configs/jamma/indoor/test.py \
--scr_init results/init_pose/7scenes/chess/init_pose.txt

 python  partrgloc.py -m map/7scenes/fire \
--cfg configs/partrgloc_7scenes.yaml --main_cfg_path JamMa/configs/jamma/indoor/test.py \
--scr_init results/init_pose/7scenes/fire/init_pose.txt

 python ignore partrgloc.py -m map/7scenes/heads \
--cfg configs/partrgloc_7scenes.yaml --main_cfg_path JamMa/configs/jamma/indoor/test.py \
--scr_init results/init_pose/7scenes/heads/init_pose.txt

 python  partrgloc.py -m map/7scenes/office \
--cfg configs/partrgloc_7scenes.yaml --main_cfg_path JamMa/configs/jamma/indoor/test.py \
--scr_init results/init_pose/7scenes/office/init_pose.txt

python  partrgloc.py -m map/7scenes/pumpkin \
--cfg configs/partrgloc_7scenes.yaml --main_cfg_path JamMa/configs/jamma/indoor/test.py \
--scr_init results/init_pose/7scenes/pumpkin/init_pose.txt

python partrgloc.py -m map/7scenes/redkitchen \
--cfg configs/partrgloc_7scenes.yaml --main_cfg_path JamMa/configs/jamma/indoor/test.py \
--scr_init results/init_pose/7scenes/redkitchen/init_pose.txt

python partrgloc.py -m map/7scenes/stairs \
--cfg configs/partrgloc_7scenes.yaml --main_cfg_path JamMa/configs/jamma/indoor/test.py \
--scr_init results/init_pose/7scenes/stairs/init_pose.txt

