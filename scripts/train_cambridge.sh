

python train_fgs.py  -s datasets/cambridge/GreatCourt -m map/cambridge/GreatCourt -r 1  -f sp -g fgs --iterations 30000 \
  --data_device cpu --train_detector --densify_grad_threshold 0.0004 --images "processed" --position_lr_init 0.000016 --scaling_lr 0.001

python train_fgs.py  -s datasets/cambridge/KingsCollege -m map/cambridge/KingsCollege -r 1  -f sp -g fgs --iterations 30000 \
  --data_device cpu --train_detector --densify_grad_threshold 0.0004 --images "processed" --position_lr_init 0.000016 --scaling_lr 0.001

python train_fgs.py  -s datasets/cambridge/OldHospital -m map/cambridge/OldHospital -r 1  -f sp -g fgs --iterations 30000 \
  --data_device cpu --train_detector --densify_grad_threshold 0.0004 --images "processed" --position_lr_init 0.000016 --scaling_lr 0.001

python train_fgs.py  -s datasets/cambridge/ShopFacade -m map/cambridge/ShopFacade -r 1  -f sp -g fgs --iterations 30000 \
  --data_device cpu --train_detector --densify_grad_threshold 0.0004 --images "processed" --position_lr_init 0.000016 --scaling_lr 0.001

python train_fgs.py  -s datasets/cambridge/StMarysChurch -m map/cambridge/StMarysChurch -r 1  -f sp -g fgs --iterations 30000 \
  --data_device cpu --train_detector --densify_grad_threshold 0.0004 --images "processed" --position_lr_init 0.000016 --scaling_lr 0.001