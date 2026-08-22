

CUDA_VISIBLE_DEVICES=0 python train_fgs_partition.py  -s datasets/cambridge/GreatCourt -m map/cambridge_c4/GreatCourt -r 1  \
    -f sp -g fgs --iterations 30000 --cluster_path partition/cambridge/GreatCourt --data_device cpu --train_detector \
    --densify_grad_threshold 0.0004 --images "processed" --position_lr_init 0.000016 --scaling_lr 0.001 --block_num 4

CUDA_VISIBLE_DEVICES=0 python train_fgs_partition.py  -s datasets/cambridge/KingsCollege -m map/cambridge_c4/KingsCollege -r 1  \
    -f sp -g fgs --iterations 30000 --cluster_path partition/cambridge/KingsCollege --data_device cpu --train_detector \
    --densify_grad_threshold 0.0004 --images "processed" --position_lr_init 0.000016 --scaling_lr 0.001 --block_num 4

CUDA_VISIBLE_DEVICES=0 python train_fgs_partition.py  -s datasets/cambridge/OldHospital -m map/cambridge_c4/OldHospital -r 1  \
    -f sp -g fgs --iterations 30000 --cluster_path partition/cambridge/OldHospital --data_device cpu --train_detector \
    --densify_grad_threshold 0.0004 --images "processed" --position_lr_init 0.000016 --scaling_lr 0.001 --block_num 4

CUDA_VISIBLE_DEVICES=0 python train_fgs_partition.py  -s datasets/cambridge/ShopFacade -m map/cambridge_c4/ShopFacade -r 1  \
    -f sp -g fgs --iterations 30000 --cluster_path partition/cambridge/ShopFacade --data_device cpu --train_detector \
    --densify_grad_threshold 0.0004 --images "processed" --position_lr_init 0.000016 --scaling_lr 0.001 --block_num 4

CUDA_VISIBLE_DEVICES=0 python train_fgs_partition.py  -s datasets/cambridge/StMarysChurch -m map/cambridge_c4/StMarysChurch -r 1  \
    -f sp -g fgs --iterations 30000 --cluster_path partition/cambridge/StMarysChurch --data_device cpu --train_detector \
    --densify_grad_threshold 0.0004 --images "processed" --position_lr_init 0.000016 --scaling_lr 0.001 --block_num 4
