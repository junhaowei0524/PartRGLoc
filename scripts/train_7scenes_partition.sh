python train_fgs_partition.py -s datasets/7scenes/chess -m map/7scenes_p4/chess --iterations 30000 \
  --cluster_path partition/7scenes/chess --data_device cpu --train_detector -f sp -g fgs --images  "" --block_num 4

python train_fgs_partition.py -s datasets/7scenes/fire -m map/7scenes_c4/fire --iterations 30000 \
  --cluster_path partition/7scenes/fire --data_device cpu --train_detector -f sp -g fgs --images  "" --block_num 4

python train_fgs_partition.py -s datasets/7scenes/heads -m map/7scenes_c4/heads --iterations 30000 \
  --cluster_path partition/7scenes/heads --data_device cpu --train_detector -f sp -g fgs --images  "" --block_num 4

python train_fgs_partition.py -s datasets/7scenes/office -m map/7scenes_c4/office --iterations 30000 \
  --cluster_path partition/7scenes/office --data_device cpu --train_detector -f sp -g fgs --images  "" --block_num 4

python train_fgs_partition.py -s datasets/7scenes/pumpkin -m map/7scenes_c4/pumpkin --iterations 30000 \
  --cluster_path partition/7scenes/pumpkin --data_device cpu --train_detector -f sp -g fgs --images  "" --block_num 4

python train_fgs_partition.py -s datasets/7scenes/redkitchen -m map/7scenes_c4/redkitchen --iterations 30000 \
  --cluster_path partition/7scenes/redkitchen --data_device cpu --train_detector -f sp -g fgs --images  "" --block_num 4

python train_fgs_partition.py -s datasets/7scenes/stairs -m map/7scenes_c4/stairs --iterations 30000 \
  --cluster_path partition/7scenes/stairs --data_device cpu --train_detector -f sp -g fgs --images  "" --block_num 4
