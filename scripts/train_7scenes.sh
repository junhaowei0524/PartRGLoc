python train_fgs.py -s datasets/7scenes/chess -m map/7scenes/chess --iterations 30000 \
    --data_device cpu --train_detector -f sp -g fgs --images  ""

python train_fgs.py -s datasets/7scenes/fire -m map/7scenes/fire --iterations 30000 \
    --data_device cpu --train_detector -f sp -g fgs --images  ""

python train_fgs.py -s datasets/7scenes/heads -m map/7scenes/heads --iterations 30000 \
    --data_device cpu --train_detector -f sp -g fgs --images  ""

python train_fgs.py -s datasets/7scenes/office -m map/7scenes/office --iterations 30000 \
    --data_device cpu --train_detector -f sp -g fgs --images  ""

python train_fgs.py -s datasets/7scenes/pumpkin -m map/7scenes/pumpkin --iterations 30000 \
    --data_device cpu --train_detector -f sp -g fgs --images  ""

python train_fgs.py -s datasets/7scenes/redkitchen -m map/7scenes/redkitchen --iterations 30000 \
    --data_device cpu --train_detector -f sp -g fgs --images  ""

python train_fgs.py -s datasets/7scenes/stairs -m map/7scenes/stairs --iterations 30000 \
    --data_device cpu --train_detector -f sp -g fgs --images  ""
