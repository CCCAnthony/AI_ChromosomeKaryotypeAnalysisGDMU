# STFPM-Paddle

train:

python train.py train --mvtec_ad dataset300 --category class1 --epochs 100 --seed 42

test:

python val.py --mvtec_ad dataset300 --category class1 --checkpoint snapshots300/class1/best.pth.tar

### 第四步：预测
这里需要指定单张图片路径image_path以及保存预测结果路径save_path，会在生成预测结果predict.png

python predict.py --checkpoint snapshots/class1/best.pth.tar --image_path/home/hk/wangxin/anomaly/STFPM-Paddle/dataset/class1/test/1/1_06.jpg --save_path=predict.jpg


result:
权重：model_56_98.91141141141141.pth (/home/hk/wangxin/5k_valid/anomaly/model/） 300>>300
train:
python train.py train --mvtec_ad dataset300 --category class1 --epochs 100 --seed 42
test:
python val.py --mvtec_ad dataset300 --category class1 --checkpoint snapshots300/class1/best.pth.tar


