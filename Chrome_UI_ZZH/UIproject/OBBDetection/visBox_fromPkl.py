# 用于OBBDetection生成pkl文件中可视化box
import os
import os.path as osp
import numpy as np
import cv2
import matplotlib.pyplot as plt
import pickle
import glob
import math
import sys

from PyQt5.QtCore import QLibraryInfo

os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.location(
    QLibraryInfo.PluginsPath
)


def drawRect(img, quads):  # 目的是效果可视化
    for quad in quads:
        # print(quad)
        #         print(quad)
        quad_ = [int(q) for q in quad]
        x0n, y0n, x1n, y1n, x2n, y2n, x3n, y3n = quad_  # 每一条染色体框图 的座标
        cv2.line(img, (x0n, y0n), (x1n, y1n), (255, 0, 0), thickness=2, lineType=8)
        cv2.line(img, (x1n, y1n), (x2n, y2n), (0, 255, 0), thickness=2, lineType=8)
        cv2.line(img, (x2n, y2n), (x3n, y3n), (0, 0, 255), thickness=2, lineType=8)
        cv2.line(img, (x0n, y0n), (x3n, y3n), (0, 255, 0), thickness=2, lineType=8)
        print('{}, {}, {}, {}, {}, {}, {}, {}'.format(x0n, y0n, x1n, y1n, x2n, y2n, x3n, y3n))
        # print(x0n, ',', y0n, ',', x1n, ',', y1n, ',', x2n, ',', y2n, ',', x3n, ',', y3n)
    # img1 = img[:, :, ::-1]
    # fig = plt.figure(num='fig111111', figsize=(4, 8), dpi=75, facecolor='#FFFFFF', edgecolor='#0000FF')
    # plt.imshow(img)
    # plt.show()
    cv2.imwrite('{}.jpg'.format(img_name),img)


# 参考https://www.codenong.com/37912928/
def cropRect_c(img, quads, img_name, size, theta):
    # 图像名与斜框检测的座标
    name = []
    location = []
    # 把检测图里面的框都单独crop出来，并且画在白板中央
    # 填充区域外
    for i, quad in enumerate(quads):
        img_ = img.copy()
        fill_color = [255, 255, 255]
        quad_ = [int(q) for q in quad]
        x0n, y0n, x1n, y1n, x2n, y2n, x3n, y3n = quad_  # 斜框在染色体原图的坐标
        pts = np.array([[x0n, y0n], [x1n, y1n], [x2n, y2n], [x3n, y3n]], np.int32)  # 数据类型必须为 int32
        pts = pts.reshape((-1, 1, 2))
        stencil = np.zeros(img_.shape[:-1]).astype(np.uint8)  # 画板
        mask_value = 255
        cv2.fillPoly(stencil, [pts], mask_value)
        sel = stencil != mask_value  # select everything that is not mask_value
        img_[sel] = fill_color  # sel是bool
        # plt.figure(num='fig1', figsize=(4, 4), dpi=75, facecolor='#FFFFFF', edgecolor='#0000FF')
        # plt.imshow(img_)
        # plt.show()

        h, w, _ = img_.shape
        img_zero = 255 - np.zeros((3000, 3000, 3)).astype(np.uint8)
        # margin防止出现负数
        margin = 100
        img_zero[margin:margin + h, margin:margin + w, :] = img_[:]

        # 将obb的外接hbb求出来
        x_min = int(min(x0n, x1n, x2n, x3n) / 2) * 2
        y_min = int(min(y0n, y1n, y2n, y3n) / 2) * 2
        x_max = int(max(x0n, x1n, x2n, x3n) / 2) * 2
        y_max = int(max(y0n, y1n, y2n, y3n) / 2) * 2

        h_ = int((y_max - y_min) / 2)  # 中点
        w_ = int((x_max - x_min) / 2)

        # 创建白板
        figure = 255 - np.zeros((size, size, 3)).astype(np.uint8)
        #         c = [size/2,size/2]
        s = int(size / 2)

        figure[s - h_: s + h_, s - w_: s + w_, :] = img_zero[margin + y_min:margin + y_max,
                                                    margin + x_min:margin + x_max, :]

        # plt.figure(num='fig2', figsize=(4, 4), dpi=75, facecolor='#FFFFFF', edgecolor='#0000FF')
        # plt.imshow(img_zero[margin + y_min:margin + y_max, margin + x_min:margin + x_max, :])
        # plt.show()
        #
        # plt.figure(num='fig111111', figsize=(4, 4), dpi=75, facecolor='#FFFFFF', edgecolor='#0000FF')
        # plt.imshow(figure)
        # plt.show()
        name.append('{}.jpg'.format(img_name + '_' + str(i)))

        location.append(quad_)
        cv2.imwrite('../Processed_1/RESULTS/{}.jpg'.format(img_name + '_' + str(i)), figure)  # 保存图片

        print('{}.jpg'.format(img_name + '_' + str(i)), thetas[i])

    return name, location


def rbox_2_quad(rboxes, mode='xyxya', range_mode='180'):
    # range_mode代表角度范围

    if len(rboxes.shape) == 1:
        rboxes = rboxes[np.newaxis, :]
    if rboxes.shape[0] == 0:
        return rboxes
    quads = np.zeros((rboxes.shape[0], 8), dtype=np.float32)
    thetas = np.zeros((rboxes.shape[0]), dtype=np.float32)

    for i, rbox in enumerate(rboxes):
        if len(rbox != 0):
            if mode == 'xyxya':
                w = rbox[2] - rbox[0]
                h = rbox[3] - rbox[1]
                x = rbox[0] + 0.5 * w
                y = rbox[1] + 0.5 * h
                theta = rbox[4]
            elif mode == 'xywha':
                x = rbox[0]
                y = rbox[1]
                w = rbox[2]
                h = rbox[3]
                theta = rbox[4]

            if range_mode == '180':
                h_ = max(w, h)  # chang
                w_ = min(w, h)  # duan

                # opencv小于4.5
                #             if w_ == max(w_,h_):
                #                 t = t+180
                #             else:
                #                 t=t+90
                #                 print(theta)
                theta = (theta * 180) / math.pi + 90
                # opencv大于4.5
                if w == max(w, h):

                    theta = theta + 180 - 90
                else:
                    theta = theta + 90 - 90
                h = h_
                w = w_
            #             x = np.round(x)
            #             y = np.round(y)
            #             w = np.round(w)
            #             h = np.round(h)
            # cv2.boxpoints得到的点是顺时针的
            # boxPoints返回四个点顺序：右下→左下→左上→右上(顺时针)

            quads[i, :] = cv2.boxPoints(((x, y), (w, h), theta)).reshape((1, 8))
            thetas[i] = theta

    return quads, thetas


path = '../Weight/out.pkl'
img_dir = '../5_WP/test-JPEGImages/'

# 输出成.txt
out_path = '../5_WP/theta/'
out_name = 'f1'
output = sys.stdout
outputfile = open(out_path + out_name + '.txt', 'w')
sys.stdout = outputfile

# 预计24个类别
categories = [i for i in range(24)]
nums = [0 for _ in range(24)]
# cat_dict是类别计数字典
cat_dict = dict(zip(categories, nums))

# path = '../../_Predict/obb/faster_rcnn_orpn_r50_fpn_1x_wp_1.0/out.pkl'
# img_dir = '../../_DATASET/WP/JPEGImages/'
size = 256  # 自己设定图片大小
f = open(path, 'rb')
inf = pickle.load(f)
for info in inf['content']:
    img_name = info['filename']
    img_path = os.path.join(img_dir, img_name)
    # labels是这张图片里面的类别数
    labels = info['ann']['labels']
    # print(labels)
    for label in labels:
        cat_dict[label] += 1
    # print(cat_dict)
    rbox = info['ann']['bboxes']
    scores = info['ann']['scores']
    scores_index = np.where(scores > 0.5)
    rbox = rbox[scores_index]
    img = cv2.imread(img_path).copy()
    quad, thetas = rbox_2_quad(rbox, mode='xywha', range_mode='180')
    #     cropRect(img,quad,img_name.split('.')[0])
    # print(quad)
    # cropRect_c(img, quad, img_name.split('.')[0], size, thetas) # 王鹏师兄的原代码
    name, location = cropRect_c(img, quad, img_name.split('.')[0], size, thetas)

    for i in range(len(name)):
        print(name[i])

    # for i in range(len(location)):
    #     print(location[i])

    #     try:
    #         cropRect_c(img, quad, img_name.split('.')[0], size)
    #     except:
    # #         pass
    #         print('error in {}'.format(img_path))
    drawRect(img, quad)

#     img_name = info[]
#     img_path = 
#     bbox = info['ann']
