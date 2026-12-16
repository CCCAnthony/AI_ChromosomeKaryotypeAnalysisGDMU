#  -*- coding: utf-8 -*-
'''
Canny() 边缘检测步骤
Canny 边缘检测分为如下几个步骤：
步骤 1：去噪。噪声会影响边缘检测的准确性，因此首先要将噪声过滤掉。
步骤 2：计算梯度的幅度与方向。
步骤 3：非极大值抑制，即适当地让边缘“变瘦”。
步骤 4：确定边缘。使用双阈值算法确定最终的边缘信息。
'''

import cv2  # pip install opencv-python
import os
from PIL import Image
import numpy as np
import random
import FunctionTools


def GainGrayImage(path, save_path):  # 得到灰度图
    for filename in os.listdir(os.path.abspath(path)):
        if filename.endswith('.jpg'):
            img = Image.open(os.path.abspath(path) + '/' + filename)
            img_gray = img.convert('L')
            img_gray.save(save_path + '/' + '{}'.format(filename))


def convert(path, save, thesholdevalue):  # 将灰度图的灰度值转化为0或者255
    for filename in os.listdir(os.path.abspath(path)):
        img = cv2.imread(os.path.abspath(path) + '/' + '{}'.format(filename), 0)
        name = filename.split('/')[-1]
        save_path = os.path.join(save, name.replace('jpg', 'png'))
        w, h = np.shape(img)
        img_cp = img
        for i in range(w):
            for j in range(h):
                if img_cp[i][j] >= int(thesholdevalue):  # 去背景图背景设置为123 核型图背景设置为0
                    img_cp[i][j] = int(255)
                else:
                    img_cp[i][j] = int(0)
        cv2.imwrite(save_path, img_cp)


def Edge_Extract(root):  # 要求是二值图0或255
    img_root = os.path.join(root, 'gray_image_2')  # 修改为保存图像的文件名
    edge_root = os.path.join(root, 'img_edge')  # 结果输出文件c

    if not os.path.exists(edge_root):
        os.mkdir(edge_root)

    file_names = os.listdir(img_root)
    img_name = []

    for name in file_names:
        if not name.endswith('.png'):
            assert "This file %s is not PNG" % (name)
        img_name.append(os.path.join(img_root, name[:-4] + '.png'))

    index = 0
    for image in img_name:
        img = cv2.imread(image, 0)
        cv2.imwrite(edge_root + '/' + file_names[index], cv2.Canny(img, 32, 128))
        index += 1
    return 0


def GainThreeRandomNumber():  # 边缘选新颜色 rgb
    r = random.uniform(50, 200)
    g = random.uniform(50, 150)
    b = random.uniform(50, 200)
    return int(r), int(g), int(b)


def Transparent(folder_path):  # 黑色像素透明
    folder_path = os.path.abspath(folder_path)
    for filename in os.listdir(folder_path):
        img = cv2.imread(folder_path + '/' + filename)
        edge = cv2.Canny(img, 250, 255)
        cv2.imwrite(folder_path + '/' + filename, edge)
        ker = np.ones((2, 2))
        edge = cv2.dilate(edge, ker, iterations=1)
        cv2.imwrite(folder_path + '/' + filename, edge)

    for filename in os.listdir(folder_path):
        image = Image.open(folder_path + '/' + filename)
        image = image.convert('RGBA')

        # 获取像素
        pixels = image.getdata()
        r, g, b = GainThreeRandomNumber()
        # 创建一个新的像素列表，将黑色部分变为透明
        new_pixels = []
        for pixel in pixels:
            # 如果像素是黑色，则将其变为透明
            if pixel[:3] == (0, 0, 0):
                new_pixels.append((0, 0, 0, 0))
            elif pixel[:3] == (255, 255, 255):
                new_pixels.append((r, g, b, 255))
            else:
                new_pixels.append(pixel)
        # 跟新像素数据
        image.putdata(new_pixels)

        # 保存修改后的图像
        image.save(folder_path + '/' + filename)


# def convert_jpg_to_png(jpg_path):  # ipg转png
#     try:
#         image = Image.open(jpg_path)
#         image.save(jpg_path, 'PNG')
#     except Exception as e:
#         print(f"转换失败：{str(e)}")


def Edeg_Extract_2(transparent_image, origin_image, location, save_path):
    # 获取透明mask和染色体去背景图
    big_image = Image.open(origin_image)
    small_image = Image.open(transparent_image)

    # 保证是整形
    location = location.astype(int)

    # 计算斜框检测的中点偏移
    xmax = int(max(location[0], location[2], location[4], location[6]) / 2) * 2
    xmin = int(min(location[0], location[2], location[4], location[6]) / 2) * 2
    ymax = int(max(location[1], location[3], location[5], location[7]) / 2) * 2
    ymin = int(min(location[1], location[3], location[5], location[7]) / 2) * 2

    xc = int((xmax - xmin) / 2)
    yc = int((ymax - ymin) / 2)

    # 中点原图定位
    x = xc + xmin - 128
    y = yc + ymin - 128

    # 将透明mask粘贴到染色体去背景图上
    big_image.paste(small_image, (x, y), small_image)

    # 保存合成后的图片
    big_image.save(save_path)


def GainImageEdge(root, image, save_image, thresholdvalue):
    GainGrayImage(root + '/img_mask', root + '/gray_image_1')  # 得到灰度图 尺寸为256*256
    convert(root + '/gray_image_1', root + '/gray_image_2', thresholdvalue)  # 转化为二值图
    Edge_Extract(root)  # 获取二值图边缘
    Transparent(root + '/img_edge')  # 彩色化边缘
    # convert_jpg_to_png(image)  # jpg变png

    result_filename = []
    with open(root + '/theta/f4.txt', 'r') as f:  # 文件由斜框检测代码产生
        for line in f:
            result_filename.append(list(line.strip('\n').split(',')))

    result_location = []
    with open(root + '/theta/f2.txt', 'r') as f:
        for line in f:
            result_location.append(list(line.strip('\n').split(',')))

    result_location_numpy = np.array(result_location)

    for i in range(len(result_filename)):
        if i == 0:
            img_path = root + '/' + 'img_edge' + '/' + result_filename[i][0]
            img_path = img_path.replace('jpg', 'png')
            Edeg_Extract_2(img_path, image, result_location_numpy[i], save_image)
        elif i != 0:
            img_path = root + '/' + 'img_edge' + '/' + result_filename[i][0]
            img_path = img_path.replace('jpg', 'png')
            Edeg_Extract_2(img_path, save_image, result_location_numpy[i], save_image)

# root = os.path.abspath('5_WP')  # 修改为你对应的文件路径
# image = root + '/QuBeiJing_image/img_3.jpg'  # 注意使用png图(jpg图片会转换成png图)
# save_image = root + '/' + 'CHROMESOME_EDGE/image.png'
#
# path1 = os.path.abspath('Processed_1/img_out')  # mask图转移
# path2 = os.path.abspath('5_WP/img_mask')
# FunctionTools.CopyPictureToPath(path1, path2)
#
# path3 = os.path.abspath('Processed_1/test-JPEGImages')
# path4 = os.path.abspath('5_WP/QuBeiJing_image')
# FunctionTools.CopyPictureToPath(path3, path4)
# GainImageEdge(root, image, save_image, 123)
