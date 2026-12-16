# -*- coding: utf-8 -*-
"""
如果染色体图片是300*300之类的大图，要先去除上下左右的空白
"""
import os
import numpy as np
import cv2
import skimage.morphology as sm


def MKD(path):  # 判断目录是否存在，若不存在则新建目录,各级目录一起创建，返回当前以下全部路径
    if not os.path.exists(path):
        os.makedirs(path)  #
    return path


def GetPathList(path):  # 获取文件夹下所有的子目录
    cate = []
    for x in os.listdir(path):
        if os.path.isdir(path + x):
            cate.append(x)
    return cate


def GetFileList(path, file_type):  # 获取文件夹下所有file_type后缀的文件名字，含后缀名
    filelist = []
    for filename in os.listdir(path):
        if os.path.splitext(filename)[1] == file_type:
            filelist.append(filename)
    return filelist


def Vseg(img, n, we):  # 纵向切割
    for i in range(n, we):
        if img[:, i].mean() < 255:
            break
    for j in range(i, we):
        if img[:, j].mean() == 255:
            break
    if j != i:
        return i, j
    else:
        return 0, 0


def Hseg(img_data, m, he):  # 横向切割
    for i in range(m, he):
        if img_data[i, :].mean() < 255:
            break
    for j in range(i, he):
        if img_data[j, :].mean() == 255:
            break
    if j == i:
        return 0, 0
    else:
        return i, j


def erose(img, k):  # 腐蚀获取mask
    h_line = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]])
    v_line = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]])
    for i in range(k):
        img = sm.erosion(img, h_line)
    for i in range(int(k)):
        img = sm.erosion(img, v_line)
    img = 255 * (img > 200)
    return img


def HVseg(img_file):  # 获取去除空白后的图
    img1 = cv2.imread(img_file, 0)
    h, w = img1.shape
    img = erose(img1, 10)
    w1 = w2 = h1 = h2 = 0
    w1, w2 = Vseg(img, w2, w)
    if w2 > w1:
        h1, h2 = Hseg(img, h2, h)
        if h2 > h1:
            return img1[h1:h2, w1:w2]


path = './out_1/'
save_path = './out_2/'
paths = GetPathList(path)
for path1 in paths:
    files = GetFileList(path + path1 + '/', '.jpg')
    # print(path1, len(files))
    if len(files) == 0:
        MKD(save_path + path1 + '/')
    else:
        for file in files:
            cv2.imwrite(MKD(save_path + path1 + '/') + file, HVseg(path + path1 + '/' + file))
