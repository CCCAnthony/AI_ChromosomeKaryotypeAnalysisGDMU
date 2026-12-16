import os
import cv2
import math
from scipy import ndimage
from math import *
import numpy as np


def GetFileList(path, file_type):
    filelist = []
    for filename in os.listdir(path):
        if os.path.splitext(filename)[1] == file_type:
            filelist.append(filename)
    return filelist


def img_rotate(img, degree):  # 旋转任意角度
    h, w = img.shape[:2]
    radians = float(degree / 180 * pi)
    h_New = int(w * fabs(sin((radians))) + h * fabs(cos((radians))))
    w_New = int(h * fabs(sin((radians))) + w * fabs(cos((radians))))
    matRotation = cv2.getRotationMatrix2D((w / 2, h / 2), degree, 1)
    matRotation[0, 2] += (w_New - w) / 2
    matRotation[1, 2] += (h_New - h) / 2
    img_Rot = cv2.warpAffine(img, matRotation, (w_New, h_New), borderValue=(255, 255, 255))
    return img_Rot


path1 = './Processed_1/final/'
path2 = './Processed_1/out_single_chromesome/'
img_files = GetFileList(path1, '.jpg')
degree = np.loadtxt('./5_WP/theta/f3.txt', usecols=1)

l = len(img_files[0])
for file in img_files:
    file_A = file.split('_')
    # print(file_A)
    file_B = file_A[-1].split('.')
    # print(file_B)
    Picture_number = file_B[0]
    # print(Picture_number)
    # if (len(file) - l) == 0:
    #     a = file[-5:-4]
    # else:
    #     a = file[-6:-4]
    img1 = cv2.imread(path1 + file, 0)
    img2 = img_rotate(img1, degree[int(Picture_number)])
    cv2.imwrite(path2 + file, img2)
