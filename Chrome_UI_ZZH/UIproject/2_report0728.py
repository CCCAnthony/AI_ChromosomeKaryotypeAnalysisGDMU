'''
20230727 放入报告的图是去除了上下左右空白的图，如不是，要先清除空白
'''
import time

import cv2
import os
import numpy as np



def GetFileList(path, file_type):
    filelist = []
    for filename in os.listdir(path):
        # print(os.path.splitext(filename)[1])
        # print(file_type)
        if os.path.splitext(filename)[1] == file_type:
            filelist.append(filename)
    return filelist


def Getidx(number):
    if number > 9 and number < 23:
        return 2
    else:
        return 1


def Gettext(number):
    if number < 23:
        return str(number)
    elif number == 23:
        return 'X'
    elif number == 24:
        return 'Y'


def Gethw(path1, e, a):
    ht, wt = ([] for i in range(2))
    for i in range(a[0], a[1] + 1, 1):
        path = path1 + str(i) + '/'
        files = GetFileList(path, '.jpg')
        if (len(files) != 0):  # 正常
            for j in range(len(files)):
                img = cv2.imread(path1 + str(i) + '/' + files[j])
                ht.append(img.shape[0])
                wt.append(img.shape[1])
        else:  # 目录为空
            ht.append(30)
            wt.append(60)
        if e == 0 and i == 3:  # 3号后加一个空白
            ht.append(30)
            wt.append(60)
        if e == 2 and i == 15:  # 15号后加一个空白
            ht.append(30)
            wt.append(60)
        if e == 3 and i == 20:  # 20号后加一个空白
            ht.append(30)
            wt.append(30)
        if e == 3 and i == 22:  # 22号后加一个空白
            ht.append(30)
            wt.append(30)
    return max(ht), sum(wt)


def putpic(path, img_out1, e1, e2, w_start1, h_stop1, wis1, wib1, font):
    #    w_start1 = 0
    for i in range(e1, e2 + 1, 1):
        path = path1 + str(i) + '/'
        files = GetFileList(path, '.jpg')
        x1 = w_start1
        if len(files) != 0:
            for f in range(len(files)):
                img = cv2.imread(path + files[f], 0)
                img_out1[h_stop1 - img.shape[0]:h_stop1, w_start1:w_start1 + img.shape[1]] = img
                w_start1 += wis1 + img.shape[1]

            x2 = w_start1
            cv2.putText(img_out1, Gettext(i), (int((x1 + x2) / 2 - wis1 * Getidx(i)), h_stop1 + 30), font, 0.8,
                        (0, 0, 0), 2)
            cv2.line(img_out1, (x1 - wis1, h_stop1 + 5), (x2, h_stop1 + 5), (0, 0, 0), 2)

            w_start1 += wib1 - wis1
        else:
            w_start1 += 60
            x2 = w_start1
            cv2.putText(img_out1, Gettext(i), (int((x1 + x2) / 2 - wis1 * Getidx(i)), h_stop1 + 30), font, 0.8,
                        (0, 0, 0), 2)
            cv2.line(img_out1, (x1, h_stop1 + 5), (x2, h_stop1 + 5), (0, 0, 0), 2)
            w_start1 += wib1
        if i == 3 or i == 15:
            w_start1 += 60 + wib1
        if i == 20 or i == 22:
            w_start1 += 30 + wib1
    return img_out1


font = cv2.FONT_HERSHEY_COMPLEX
path1 = './out_2/'
clss = [[1, 5], [6, 12], [13, 18], [19, 24]]
num_wib = [5, 6, 6, 7]
height, width = (900, 1200)
img_out = np.ones((height, width), np.uint8) * 255
max_h, sum_w = [], []
for e in range(4):
    a, b = Gethw(path1, e, clss[e])
    max_h.append(a)
    sum_w.append(b)

num_wis = []
for e in range(4):
    wis = 1  # w_start
    for i in range(clss[e][0], clss[e][1] + 1, 1):
        path = path1 + str(i) + '/'
        files = GetFileList(path, '.jpg')
        wis += len(files) - 1
    num_wis.append(wis)

hib = int((height - sum(max_h)) / 4)
wib, wis, w_start = [], [], []
c = 10
for e in range(4):
    a = int((width - sum_w[e]) / (c * num_wib[e] + num_wis[e]))
    wib.append(c * a)
    wis.append(a)
    w_start.append(width - sum_w[e] - wib[e] * num_wib[e] - wis[e] * num_wis[e])
# print(w_start)
h_stop = [0, 0, 0, 0]
for e in range(4):
    if e == 0:
        h_stop[e] = int(hib / 4) + max_h[e]
    else:
        h_stop[e] = h_stop[e - 1] + hib + max_h[e]

for e in range(4):
    try:
        img_out = putpic(path1, img_out, clss[e][0], clss[e][1], min(w_start), h_stop[e], wis[e], wib[e], font)
    except:
        continue
#cv2.imwrite('./HeXingFenXiTu/{}.jpg'.format(time.asctime()), img_out)
cv2.imwrite('./HeXingFenXiTu/1.jpg'.format(time.asctime()), img_out)