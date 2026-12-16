'''
将已经分类好的染色体单条按报告的形式放进图里，下面标号
图的尺寸不能小于900*1000，一般是912*1256
'''
import cv2
import Mycode
import numpy as np


def bs_w(path, start, stop):  # 输入每行dna起始类别数
    bw = stop - start + 1
    sw = 0
    h1 = []
    w1 = []
    nums = 0
    for k in range(start, stop + 1):
        files = Mycode.GetFileList(path + str(k) + '/', '.jpg')
        for l in range(len(files)):
            file = path + str(k) + '/' + files[l]
            img = cv2.imread(file, 0)
            h1.append(img.shape[0])
            w1.append(img.shape[1])
        nums += (l + 1)
        sw += len(files) - 1
    h = max(h1)
    w = sum(w1)
    return bw, sw, h, w, nums  # 返回每行大间隔数bw、小间隔数sw、每行最高、每行总净宽、所有染色体条数


def put_text(number, files):
    if number == 23:
        puttext = 'X'
    elif number == 24:
        puttext = 'Y'
    else:
        puttext = str(number)
    return puttext


path = './out_1/'
img_file = './HeXingFenXiTu/out0.jpg'
clss = [[1, 5], [6, 12], [13, 18], [19, 24]]
img_out = np.zeros((912, 1256), np.uint8)
img_out.fill(255)

itl_sw = 5  # 横向小间隔
itls_bw = []  # 横向大间隔
bhs = []  # 每行最大高度，列表
for i in range(4):
    a = bs_w(path, clss[i][0], clss[i][1])  # 每行大间隔数bw、小间隔数sw、每行最高、每行总净宽、所有染色体条数
    itls_bw.append(int((img_out.shape[1] - a[3] - a[1] * itl_sw) / a[0]))  # 横向大间隔，列表
    bhs.append(a[2])  # 每行最大高度，列表
itl_h = int((img_out.shape[0] - sum(bhs)) / 5)  # 纵向每行间距，初始为0

st_w = 0  # 每行每号染色体的起点，动态变
stop_h = 0  # 每行下方对齐点，动态变
for e in range(4):
    st_w = int(itls_bw[e] / 2)  # 每行每号染色体的起点，动态变
    if e == 0:
        stop_h = stop_h + bhs[e] + int(itl_h / 2)  # 每行下方对齐点
    else:
        stop_h = stop_h + bhs[e] + itl_h  # 每行下方对齐点
    for m in range(clss[e][0], clss[e][1] + 1):
        files = Mycode.GetFileList(path + str(m) + '/', '.jpg')
        x = st_w  # 字符的位置
        for i in range(len(files)):
            img = cv2.imread(path + str(m) + '/' + files[i], 0)
            h1, w1 = img.shape
            print(h1, w1)
            st_h = stop_h - h1
            img_out[st_h:stop_h, st_w:(st_w + w1)] = img
            st_w = st_w + itl_sw + w1
        x += int((st_w - w1 - x) / 2)
        st_w = st_w + itls_bw[e]
        pt = put_text(m, files)
        if m < 10:
            cv2.putText(img_out, pt, (x, stop_h + 40), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 0), 2)
        else:
            cv2.putText(img_out, pt, (x - 5, stop_h + 40), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 0), 2)

cv2.imwrite(img_file, img_out)
