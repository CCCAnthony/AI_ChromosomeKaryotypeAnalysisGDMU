import os
import shutil

path = './WORKDIR'


# 删除一个文件夹下的所有所有文件
def del_file(path):
    ls = os.listdir(path)
    for i in ls:
        c_path = os.path.join(path, i)
        if os.path.isdir(c_path):  # 如果是文件夹那么递归调用一下
            del_file(c_path)
        else:  # 如果是一个文件那么直接删除
            os.remove(c_path)
    print('文件已经清空完成')


# for dir_name in os.listdir(path):  # 清理子文件的1-24单条染色体
#     # assert dir_name.split('_')[0] == 'img', f'{dir_name} is not a img_set'  # 如果是单挑染色体图像的文件夹才处理
#     # del_file(path + '/' + '{}'.format(dir_name) + '/' + 'Chromesomes')
#     try:
#         if dir_name.split('_')[0] == 'img':
#             del_file(path + '/' + '{}'.format(dir_name) + '/' + 'Chromesomes')
#         else:
#             print(f'{dir_name} is not a img_set')
#     except:
#         print('the image had not processed')

# list = ['1','2','3','4','5','6','7','8','9','10','11','12','13','14','15']

numbers = list(range(24, 25))

for item in numbers:  # 分配染色体
    img_list = os.listdir(path + '/' + str(item))  # 找到1号文件夹
    for img in img_list:  # 从1号文件夹的每一张图片进行操作
        print(img)
        # if item == '23':
        #    new_name = 'X' + '_' + img.split('_')[1] + '_' + img.split('_')[2] + '_' + img.split('_')[3]  # 重命名
        # elif item == '24':
        new_name = 'Y' + '_' + img.split('_')[1] + '_' + img.split('_')[2] + '_' + img.split('_')[3]  # 重命名
        # else:
        # new_name = img.split('a')[0] + img.split('a')[1]
        print(f'{new_name} is renamed!')
        o_img_path = os.path.abspath(path + '/' + str(item) + '/' + img)
        p_img_path = os.path.abspath(
            path + '/' + '{}_{}'.format(img.split('_')[1], img.split('_')[2]) + '/Chromesomes/' + new_name)
        print(f'{o_img_path} will be copyed to {p_img_path}')
        shutil.copyfile(o_img_path, p_img_path)
        print(f'{new_name} is porcessed!')
