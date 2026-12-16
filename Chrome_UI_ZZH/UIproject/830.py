import os
import FunctionTools

# path_1 = './Chromesome_Dataset'
# path_O = './WORKDIR'
# min_number = 4001
# max_number = 4500
# copy_folder = path_1 + '/' + '{}_{}'.format(min_number, max_number)

# 指定文件夹路径
folder_path = './WORKDIR'


def del_file(path):
    ls = os.listdir(path)
    for i in ls:
        c_path = os.path.join(path, i)
        if os.path.isdir(c_path):  # 如果是文件夹那么递归调用一下
            del_file(c_path)
        else:  # 如果是一个文件那么直接删除
            os.remove(c_path)
    print('文件已经清空完成')


def delete_folders_with_few_files(path):
    for folder_name in os.listdir(path):
        folder_path = os.path.join(path, folder_name)
        print(folder_path)
        if os.path.isdir(folder_path):
            file_count = len(os.listdir(folder_path))
            if file_count < 3:
                del_file(folder_path)
                print('removed')



# if not os.path.exists(path_1):
#     os.mkdir(path_1)
#
# if not os.path.exists(copy_folder):
#     os.mkdir(copy_folder)
#
# for filename in os.listdir(path_O):
#     # assert filename.split('_')[0] == 'img', f'{filename} is not a img_set'
#     if filename.split('_')[0] == 'img':
#         if int(filename.split('_')[1]) <= max_number and int(filename.split('_')[1]) >= min_number:
#             print(filename)
#             copy_folder_1 = path_1 + '/' + '{}_{}'.format(min_number, max_number) + '/' + filename
#             FunctionTools.copy_folder_content_path(path_O + '/' + filename, copy_folder_1)
#             print(f'{filename} has done!')

# 删除文件数少于3个的子文件夹
delete_folders_with_few_files(folder_path)
