def splituptxt_f3(txt_path, new_txt_path):  # 前1/3内容
    with open(txt_path, "r") as f:
        data = f.readlines()
        splitsignal = int(len(data) / 3)
        data = data[:splitsignal]
        f = open(new_txt_path, "w")
        f.writelines(data)
        f.close()


def splituptxt_4(txt_path, new_txt_path):  # 中间1/3
    with open(txt_path, "r") as f:
        data = f.readlines()
        splitsignal_a = int(len(data) / 3)
        splitsignal_b = int(len(data) / 3) * 2
        data = data[splitsignal_a:splitsignal_b]
        f = open(new_txt_path, "w")
        f.writelines(data)
        f.close()


def splituptxt_f2(txt_path, new_txt_path):  # 后1/3内容
    with open(txt_path, "r") as f:
        data = f.readlines()
        splitsignal = int(len(data) / 3) * 2
        data = data[splitsignal:]
        f = open(new_txt_path, "w")
        f.writelines(data)
        f.close()


splituptxt_f3('../5_WP/theta/f1.txt', '../5_WP/theta/f3.txt')
splituptxt_f2('../5_WP/theta/f1.txt', '../5_WP/theta/f2.txt')
splituptxt_4('../5_WP/theta/f1.txt', '../5_WP/theta/f4.txt')
