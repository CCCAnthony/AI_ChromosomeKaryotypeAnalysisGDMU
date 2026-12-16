def splituptxt(txt_path, new_txt_path):
    with open(txt_path, "r") as f:
        data = f.readlines()
        length = int(len(data) / 2)
        data = data[length:]
        f = open(new_txt_path, "w")
        f.writelines(data)
        f.close()


def splituptxt_f1(txt_path, new_txt_path):
    with open(txt_path, "r") as f:
        data = f.readlines()
        length = int(len(data) / 2)
        data = data[:length]
        f = open(new_txt_path, "w")
        f.writelines(data)
        f.close()


if __name__ == "__main__":
    splituptxt('../5_WP/theta/f1.txt', '../5_WP/theta/f2.txt')
    splituptxt_f1('../5_WP/theta/f1.txt', '../5_WP/theta/f3.txt')
