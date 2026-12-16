import shutil
import torch
import tkinter as tk
from tkinter import filedialog


def folder():  # 选择文件夹
    root = tk.Tk()
    root.withdraw()
    folder_path = filedialog.askdirectory()



