import platform
import subprocess
import os

# 获取当前操作系统的信息并转换为小写
current_platform = platform.platform().lower()

print(f"当前操作系统: {current_platform}")

subprocess.Popen(['xdg-open', os.path.abspath('./history')])