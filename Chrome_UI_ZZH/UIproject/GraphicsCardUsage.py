import pynvml

pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)  # 0表示显卡标号
meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
print(meminfo.total / 1024 ** 2)  # 总的显存大小
print(meminfo.used / 1024 ** 2)  # 已用显存大小
print(meminfo.free / 1024 ** 2)  # 剩余显存大小


def NowUsed():  # 已用显存大小
    use = meminfo.used / 1024 ** 2
    return use


def Total():  # 总的显存大小
    total = meminfo.total / 1024 ** 2
    return total


def Free():  # 剩余显存大小
    free = meminfo.free / 1024 ** 2
    return free
