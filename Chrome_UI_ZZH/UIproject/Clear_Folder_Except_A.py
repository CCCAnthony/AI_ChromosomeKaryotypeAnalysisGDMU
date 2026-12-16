import FunctionTools
import os

def ToDoIt(path):
    all_floder_list = os.listdir(os.path.abspath(path))

    for filename in all_floder_list:
        if filename != 'A':
            FunctionTools.Clear_Folder('{}'.format(path)+'/'+filename)

