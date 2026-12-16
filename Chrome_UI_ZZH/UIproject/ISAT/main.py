# -*- coding: utf-8 -*-
# @Author  : LG
# import os

from PyQt5 import QtWidgets
from PyQt5.QtCore import QLibraryInfo
from widgets.mainwindow import MainWindow
import sys, os

os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.location(
    QLibraryInfo.PluginsPath
)


app = QtWidgets.QApplication([''])
mainwindow = MainWindow()
mainwindow.show()
sys.exit(app.exec_())
