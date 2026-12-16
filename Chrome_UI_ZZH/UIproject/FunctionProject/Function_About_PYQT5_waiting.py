from PyQt5.QtWidgets import QApplication, QMessageBox
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt

app = QApplication([])

# 加载图片为QPixmap对象
image_path = "../CommonData/LoadingICON/loading_a.gif"
pixmap = QPixmap(image_path)

# 创建QMessageBox
msg_box = QMessageBox()
msg_box.setIconPixmap(pixmap)
msg_box.setWindowTitle("WAITING")
msg_box.setText("waiting for minutes,please,"
                "  Clicked 'OK' and go on")
# msg_box.setStandardButtons(QMessageBox.NoButton)
# msg_box.setWindowModality(Qt.NonModal)
# msg_box.setWindowFlags(Qt.CustomizeWindowHint | Qt.WindowTitleHint)


# 显示消息框
def Open():
    msg_box.exec()
