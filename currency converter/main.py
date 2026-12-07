# cc program
from PyQt5.QtGui import *
from PyQt5.QtCore import *
from PyQt5.QtWidgets import *
from PyQt5 import QtWidgets, uic
from PyQt5.QtCore import *
import httpx


def getVal(cont1, cont2):
    # Extract currency codes from user input (format assumed like "USD- United States Dollar")
    cont1val = cont1.split("-")[1]
    cont2val = cont2.split("-")[1]
    # free.currconv.com shut down its free servers; this endpoint returns the
    # latest ECB reference rate ({"info": {"rate": 0.92}, ...}), ECB currencies only
    url = f"https://allratestoday.com/api/compat/exchangerate-host/convert?from={cont1val}&to={cont2val}"
    try:
        r = httpx.get(url, timeout=10)
        valCurr = float(r.json()["info"]["rate"])
    except Exception:
        print("Rate not available for this pair, or server down.")
        exit()
    return valCurr


app = QtWidgets.QApplication([])

window = uic.loadUi("gui.ui")
f = open("country.txt", "r")

window = uic.loadUi("C:/Users/prath/Desktop/Currency-Calculator-Dynamic/gui.ui")
f = open("C:/Users/prath/Desktop/Currency-Calculator-Dynamic/country.txt", "r")

window.dropDown1.addItem("Select")
window.dropDown2.addItem("Select")
for i in f.readlines():
    window.dropDown1.addItem(i)
    window.dropDown2.addItem(i)
intOnly = QDoubleValidator()
window.lineEdit.setValidator(intOnly)


def main():
    window.pushButton.clicked.connect(changeBtn)


def changeBtn():
    val = window.lineEdit.text()
    cont1 = window.dropDown1.currentText()
    cont2 = window.dropDown2.currentText()
    valCurr = getVal(cont1.rstrip(), cont2.rstrip())
    window.lcdpanel.display(float(val) * valCurr)


main()
window.show()
app.exec()
