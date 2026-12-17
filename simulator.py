"""Step through a random walk or watch the Q-table learn in real time."""

import sys

from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt, QTimer, QPoint
from PySide6.QtGui import QColor, QPainter, QPolygon

from training import Training

TEAL = "#007969"
NAVY = "#132c42"
LIMIT = 300


class Track(W.QWidget):
    def __init__(self):
        super().__init__()
        self.position = 2
        self.setMinimumHeight(154)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        width = self.width() // 7
        for i in range(7):
            x = i * width + width // 2
            active = self.position == i
            bg = {0: "#ffe4db", 6: "#fff0c1"}.get(i, "#e6eef4")
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(NAVY if active else bg))
            p.drawRoundedRect(i * width + 3, 4, width - 6, 144, 12, 12)
            ink = QColor("white" if active else NAVY)
            p.setPen(ink)
            p.drawText(i * width, 12, width, 22, Qt.AlignCenter, str(i))
            caption = {0: "FIRE", 2: "START", 6: "GOAL"}.get(i, "")
            p.drawText(i * width, 112, width, 24, Qt.AlignCenter, caption)
            p.setPen(Qt.NoPen)
            p.translate(x, 72)
            if active:
                p.setBrush(QColor("#6ce8c4"))
                p.drawRoundedRect(-26, -20, 52, 38, 9, 9)
                p.drawRect(-2, -29, 4, 12)
                p.drawEllipse(QPoint(0, -30), 5, 5)
                for dx in (-12, 12):
                    p.drawRoundedRect(dx-6, 21, 12, 6, 2, 2)
                p.setBrush(QColor(NAVY))
                p.drawRoundedRect(-20, -12, 40, 21, 7, 7)
                p.setBrush(QColor("white"))
                for dx in (-9, 9):
                    p.drawEllipse(QPoint(dx, -2), 4, 4)
            elif i == 0:
                p.setBrush(QColor("#de502c"))
                p.drawPolygon(QPolygon([QPoint(a,b) for a,b in
                    [(-18, 11), (-12,-14), (-6,-2), (2,-29), (18,11)]]))
                p.drawEllipse(-18, -4, 36, 29)
                p.setBrush(QColor("#ffbd44"))
                p.drawEllipse(-8, 2, 16, 20)
            elif i == 6:
                p.setBrush(QColor("#d59505"))
                p.drawPolygon(QPolygon([QPoint(-26,-6), QPoint(0,24), QPoint(26,-6),
                                        QPoint(14,-21), QPoint(-14,-21)]))
                p.setBrush(QColor("#ffda54"))
                p.drawPolygon(QPolygon([QPoint(-13,-6), QPoint(0,24), QPoint(13,-6)]))
            else:
                p.setBrush(QColor("#a0b7c5"))
                p.drawEllipse(QPoint(0, 0), 5, 5)
            p.resetTransform()
        p.end()


class Lab(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("1D Robot Navigation")
        self.resize(880, 640)
        self.setStyleSheet("""
            QWidget {background:#f7fafc; color:#18334b; font:11pt "Segoe UI"}
            QPushButton,QComboBox {padding:7px 13px; border:1px solid #bdcdd9;
                border-radius:6px; background:white}
            QPushButton:hover {background:#e0f3ee}
            QPushButton:disabled {color:#94a5b2}
            QPushButton#run {background:#007969; color:white}
            QTableWidget {background:white; border:0}
            QHeaderView::section {border:0; background:#e6eef4; padding:6px}
        """)
        root = W.QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 20)
        root.setSpacing(12)
        title = W.QLabel("1D Robot Navigation")
        title.setStyleSheet("font-size:22pt; font-weight:bold")
        root.addWidget(title)
        controls = W.QHBoxLayout()
        root.addLayout(controls)
        self.mode = W.QComboBox()
        self.mode.addItems(["Q-learning", "Random walk"])
        self.speed = W.QComboBox()
        self.speed.addItems(["1 move/s", "5 moves/s", "20 moves/s", "Fast"])
        self.speed.setCurrentIndex(1)
        controls.addWidget(self.mode)
        controls.addWidget(self.speed)
        controls.addStretch()
        self.start = W.QPushButton("Start")
        self.start.setObjectName("run")
        self.step = W.QPushButton("Step")
        self.reset = W.QPushButton("Reset")
        for button in [self.start, self.step, self.reset]:
            controls.addWidget(button)
        self.track = Track()
        root.addWidget(self.track)
        self.metrics = W.QLabel()
        self.metrics.setStyleSheet("font-weight:bold; color:#007969")
        root.addWidget(self.metrics)
        self.message = W.QLabel()
        root.addWidget(self.message)
        self.table = W.QTableWidget(5, 4)
        self.table.setHorizontalHeaderLabels(["State", "Q left", "Q right", "Best move"])
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(W.QAbstractItemView.NoSelection)
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(210)
        root.addWidget(self.table)
        root.addWidget(W.QLabel("Move −1    /    Fire −100    /    Goal +100       •       Reset to change agent. Each run uses seed 42."))
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.mode.currentIndexChanged.connect(self.restart)
        self.speed.currentIndexChanged.connect(self.set_speed)
        self.set_speed()
        self.start.clicked.connect(self.toggle)
        self.step.clicked.connect(self.move_once)
        self.reset.clicked.connect(self.restart)
        self.restart()

    def set_speed(self):
        self.timer.setInterval([1000, 200, 50, 30][self.speed.currentIndex()])

    def restart(self):
        self.timer.stop()
        self.session = Training(random_walk=self.mode.currentIndex() == 1)
        self.goals = 0
        self.message.setText("Press Step to see one move, or Start to play 300 episodes.")
        self.refresh()

    def toggle(self):
        if self.timer.isActive():
            self.timer.stop()
        else:
            self.timer.start()
        self.refresh()

    def tick(self):
        self.advance(15 if self.speed.currentIndex() == 3 else 1)

    def move_once(self):
        self.advance(1)

    def advance(self, count):
        s = self.session
        for _ in range(count):
            if len(s.history) >= LIMIT:
                break
            state, action, reward, dest = s.advance()
            self.goals += s.outcome == "Goal"
            direction = "Right" if action else "Left"
            message = f"State {state}   →   {direction}   →   State {dest}       Reward {reward:+d}"
            if not s.random_walk:
                message += f"       Q({state}, {direction}) = {s.agent.q[state, action]:.2f}"
            if s.outcome != "Moving":
                message += "       " + s.outcome
            self.message.setText(message)
        self.refresh()

    def refresh(self):
        s = self.session
        done = len(s.history) >= LIMIT
        if done:
            self.timer.stop()
        running = self.timer.isActive()
        moved = len(s.path) > 1
        self.mode.setEnabled(not moved and not running)
        self.start.setEnabled(not done)
        self.step.setEnabled(not done and not running)
        self.start.setText("Finished" if done else "Pause" if running else "Resume" if moved else "Start")
        self.track.position = s.env.state
        self.track.update()
        episode = len(s.history) + int(s.outcome == "Moving")
        self.metrics.setText(f"Episode {episode} / {LIMIT}      Steps {len(s.path)-1}      "
                             f"Score {s.score}      Goals {self.goals}      ε {s.epsilon:.3f}")
        for state in range(1, 6):
            cells = [str(state), "—", "—", "Random"]
            leader = -1
            if not s.random_walk:
                left, right = s.agent.q[state]
                if left != right:
                    leader = 1 if left > right else 2
                cells = [str(state), f"{left:.2f}", f"{right:.2f}",
                         {1: "← Left", 2: "Right →", -1: "Tie"}[leader]]
            for col, text in enumerate(cells):
                cell = W.QTableWidgetItem(text)
                cell.setTextAlignment(Qt.AlignCenter)
                if state == s.env.state:
                    cell.setBackground(QColor("#d8f3ea"))
                if col == leader:
                    cell.setForeground(QColor(TEAL))
                self.table.setItem(state-1, col, cell)


if __name__ == "__main__":
    app = W.QApplication(sys.argv)
    lab = Lab()
    lab.show()
    sys.exit(app.exec())
