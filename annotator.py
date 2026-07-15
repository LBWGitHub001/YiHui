#!/usr/bin/env python3
"""数据集标注软件 — 打开文件夹读取CSV，可视化曲线"""

import sys
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QScrollArea, QCheckBox,
    QGroupBox, QLineEdit, QSplitter, QStyleFactory, QFrame,
    QSizePolicy, QComboBox,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.font_manager as fm
import matplotlib as mpl

BASE_DIR = Path(__file__).parent

# ---- 中文字体设置 ----
_CJK_FONTS = [f for f in fm.findSystemFonts()
              if any(k in f.lower() for k in ['noto sans cjk', 'wenquanyi', 'wqy',
                                                'simhei', 'simsun', 'source han',
                                                'droid sans fallback', 'pingfang',
                                                'heiti', 'stheit', 'microsoft yahei',
                                                'cjk'])]
if _CJK_FONTS:
    _CJK = fm.FontProperties(fname=_CJK_FONTS[0])
    mpl.rcParams['font.family'] = _CJK.get_name()
elif any(f.name in ['SimHei', 'WenQuanYi Micro Hei', 'Noto Sans CJK SC']
         for f in fm.fontManager.ttflist):
    mpl.rcParams['font.family'] = 'sans-serif'
    for fc in ['SimHei', 'WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei']:
        try:
            fm.findfont(fc, fallback_to_default=False)
            mpl.rcParams['font.sans-serif'] = [fc] + mpl.rcParams['font.sans-serif']
            break
        except Exception:
            continue
mpl.rcParams['axes.unicode_minus'] = False


def read_csv_fixed(filepath, **kwargs):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    lines = content.splitlines()
    header = lines[0]
    data_lines = [line.rstrip(",") for line in lines[1:] if line.strip()]
    return pd.read_csv(io.StringIO(header + "\n" + "\n".join(data_lines)), **kwargs)


def classify_column(name):
    c = name
    if c in ['时间', '设备名称', '片上时间()']:
        return '基础信息'
    if '温度' in c:
        return '温度'
    if '加速度' in c and '幅值' in c:
        return '加速度幅值'
    if '加速度' in c and 'RMS' in c:
        return '加速度RMS'
    if '加速度' in c:
        return '加速度原始'
    if '速度' in c and '幅值' in c:
        return '速度幅值'
    if '速度' in c and 'RMS' in c:
        return '速度RMS'
    if '位移' in c and '幅值' in c:
        return '位移幅值'
    if '位移' in c and 'RMS' in c:
        return '位移RMS'
    if '振动频率' in c:
        return '振动频率'
    if '谱能量' in c and '带' in c:
        return '谱能量带'
    if '谱总能量' in c or '谱能量' in c:
        return '谱能量'
    if '故障诊断' in c:
        return '故障诊断'
    if any(k in c for k in ['波峰因素', '峭度值', '绝对平均值', '方差', '方根幅值',
                              '波形指标', '峰值指标', '脉冲系数', '偏斜度']):
        return '统计特征'
    return '其他'


COLORS = [
    '#38bdf8', '#f472b6', '#34d399', '#fbbf24', '#a78bfa',
    '#fb923c', '#f87171', '#2dd4bf', '#e879f9', '#4ade80',
    '#60a5fa', '#facc15', '#818cf8', '#fdba74', '#5eead4',
    '#c084fc', '#fda4af', '#a3e635', '#cbd5e1', '#fcd34d',
]


# ---- 样式表 ----
STYLE = """
QMainWindow, QWidget {
    background: #000000; color: #cccccc;
    font-family: -apple-system, 'Segoe UI', 'Noto Sans CJK SC', 'PingFang SC', Roboto, sans-serif;
    font-size: 13px;
}
QMenuBar {
    background: #0d0d0d; border-bottom: 1px solid #2a2a2a; padding: 2px 8px; color: #cccccc;
}
QMenuBar::item:selected { background: #2a2a2a; border-radius: 4px; }
QMenu { background: #0d0d0d; border: 1px solid #2a2a2a; border-radius: 6px; padding: 4px; color: #cccccc; }
QMenu::item { padding: 6px 28px; border-radius: 4px; }
QMenu::item:selected { background: #333333; color: #ffffff; }
QPushButton {
    background: #0d0d0d; border: 1px solid #2a2a2a; border-radius: 6px;
    padding: 6px 16px; color: #bbbbbb;
}
QPushButton:hover { background: #1a1a1a; color: #ffffff; border-color: #3a3a3a; }
QPushButton:pressed { background: #333333; }
QComboBox {
    background: #0d0d0d; border: 1px solid #2a2a2a; border-radius: 6px;
    padding: 5px 12px; color: #bbbbbb; min-width: 200px;
}
QComboBox:hover { border-color: #3a3a3a; }
QComboBox::drop-down { border: none; width: 24px; }
QComboBox QAbstractItemView {
    background: #0d0d0d; border: 1px solid #2a2a2a; border-radius: 4px;
    color: #bbbbbb; selection-background-color: #333333; outline: none;
}
QScrollBar:vertical { background: #000000; width: 8px; border-radius: 4px; }
QScrollBar::handle:vertical { background: #3a3a3a; border-radius: 4px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #555555; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { background: #000000; height: 8px; border-radius: 4px; }
QScrollBar::handle:horizontal { background: #3a3a3a; border-radius: 4px; min-width: 30px; }
QScrollBar::handle:horizontal:hover { background: #555555; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QCheckBox { color: #bbbbbb; spacing: 6px; font-size: 12px; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #3a3a3a; border-radius: 3px; background: #000000; }
QCheckBox::indicator:checked { background: #888888; border-color: #888888; }
QCheckBox::indicator:hover { border-color: #888888; }
QGroupBox {
    background: transparent; border: 1px solid #1a1a1a; border-radius: 8px;
    margin-top: 12px; padding: 16px 8px 8px 8px; font-weight: 600; color: #888888; font-size: 12px;
}
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; }
QScrollArea { border: none; background: transparent; }
QFrame#legendFrame { background: #0d0d0d; border: 1px solid #2a2a2a; border-radius: 8px; }
QLabel { color: #cccccc; }
QLineEdit {
    background: #0d0d0d; border: 1px solid #2a2a2a; border-radius: 6px;
    padding: 5px 10px; color: #bbbbbb;
}
"""


class LegendItem(QWidget):
    """图例条目: 颜色方块 + 列名"""

    def __init__(self, color, name, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(8)

        swatch = QFrame()
        swatch.setFixedSize(14, 14)
        swatch.setStyleSheet(f"background:{color};border-radius:3px;border:1px solid rgba(255,255,255,0.1)")
        lay.addWidget(swatch)

        label = QLabel(name)
        label.setStyleSheet("color:#e2e8f0;font-size:11px")
        lay.addWidget(label)
        lay.addStretch()


class Annotator(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("数据集标注工具")
        self.resize(1600, 900)

        self.data_dir = BASE_DIR / "2026-07-15" / "csv_all"
        self.current_file = None
        self.dataframe = None
        self.column_checkboxes = {}
        self.selected_columns = set()

        self._setup_ui()
        self._apply_theme()
        self._refresh_file_combo()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ====== 顶部工具栏 ======
        toolbar = QWidget()
        toolbar.setFixedHeight(42)
        toolbar.setStyleSheet("background:#0d0d0d;border-bottom:1px solid #2a2a2a")
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(12, 6, 12, 6)
        tb_layout.setSpacing(10)

        tb_layout.addWidget(QLabel("数据目录"))
        self.dir_edit = QLineEdit(str(self.data_dir))
        self.dir_edit.setFixedWidth(360)
        self.dir_edit.setFixedHeight(28)
        tb_layout.addWidget(self.dir_edit)

        btn_dir = QPushButton("浏览")
        btn_dir.setFixedHeight(28)
        btn_dir.clicked.connect(self._browse_input)
        tb_layout.addWidget(btn_dir)

        tb_layout.addSpacing(16)

        tb_layout.addWidget(QLabel("文件"))
        self.file_combo = QComboBox()
        self.file_combo.setFixedHeight(28)
        self.file_combo.setFixedWidth(260)
        self.file_combo.currentIndexChanged.connect(self._on_file_selected)
        tb_layout.addWidget(self.file_combo)

        tb_layout.addSpacing(16)

        btn_prev = QPushButton("◀ 上一个")
        btn_prev.setFixedHeight(28)
        btn_prev.clicked.connect(self._prev_file)
        tb_layout.addWidget(btn_prev)

        btn_next = QPushButton("下一个 ▶")
        btn_next.setFixedHeight(28)
        btn_next.clicked.connect(self._next_file)
        tb_layout.addWidget(btn_next)

        tb_layout.addStretch()

        self.info_label = QLabel("")
        self.info_label.setStyleSheet("color:#555555;font-size:12px")
        tb_layout.addWidget(self.info_label)

        root.addWidget(toolbar)

        # ====== 主体: 两栏 ======
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(1)

        # ---- 左: 图表区 ----
        chart_container = QWidget()
        chart_layout = QVBoxLayout(chart_container)
        chart_layout.setContentsMargins(4, 4, 4, 4)
        chart_layout.setSpacing(0)

        self.figure = Figure(figsize=(10, 6), dpi=100, facecolor='#000000')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("background:#000000")
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setStyleSheet("background:#0d0d0d;border-bottom:1px solid #2a2a2a")
        chart_layout.addWidget(self.toolbar)
        chart_layout.addWidget(self.canvas, 1)

        splitter.addWidget(chart_container)

        # ---- 右: 列选择 + 图例 ----
        right = QWidget()
        right.setFixedWidth(280)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.setSpacing(8)

        # 列选择滚动区
        self.col_scroll = QScrollArea()
        self.col_scroll.setWidgetResizable(True)
        self.col_scroll.setStyleSheet("QScrollArea{border:1px solid #2a2a2a;border-radius:8px;background:#0d0d0d}")
        self.col_container = QWidget()
        self.col_layout = QVBoxLayout(self.col_container)
        self.col_layout.setSpacing(4)
        self.col_layout.setContentsMargins(10, 8, 10, 8)
        self.col_scroll.setWidget(self.col_container)
        right_layout.addWidget(self.col_scroll, 2)

        # 图例区
        legend_label = QLabel("当前显示")
        legend_label.setStyleSheet("color:#555555;font-size:11px;font-weight:bold;padding:0 4px")
        right_layout.addWidget(legend_label)
        self.legend_scroll = QScrollArea()
        self.legend_scroll.setWidgetResizable(True)
        self.legend_scroll.setStyleSheet("QScrollArea{border:1px solid #2a2a2a;border-radius:8px;background:#0d0d0d}")
        self.legend_widget = QWidget()
        self.legend_layout = QVBoxLayout(self.legend_widget)
        self.legend_layout.setSpacing(1)
        self.legend_layout.setContentsMargins(8, 6, 8, 6)
        self.legend_layout.addStretch()
        self.legend_scroll.setWidget(self.legend_widget)
        right_layout.addWidget(self.legend_scroll, 1)

        splitter.addWidget(right)
        splitter.setSizes([1300, 280])

        root.addWidget(splitter, 1)

    def _apply_theme(self):
        self.setStyleSheet(STYLE)

    def _browse_input(self):
        d = QFileDialog.getExistingDirectory(self, "选择数据目录", str(self.data_dir))
        if d:
            self.data_dir = Path(d)
            self.dir_edit.setText(str(self.data_dir))
            self._refresh_file_combo()

    def _refresh_file_combo(self):
        self.file_combo.blockSignals(True)
        self.file_combo.clear()
        csv_files = sorted(
            self.data_dir.glob("*.csv"),
            key=lambda x: (int(re.search(r"(\d+)", x.stem).group(1))
                           if re.search(r"(\d+)", x.stem) else 0)
        )
        for f in csv_files:
            self.file_combo.addItem(f.name, str(f))
        self.file_combo.blockSignals(False)
        if csv_files:
            self.file_combo.setCurrentIndex(0)
            self._load_data(str(csv_files[0]))

    def _on_file_selected(self, idx):
        if idx >= 0:
            filepath = self.file_combo.itemData(idx)
            if filepath:
                self._load_data(filepath)

    def _prev_file(self):
        idx = self.file_combo.currentIndex()
        if idx > 0:
            self.file_combo.setCurrentIndex(idx - 1)

    def _next_file(self):
        idx = self.file_combo.currentIndex()
        if idx < self.file_combo.count() - 1:
            self.file_combo.setCurrentIndex(idx + 1)

    def _load_data(self, filepath):
        try:
            self.dataframe = read_csv_fixed(filepath)
        except Exception as e:
            self.info_label.setText(f"加载失败: {e}")
            return
        self.current_file = filepath
        self.selected_columns.clear()
        n_rows, n_cols = self.dataframe.shape
        self.info_label.setText(f"{Path(filepath).name}  |  {n_rows} 行 × {n_cols} 列")
        self._build_column_ui()
        self._auto_select_defaults()
        self._update_plot()
        self._update_legend()

    def _build_column_ui(self):
        while self.col_layout.count():
            child = self.col_layout.takeAt(0)
            if child.widget():
                child.widget().blockSignals(True)
                child.widget().deleteLater()
        self.column_checkboxes.clear()

        groups = {}
        for col in self.dataframe.columns:
            cat = classify_column(col)
            groups.setdefault(cat, []).append(col)

        order = ['加速度幅值', '速度幅值', '位移幅值', '加速度原始', '加速度RMS',
                 '速度RMS', '位移RMS', '振动频率', '温度', '统计特征',
                 '谱能量', '谱能量带', '故障诊断', '基础信息', '其他']

        sorted_groups = sorted(groups.items(),
                               key=lambda x: order.index(x[0]) if x[0] in order else 99)

        for gname, gcols in sorted_groups:
            grp = QGroupBox(f"{gname} · {len(gcols)}列")
            layout = QVBoxLayout()
            layout.setSpacing(2)
            layout.setContentsMargins(2, 4, 2, 4)

            for cname in gcols:
                cb = QCheckBox(cname)
                cb.toggled.connect(lambda checked, c=cname: self._on_col_toggle(c, checked))
                self.column_checkboxes[cname] = cb
                layout.addWidget(cb)

            grp.setLayout(layout)
            self.col_layout.addWidget(grp)

    def _auto_select_defaults(self):
        for name, cb in self.column_checkboxes.items():
            if '加速度幅值' in name and any(a in name for a in ['X', 'Y', 'Z']):
                cb.setChecked(True)
            else:
                cb.setChecked(False)

    def _on_col_toggle(self, col_name, checked):
        if self.dataframe is None or col_name not in self.dataframe.columns:
            return
        if checked:
            self.selected_columns.add(col_name)
        else:
            self.selected_columns.discard(col_name)
        self._update_plot()
        self._update_legend()

    def _update_plot(self):
        self.figure.clear()
        if self.dataframe is None or not self.selected_columns:
            self.canvas.draw_idle()
            return

        ax = self.figure.add_subplot(111)
        ax.set_facecolor('#000000')
        ax.tick_params(colors='#666666', labelsize=8)
        for spine in ax.spines.values():
            spine.set_color('#2a2a2a')
            spine.set_linewidth(0.5)
        ax.grid(True, alpha=0.08, color='#ffffff', linewidth=0.5)
        ax.set_xlabel('行索引', color='#666666', fontsize=9)
        ax.set_ylabel('值', color='#666666', fontsize=9)

        x = np.arange(len(self.dataframe))
        sorted_cols = sorted(self.selected_columns)
        for i, cname in enumerate(sorted_cols):
            vals = pd.to_numeric(self.dataframe[cname], errors='coerce')
            if vals.isna().all():
                continue
            ax.plot(x, vals.values, linewidth=0.6,
                    color=COLORS[i % len(COLORS)], label=cname, alpha=0.88)

        ax.set_title(Path(self.current_file).name, color='#999999',
                     fontsize=12, fontweight='bold', pad=10)

        self.figure.tight_layout(pad=1.5)
        self.canvas.draw_idle()

    def _update_legend(self):
        while self.legend_layout.count():
            child = self.legend_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        sorted_cols = sorted(self.selected_columns)
        for i, cname in enumerate(sorted_cols):
            item = LegendItem(COLORS[i % len(COLORS)], cname)
            self.legend_layout.addWidget(item)

        self.legend_layout.addStretch()


def main():
    app = QApplication(sys.argv)
    app.setStyle(QStyleFactory.create("Fusion"))

    font = QFont()
    font.setFamilies(['Noto Sans CJK SC', 'PingFang SC', 'WenQuanYi Micro Hei', 'SimHei', 'sans-serif'])
    font.setPointSize(10)
    app.setFont(font)

    window = Annotator()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
