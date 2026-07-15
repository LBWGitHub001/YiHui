#!/usr/bin/env python3
"""数据集标注软件 — 加载CSV可视化曲线，支持交互式区间标注（类似字幕工具）"""

import sys
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QScrollArea, QCheckBox,
    QGroupBox, QLineEdit, QSplitter, QStyleFactory, QFrame,
    QSizePolicy, QComboBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QMessageBox, QButtonGroup, QRadioButton,
    QDialog, QDialogButtonBox, QScrollBar, QMenu,
)
from PySide6.QtCore import Qt, Signal, QPoint
from PySide6.QtGui import QFont, QColor, QKeyEvent, QAction

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.font_manager as fm
import matplotlib as mpl

BASE_DIR = Path(__file__).parent
ANNOTATOR_CONFIG = BASE_DIR / "annotator_config.json"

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


STATUS_CONFIG = {
    0: {'color': '#22c55e', 'marker': '○', 'label': '正常'},
    1: {'color': '#ef4444', 'marker': '△', 'label': '敲击'},
    2: {'color': '#f59e0b', 'marker': '◇', 'label': '异常振动'},
}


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
QTableWidget {
    background: #0d0d0d; border: 1px solid #2a2a2a; border-radius: 6px;
    gridline-color: #1a1a1a; color: #cccccc; font-size: 12px;
}
QTableWidget::item { padding: 4px; }
QTableWidget::item:selected { background: #1e3a5f; color: #38bdf8; }
QHeaderView::section {
    background: #0d0d0d; color: #666666; border: none;
    border-bottom: 1px solid #2a2a2a; padding: 6px 8px; font-weight: bold;
}
QRadioButton { color: #bbbbbb; spacing: 6px; font-size: 12px; }
QRadioButton::indicator { width: 14px; height: 14px; border: 1px solid #3a3a3a; border-radius: 7px; background: #000000; }
QRadioButton::indicator:checked { background: #38bdf8; border-color: #38bdf8; }
QRadioButton::indicator:hover { border-color: #888888; }
QDialog { background: #000000; }
QDialog QGroupBox { background: #0d0d0d; }
QDialog QScrollArea { background: #0d0d0d; border: 1px solid #2a2a2a; border-radius: 8px; }
QDialogButtonBox QPushButton {
    background: #0d0d0d; border: 1px solid #2a2a2a; padding: 6px 20px; color: #bbbbbb; border-radius: 6px;
}
QDialogButtonBox QPushButton:hover { background: #1a1a1a; color: #fff; border-color: #3a3a3a; }
"""

COLUMN_ORDER = ['加速度幅值', '速度幅值', '位移幅值', '加速度原始', '加速度RMS',
                '速度RMS', '位移RMS', '振动频率', '温度', '统计特征',
                '谱能量', '谱能量带', '故障诊断', '基础信息', '其他']


class LegendItem(QWidget):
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


class ColumnSelectDialog(QDialog):
    def __init__(self, groups, selected_columns, parent=None):
        super().__init__(parent)
        self.setWindowTitle("选择显示列")
        self.setMinimumSize(500, 500)
        self.checkboxes = {}

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        title = QLabel("勾选需要显示的传感器列")
        title.setStyleSheet("font-weight:bold;font-size:13px;color:#38bdf8;padding:4px 0")
        layout.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea{border:1px solid #2a2a2a;border-radius:8px;background:#0d0d0d}")

        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setSpacing(6)
        container_layout.setContentsMargins(10, 8, 10, 8)

        for gname, gcols in groups:
            grp = QGroupBox(f"{gname} · {len(gcols)}列")
            grp_layout = QVBoxLayout()
            grp_layout.setSpacing(2)
            grp_layout.setContentsMargins(4, 6, 4, 6)

            for cname in gcols:
                cb = QCheckBox(cname)
                cb.setChecked(cname in selected_columns)
                self.checkboxes[cname] = cb
                grp_layout.addWidget(cb)

            grp.setLayout(grp_layout)
            container_layout.addWidget(grp)

        container_layout.addStretch()
        scroll.setWidget(container)
        layout.addWidget(scroll, 1)

        top_btn_row = QHBoxLayout()
        btn_all = QPushButton("全选")
        btn_all.clicked.connect(lambda: self._toggle_all(True))
        btn_none = QPushButton("取消全选")
        btn_none.clicked.connect(lambda: self._toggle_all(False))
        btn_default = QPushButton("默认 (加速度幅值 X/Y/Z)")
        btn_default.clicked.connect(self._select_defaults)
        top_btn_row.addWidget(btn_all)
        top_btn_row.addWidget(btn_none)
        top_btn_row.addWidget(btn_default)
        top_btn_row.addStretch()
        layout.addLayout(top_btn_row)

        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)

    def _toggle_all(self, checked):
        for cb in self.checkboxes.values():
            cb.setChecked(checked)

    def _select_defaults(self):
        for name, cb in self.checkboxes.items():
            cb.setChecked('加速度幅值' in name and any(a in name for a in ['X', 'Y', 'Z']))

    def get_selected(self):
        return {name for name, cb in self.checkboxes.items() if cb.isChecked()}


class Annotator(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("数据集标注工具")
        self.resize(1600, 900)

        self.data_dir = BASE_DIR / "2026-07-15" / "csv_all"
        self.label_dir = BASE_DIR / "dataset" / "labels"
        self.current_file = None
        self.dataframe = None
        self.column_groups = []
        self.selected_columns = set()

        self.labels = []
        self.label_status = -1
        self.drag_start = None
        self.drag_end = None
        self.marking = False
        self.selected_label_idx = -1
        self.label_spans = []
        self.edit_label_idx = -1
        self.edit_anchor = None
        self.edit_orig = None

        self._load_config()
        self._setup_ui()
        self._apply_theme()
        self._refresh_file_combo()
        self._update_dir_displays()

    def _load_config(self):
        try:
            with open(ANNOTATOR_CONFIG, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
            if 'data_dir' in cfg and Path(cfg['data_dir']).exists():
                self.data_dir = Path(cfg['data_dir'])
            if 'label_dir' in cfg and Path(cfg['label_dir']).exists():
                self.label_dir = Path(cfg['label_dir'])
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            pass

    def _save_config(self):
        cfg = {
            'data_dir': str(self.data_dir),
            'label_dir': str(self.label_dir),
        }
        with open(ANNOTATOR_CONFIG, 'w', encoding='utf-8') as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)

    def closeEvent(self, event):
        self._save_config()
        super().closeEvent(event)

    def _update_dir_displays(self):
        self.dir_edit.setText(str(self.data_dir))
        self.label_dir_edit.setText(str(self.label_dir))

    def _setup_menubar(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("文件")
        act_open = QAction("打开数据目录...\tCtrl+O", self)
        act_open.triggered.connect(self._browse_input)
        file_menu.addAction(act_open)

        act_save = QAction("保存标签\tCtrl+S", self)
        act_save.triggered.connect(self._save_labels)
        file_menu.addAction(act_save)

        file_menu.addSeparator()

        act_quit = QAction("退出\tCtrl+Q", self)
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        view_menu = menubar.addMenu("视图")
        act_cols = QAction("选择显示列...\tCtrl+L", self)
        act_cols.triggered.connect(self._show_column_dialog)
        view_menu.addAction(act_cols)

        view_menu.addSeparator()

        act_default = QAction("自动选择默认列", self)
        act_default.triggered.connect(self._auto_select_defaults)
        view_menu.addAction(act_default)

        act_clear = QAction("清除全部列", self)
        act_clear.triggered.connect(self._clear_all_columns)
        view_menu.addAction(act_clear)

        help_menu = menubar.addMenu("帮助")
        act_help = QAction("快捷键说明\tH", self)
        act_help.triggered.connect(self._show_help)
        help_menu.addAction(act_help)

    def _setup_ui(self):
        self._setup_menubar()

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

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

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(1)

        chart_container = QWidget()
        chart_layout = QVBoxLayout(chart_container)
        chart_layout.setContentsMargins(4, 4, 4, 4)
        chart_layout.setSpacing(0)

        self.figure = Figure(figsize=(10, 6), dpi=100, facecolor='#000000')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("background:#000000")
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setStyleSheet("background:#0d0d0d;border-bottom:1px solid #2a2a2a")
        chart_layout.addWidget(self.toolbar)
        chart_layout.addWidget(self.canvas, 1)

        self.h_scrollbar = QScrollBar(Qt.Horizontal)
        self.h_scrollbar.setFixedHeight(12)
        self.h_scrollbar.valueChanged.connect(self._on_scrollbar_changed)
        self.h_scrollbar.setStyleSheet("QScrollBar:horizontal{background:#000;border:none} QScrollBar::handle:horizontal{background:#3a3a3a;border-radius:3px;min-width:30px} QScrollBar::handle:horizontal:hover{background:#555} QScrollBar::add-line:horizontal,QScrollBar::sub-line:horizontal{width:0}")
        chart_layout.addWidget(self.h_scrollbar)

        splitter.addWidget(chart_container)

        right = self._build_label_panel()
        splitter.addWidget(right)
        splitter.setSizes([1250, 320])

        root.addWidget(splitter, 1)

        self.canvas.mpl_connect('button_press_event', self._on_canvas_press)
        self.canvas.mpl_connect('motion_notify_event', self._on_canvas_motion)
        self.canvas.mpl_connect('button_release_event', self._on_canvas_release)
        self.canvas.mpl_connect('scroll_event', self._on_scroll)

    def _status_color(self, status):
        return STATUS_CONFIG.get(status, STATUS_CONFIG[1])

    def _status_text(self, status):
        return STATUS_CONFIG.get(status, STATUS_CONFIG[1])['label']

    def _build_label_panel(self):
        right = QWidget()
        right.setFixedWidth(320)
        layout = QVBoxLayout(right)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        dir_label = QLabel("标签保存目录")
        dir_label.setStyleSheet("color:#555555;font-size:11px;font-weight:bold;padding:0 2px")
        layout.addWidget(dir_label)

        dir_row = QHBoxLayout()
        self.label_dir_edit = QLineEdit(str(self.label_dir))
        self.label_dir_edit.setStyleSheet("background:#0d0d0d;border:1px solid #2a2a2a;padding:4px 8px;border-radius:4px;color:#bbbbbb;font-size:11px")
        dir_row.addWidget(self.label_dir_edit)
        btn_label_dir = QPushButton("...")
        btn_label_dir.setMaximumWidth(32)
        btn_label_dir.setFixedHeight(26)
        btn_label_dir.setStyleSheet("background:#0d0d0d;border:1px solid #2a2a2a;color:#bbbbbb;border-radius:4px;padding:2px 6px")
        btn_label_dir.clicked.connect(self._browse_label_dir)
        dir_row.addWidget(btn_label_dir)
        layout.addLayout(dir_row)

        mode_label = QLabel("标注模式 (先选择状态再拖拽图表标记区间)")
        mode_label.setStyleSheet("color:#555555;font-size:11px;font-weight:bold;padding:4px 2px 0")
        layout.addWidget(mode_label)

        mode_row = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        self.mode_radios = {}

        for status_id in [0, 1, 2]:
            cfg = STATUS_CONFIG[status_id]
            rb = QRadioButton(f"{cfg['label']} ({status_id})")
            self.mode_group.addButton(rb, status_id)
            self.mode_radios[status_id] = rb
            mode_row.addWidget(rb)

        self.mode_group.idClicked.connect(self._set_label_mode)
        layout.addLayout(mode_row)

        self.mark_info = QLabel("就绪 — 请先选择标注模式，再按住鼠标左键在图表上拖拽标记区间")
        self.mark_info.setStyleSheet("color:#38bdf8;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
        layout.addWidget(self.mark_info)

        table_label = QLabel("已标注区间")
        table_label.setStyleSheet("color:#555555;font-size:11px;font-weight:bold;padding:6px 2px 0")
        layout.addWidget(table_label)

        self.label_table = QTableWidget(0, 5)
        self.label_table.setHorizontalHeaderLabels(["#", "起始", "结束", "状态", "长度"])
        self.label_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.label_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.label_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.label_table.verticalHeader().setVisible(False)
        self.label_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.label_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.label_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.label_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Fixed)
        self.label_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Fixed)
        self.label_table.setColumnWidth(0, 30)
        self.label_table.setColumnWidth(3, 60)
        self.label_table.setColumnWidth(4, 50)
        self.label_table.itemSelectionChanged.connect(self._on_label_selection_changed)
        self.label_table.cellDoubleClicked.connect(self._on_label_double_clicked)
        layout.addWidget(self.label_table)

        self.label_count_label = QLabel("共 0 个区间")
        self.label_count_label.setStyleSheet("color:#64748b;font-size:11px;padding:0 2px")
        layout.addWidget(self.label_count_label)

        btn_row = QHBoxLayout()
        btn_del = QPushButton("删除选中")
        btn_del.setStyleSheet("background:#3b1f1f;border:1px solid #5a2a2a;color:#ef4444;padding:5px 12px;border-radius:4px;font-size:11px")
        btn_del.clicked.connect(self._delete_selected_label)
        btn_row.addWidget(btn_del)

        btn_fill = QPushButton("正常补全")
        btn_fill.setToolTip("将未被标注的区域自动填充为「正常(0)」")
        btn_fill.setStyleSheet("background:#0d1f0d;border:1px solid #1a3a1a;color:#4ade80;padding:5px 12px;border-radius:4px;font-size:11px")
        btn_fill.clicked.connect(self._complete_normal)
        btn_row.addWidget(btn_fill)

        btn_clear = QPushButton("清空全部")
        btn_clear.setStyleSheet("background:#1a1a1a;border:1px solid #3a3a3a;color:#bbbbbb;padding:5px 12px;border-radius:4px;font-size:11px")
        btn_clear.clicked.connect(self._clear_all_labels)
        btn_row.addWidget(btn_clear)
        layout.addLayout(btn_row)

        btn_save = QPushButton("💾 保存标签到文件")
        btn_save.setStyleSheet(
            "QPushButton{background:#1e3a5f;border:1px solid #38bdf8;color:#38bdf8;padding:8px 16px;border-radius:6px;font-weight:bold;font-size:13px}"
            "QPushButton:hover{background:#2563eb;color:#fff}"
        )
        btn_save.clicked.connect(self._save_labels)
        layout.addWidget(btn_save)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("background:#1a1a1a;max-height:1px;border:none")
        layout.addWidget(sep)

        legend_header = QLabel("当前显示列")
        legend_header.setStyleSheet("color:#555555;font-size:11px;font-weight:bold;padding:6px 2px 0")
        layout.addWidget(legend_header)

        self.legend_scroll = QScrollArea()
        self.legend_scroll.setWidgetResizable(True)
        self.legend_scroll.setMaximumHeight(100)
        self.legend_scroll.setStyleSheet("QScrollArea{border:1px solid #2a2a2a;border-radius:6px;background:#0d0d0d}")
        self.legend_widget = QWidget()
        self.legend_layout = QVBoxLayout(self.legend_widget)
        self.legend_layout.setSpacing(1)
        self.legend_layout.setContentsMargins(8, 6, 8, 6)
        self.legend_layout.addStretch()
        self.legend_scroll.setWidget(self.legend_widget)
        layout.addWidget(self.legend_scroll)

        shortcut_label = QLabel("快捷键: 0/1/2=模式 拖拽=标记 Ctrl+滚轮=缩放 底部横条=平移\nCtrl+S=保存 Del=删除 Esc=取消标记")
        shortcut_label.setStyleSheet("color:#444444;font-size:10px;padding:4px")
        shortcut_label.setWordWrap(True)
        layout.addWidget(shortcut_label)

        return right

    def _apply_theme(self):
        self.setStyleSheet(STYLE)

    def _browse_input(self):
        d = QFileDialog.getExistingDirectory(self, "选择数据目录", str(self.data_dir))
        if d:
            self.data_dir = Path(d)
            self.dir_edit.setText(str(self.data_dir))
            self._save_config()
            self._refresh_file_combo()

    def _browse_label_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择标签保存目录", str(self.label_dir))
        if d:
            self.label_dir = Path(d)
            self.label_dir_edit.setText(str(self.label_dir))
            self._save_config()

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

    def _extract_file_id(self, filepath):
        stem = Path(filepath).stem
        m = re.search(r"(\d+)", stem)
        return m.group(1) if m else stem

    def _load_data(self, filepath):
        self._cancel_marking()
        try:
            self.dataframe = read_csv_fixed(filepath)
        except Exception as e:
            self.info_label.setText(f"加载失败: {e}")
            return
        self.current_file = filepath
        self.selected_columns.clear()
        n_rows, n_cols = self.dataframe.shape
        self.info_label.setText(f"{Path(filepath).name}  |  {n_rows} 行 × {n_cols} 列")

        self._compute_column_groups()
        self._load_labels()
        self._auto_select_defaults()
        self._update_plot()
        self._update_legend()
        self._update_label_table()

    def _compute_column_groups(self):
        groups = {}
        for col in self.dataframe.columns:
            cat = classify_column(col)
            groups.setdefault(cat, []).append(col)

        self.column_groups = sorted(
            groups.items(),
            key=lambda x: COLUMN_ORDER.index(x[0]) if x[0] in COLUMN_ORDER else 99
        )

    def _show_column_dialog(self):
        if self.dataframe is None:
            QMessageBox.warning(self, "提示", "请先加载数据文件")
            return

        dlg = ColumnSelectDialog(self.column_groups, self.selected_columns, self)
        if dlg.exec() == QDialog.Accepted:
            self.selected_columns = dlg.get_selected()
            self._update_plot()
            self._update_legend()

    def _clear_all_columns(self):
        self.selected_columns.clear()
        self._update_plot()
        self._update_legend()

    def _auto_select_defaults(self):
        self.selected_columns.clear()
        for _, gcols in self.column_groups:
            for cname in gcols:
                if '加速度幅值' in cname and any(a in cname for a in ['X', 'Y', 'Z']):
                    self.selected_columns.add(cname)
        self._update_plot()
        self._update_legend()

    def _load_labels(self):
        label_dir = Path(self.label_dir_edit.text())
        fid = self._extract_file_id(self.current_file)
        candidate_paths = [
            label_dir / f"{fid}_clean.txt",
            label_dir / f"{Path(self.current_file).stem}_labels.txt",
            label_dir / f"{fid}_labels.txt",
        ]
        self.labels = []
        for lp in candidate_paths:
            if lp.exists():
                try:
                    data = np.loadtxt(str(lp), delimiter=',', skiprows=1, dtype=np.int32)
                    if data.ndim == 1:
                        data = data.reshape(1, -1)
                    for row in data:
                        if len(row) >= 3:
                            self.labels.append((int(row[0]), int(row[1]), int(row[2])))
                    if self.labels:
                        status_counts = {}
                        for _, _, s in self.labels:
                            status_counts[s] = status_counts.get(s, 0) + 1
                        status_desc = " ".join(
                            f"{self._status_text(s)}={c}" for s, c in sorted(status_counts.items())
                        )
                        self.mark_info.setText(
                            f"已加载 {len(self.labels)} 个区间 {status_desc} ({lp.name})"
                        )
                        self.mark_info.setStyleSheet(
                            "color:#38bdf8;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px"
                        )
                except Exception:
                    pass
                break

        if not self.labels:
            self.mark_info.setText("就绪 — 请先选择标注模式，再按住鼠标左键在图表上拖拽标记区间")
            self.mark_info.setStyleSheet(
                "color:#38bdf8;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px"
            )

    def _write_label_file(self):
        if self.dataframe is None or self.label_dir_edit is None:
            return None
        label_dir = Path(self.label_dir_edit.text())
        if not label_dir.exists():
            label_dir.mkdir(parents=True, exist_ok=True)
        fid = self._extract_file_id(self.current_file)
        save_path = label_dir / f"{fid}_clean.txt"
        sorted_labels = sorted(self.labels, key=lambda x: x[0])
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("start_index,end_index,status\n")
            for start, end, status in sorted_labels:
                f.write(f"{start},{end},{status}\n")
        return save_path

    def _save_labels(self, silent=False):
        save_path = self._write_label_file()
        if save_path is None:
            if not silent:
                QMessageBox.warning(self, "提示", "请先加载数据文件")
            return
        msg = f"已保存 {len(self.labels)} 个区间 → {save_path.name}"
        self.mark_info.setText(msg)
        self.mark_info.setStyleSheet("color:#4ade80;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
        if not silent:
            QMessageBox.information(self, "保存成功",
                f"已保存 {len(self.labels)} 个标注区间\n→ {save_path}")

    def _auto_save(self):
        self._save_labels(silent=True)

    def _update_plot(self):
        self.figure.clear()
        if self.dataframe is None:
            self.canvas.draw_idle()
            return

        ax = self.figure.add_subplot(111)
        ax.set_facecolor('#000000')
        ax.tick_params(colors='#666666', labelsize=8)
        for spine in ax.spines.values():
            spine.set_color('#2a2a2a')
            spine.set_linewidth(0.5)
        ax.grid(True, alpha=0.08, color='#ffffff', linewidth=0.5)
        ax.set_xlabel('行号 (1-based)', color='#666666', fontsize=9)
        ax.set_ylabel('值', color='#666666', fontsize=9)

        n_rows = len(self.dataframe)
        x = np.arange(1, n_rows + 1)

        if self.selected_columns:
            sorted_cols = sorted(self.selected_columns)
            for i, cname in enumerate(sorted_cols):
                vals = pd.to_numeric(self.dataframe[cname], errors='coerce')
                if vals.isna().all():
                    continue
                ax.plot(x, vals.values, linewidth=0.6,
                        color=COLORS[i % len(COLORS)], label=cname, alpha=0.88)

        ax.set_title(Path(self.current_file).name, color='#999999',
                     fontsize=12, fontweight='bold', pad=10)

        self._draw_label_spans(ax)

        self.figure.tight_layout(pad=1.5)
        self._update_scrollbar()
        self.canvas.draw_idle()

    def _draw_label_spans(self, ax):
        for span in self.label_spans:
            try:
                span.remove()
            except Exception:
                pass
        self.label_spans.clear()

        for i, (start, end, status) in enumerate(self.labels):
            cfg = self._status_color(status)
            fg_color = cfg['color']
            marker = cfg['marker']
            is_edit = (i == self.edit_label_idx)
            is_selected = (i == self.selected_label_idx)
            alpha = 0.55 if is_edit else (0.4 if is_selected else 0.22)
            ec = fg_color if (is_edit or is_selected) else 'none'
            lw = 2 if is_edit else (1.5 if is_selected else 0)
            span = ax.axvspan(start, end, alpha=alpha, facecolor=fg_color,
                               edgecolor=ec, linewidth=lw, linestyle='-' if is_edit else '-')
            self.label_spans.append(span)

            if is_edit:
                h_y = ax.get_ylim()[1] * 0.85
                h_size = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.08
                self.label_spans.append(ax.axvline(start, ymin=0.05, ymax=0.95, color='#ffffff', linewidth=2, alpha=0.9, linestyle='--'))
                self.label_spans.append(ax.axvline(end, ymin=0.05, ymax=0.95, color='#ffffff', linewidth=2, alpha=0.9, linestyle='--'))
                left_label = ax.text(start, h_y, '◀', ha='right', va='center', fontsize=9, color='#ffffff', alpha=0.9)
                right_label = ax.text(end, h_y, '▶', ha='left', va='center', fontsize=9, color='#ffffff', alpha=0.9)
                self.label_spans.extend([left_label, right_label])

            mid = (start + end) / 2
            _, y_max = ax.get_ylim()
            txt = ax.text(mid, y_max * 0.95, marker,
                          ha='center', va='top', fontsize=14,
                          color=fg_color, alpha=0.8,
                          fontweight='bold' if (is_edit or is_selected) else 'normal')
            self.label_spans.append(txt)

        if self.marking and self.drag_start is not None:
            cur = self.drag_end if self.drag_end is not None else self.drag_start + 0.5
            x0 = min(self.drag_start, cur)
            x1 = max(self.drag_start, cur)
            cfg = self._status_color(self.label_status)
            fg_color = cfg['color']
            span = ax.axvspan(x0, x1, alpha=0.35, facecolor=fg_color,
                               edgecolor=fg_color, linewidth=1, linestyle='--')
            self.label_spans.append(span)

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

    def _set_label_mode(self, mode_id):
        self.label_status = mode_id
        cfg = self._status_color(mode_id)
        self.mark_info.setText(f"模式: {cfg['label']} ({mode_id}) — 按住鼠标左键在图表上拖拽标记区间")
        self.mark_info.setStyleSheet(
            f"color:{cfg['color']};font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px"
        )

    def _hit_test_label(self, xdata):
        margin = 5
        for i, (start, end, _) in enumerate(self.labels):
            if start - margin <= xdata <= end + margin:
                if abs(xdata - start) <= margin:
                    return i, 'left'
                if abs(xdata - end) <= margin:
                    return i, 'right'
                if start <= xdata <= end:
                    return i, 'move'
        return -1, None

    def _on_canvas_press(self, event):
        if self.dataframe is None:
            return
        if event.inaxes is None:
            return
        if self.toolbar.mode != '':
            return
        xdata = event.xdata
        if xdata is None:
            return

        if event.button == 3:
            hit_idx, _ = self._hit_test_label(xdata)
            if hit_idx >= 0:
                self.selected_label_idx = hit_idx
                self._update_plot()
                self._update_label_table()
                self._show_label_context_menu(event)
            return

        if event.button != 1:
            return

        hit_idx, hit_part = self._hit_test_label(xdata)
        if hit_idx >= 0:
            if self.edit_label_idx >= 0 and self.edit_label_idx != hit_idx:
                self._finalize_edit()
            self.selected_label_idx = hit_idx
            self.edit_label_idx = hit_idx
            self.edit_anchor = hit_part
            self.edit_dragged = False
            s, e, t = self.labels[hit_idx]
            self.edit_orig = (s, e, t)
            cfg = self._status_color(t)
            part_text = {'left': '左边界', 'right': '右边界', 'move': '整体平移'}.get(hit_part, '')
            self.mark_info.setText(f"编辑[{cfg['label']}]: {part_text} — 拖拽调整, 单击空白区退出, 右键改标签")
            self.mark_info.setStyleSheet(f"color:{cfg['color']};font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
            self._update_label_table()
            self._update_plot()
            return

        if self.edit_label_idx >= 0:
            self._finalize_edit()

        if self.label_status < 0:
            self.mark_info.setText("请先在右侧选择标注模式 (0=正常 1=敲击 2=异常振动)")
            self.mark_info.setStyleSheet("color:#fbbf24;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
            return

        self.marking = True
        self.drag_start = int(round(xdata))
        self.drag_start = max(1, min(self.drag_start, len(self.dataframe)))
        self.drag_end = None
        self.edit_label_idx = -1
        self.edit_anchor = None
        self.edit_orig = None
        self.edit_dragged = False

        self._update_plot()

    def _on_canvas_motion(self, event):
        if self.edit_label_idx >= 0 and self.edit_anchor is not None:
            xdata = event.xdata
            if xdata is None:
                return
            x = int(round(xdata))
            n_rows = len(self.dataframe)
            x = max(1, min(x, n_rows))
            idx = self.edit_label_idx
            start, end, status = self.labels[idx]
            min_w = 2

            self.edit_dragged = True

            if self.edit_anchor == 'move':
                width = self.edit_orig[1] - self.edit_orig[0]
                ns = max(1, min(x - width // 2, n_rows - width))
                self.labels[idx] = (ns, ns + width, status)
            elif self.edit_anchor == 'left':
                self.labels[idx] = (max(1, min(x, end - min_w)), end, status)
            elif self.edit_anchor == 'right':
                self.labels[idx] = (start, min(max(x, start + min_w), n_rows), status)

            self._update_label_table()
            self._update_plot()
            return

        if not self.marking:
            return
        if event.inaxes is None:
            return
        if event.xdata is None:
            return

        xdata = int(round(event.xdata))
        xdata = max(1, min(xdata, len(self.dataframe)))
        self.drag_end = xdata

        self._update_plot()

    def _on_canvas_release(self, event):
        if self.edit_label_idx >= 0:
            if self.edit_dragged and self.edit_orig:
                _, _, old_status = self.edit_orig
                new_start, new_end, new_status = self.labels[self.edit_label_idx]
                if (new_start, new_end, new_status) != self.edit_orig:
                    cfg = self._status_color(new_status)
                    self.mark_info.setText(f"已调整[{cfg['label']}]: [{new_start}, {new_end}] · 已自动保存")
                    self.mark_info.setStyleSheet(f"color:{cfg['color']};font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
                    self._auto_save()
                    self.edit_orig = (new_start, new_end, new_status)
            self.edit_anchor = None
            self.edit_dragged = False
            return

        if not self.marking:
            return
        if event.inaxes is None and event.xdata is None:
            self._cancel_marking()
            return
        if event.button != 1:
            self._cancel_marking()
            return

        xdata = event.xdata
        if xdata is None:
            self._cancel_marking()
            return

        end = int(round(xdata))
        end = max(1, min(end, len(self.dataframe)))

        start = self.drag_start
        self.marking = False
        self.drag_start = None
        self.drag_end = None

        if start is None or end is None:
            self._update_plot()
            return

        if abs(start - end) < 1:
            self.mark_info.setText("区间太短 (至少1行)，已取消")
            self.mark_info.setStyleSheet("color:#fbbf24;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
            self._update_plot()
            return

        if start > end:
            start, end = end, start

        self._add_label_interval(start, end, self.label_status)
        self._update_plot()

    def _show_label_context_menu(self, event):
        menu = QMenu(self)
        for sid in [0, 1, 2]:
            cfg = STATUS_CONFIG[sid]
            act = menu.addAction(f"{cfg['marker']}  {cfg['label']} ({sid})")
            act.triggered.connect(lambda checked, s=sid: self._change_label_status(s))
        menu.addSeparator()
        act_del = menu.addAction("删除")
        act_del.triggered.connect(self._delete_selected_label)
        pos = self.canvas.mapToGlobal(QPoint(
            int(event.guiEvent.pos().x()), int(event.guiEvent.pos().y())))
        menu.exec(pos)

    def _change_label_status(self, new_status):
        if 0 <= self.selected_label_idx < len(self.labels):
            start, end, _ = self.labels[self.selected_label_idx]
            self.labels[self.selected_label_idx] = (start, end, new_status)
            if self.edit_label_idx == self.selected_label_idx:
                self.edit_orig = (start, end, new_status)
            self.mark_info.setText(f"已改为 {self._status_text(new_status)} · 已自动保存")
            self.mark_info.setStyleSheet(f"color:{self._status_color(new_status)['color']};font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
            self._update_label_table()
            self._update_plot()
            self._auto_save()

    def _finalize_edit(self):
        if self.edit_label_idx >= 0 and self.edit_dragged and self.edit_orig:
            new_start, new_end, new_status = self.labels[self.edit_label_idx]
            if (new_start, new_end, new_status) != self.edit_orig:
                self._auto_save()
        self.edit_label_idx = -1
        self.edit_anchor = None
        self.edit_orig = None
        self.edit_dragged = False
        self.mark_info.setText("已退出编辑模式")
        self.mark_info.setStyleSheet("color:#64748b;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
        self._update_plot()

    def _on_scroll(self, event):
        if event.xdata is None or event.inaxes is None:
            return
        gui_ev = getattr(event, 'guiEvent', None)
        if gui_ev is None:
            return
        modifiers = gui_ev.modifiers()
        if not (modifiers & Qt.ControlModifier):
            return

        ax = event.inaxes
        mx = event.xdata
        xmin, xmax = ax.get_xlim()
        n_rows = len(self.dataframe)

        factor = 0.75 if event.button == 'up' else 1.333
        new_range = (xmax - xmin) * factor
        if new_range < 5:
            new_range = 5
        if new_range > n_rows:
            new_range = n_rows

        left_ratio = (mx - xmin) / max(xmax - xmin, 1)
        new_xmin = mx - left_ratio * new_range
        new_xmax = new_xmin + new_range

        if new_xmin < 1:
            new_xmin = 1
            new_xmax = new_xmin + new_range
        if new_xmax > n_rows:
            new_xmax = n_rows
            new_xmin = new_xmax - new_range

        ax.set_xlim(new_xmin, new_xmax)
        self._update_scrollbar()
        self.canvas.draw_idle()

    def _on_scrollbar_changed(self, val):
        ax = self.figure.axes[0] if self.figure.axes else None
        if ax is None:
            return
        xmin, xmax = ax.get_xlim()
        view_width = xmax - xmin
        new_xmin = val
        new_xmax = min(new_xmin + view_width, len(self.dataframe))
        ax.set_xlim(new_xmin, new_xmax)
        self.canvas.draw_idle()

    def _update_scrollbar(self):
        ax = self.figure.axes[0] if self.figure.axes else None
        if ax is None or self.dataframe is None:
            return
        n_rows = len(self.dataframe)
        xmin, xmax = ax.get_xlim()
        view_width = xmax - xmin
        max_val = max(1, n_rows - view_width + 1)

        self.h_scrollbar.blockSignals(True)
        self.h_scrollbar.setRange(1, max(2, int(max_val)))
        self.h_scrollbar.setValue(max(1, int(xmin)))
        self.h_scrollbar.setPageStep(max(1, int(view_width)))
        self.h_scrollbar.setSingleStep(max(1, int(view_width * 0.1)))
        self.h_scrollbar.setVisible(view_width < n_rows)
        self.h_scrollbar.blockSignals(False)

    def _add_label_interval(self, start, end, status):
        self.labels.append((start, end, status))
        self.selected_label_idx = len(self.labels) - 1
        self._update_label_table()
        cfg = self._status_color(status)
        self.mark_info.setText(f"已添加[{cfg['label']}]: [{start}, {end}] ({end - start + 1} 行) · 已自动保存")
        self.mark_info.setStyleSheet(f"color:{cfg['color']};font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
        self._auto_save()

    def _update_label_table(self):
        self.label_table.setRowCount(0)
        self.label_table.setRowCount(len(self.labels))

        for i, (start, end, status) in enumerate(self.labels):
            idx_item = QTableWidgetItem(str(i + 1))
            idx_item.setTextAlignment(Qt.AlignCenter)
            self.label_table.setItem(i, 0, idx_item)

            start_item = QTableWidgetItem(str(start))
            self.label_table.setItem(i, 1, start_item)

            end_item = QTableWidgetItem(str(end))
            self.label_table.setItem(i, 2, end_item)

            cfg = self._status_color(status)
            status_item = QTableWidgetItem(cfg['label'])
            status_item.setForeground(QColor(cfg['color']))
            self.label_table.setItem(i, 3, status_item)

            length_item = QTableWidgetItem(str(end - start + 1))
            self.label_table.setItem(i, 4, length_item)

        self.label_count_label.setText(f"共 {len(self.labels)} 个区间")

        if self.selected_label_idx >= 0 and self.selected_label_idx < len(self.labels):
            self.label_table.selectRow(self.selected_label_idx)

    def _on_label_selection_changed(self):
        selected = self.label_table.selectedItems()
        if selected:
            self.selected_label_idx = selected[0].row()
        else:
            self.selected_label_idx = -1
        self._update_plot()

    def _on_label_double_clicked(self, row, col):
        if 0 <= row < len(self.labels):
            start, end, _ = self.labels[row]
            self.canvas.setFocus()
            ax = self.figure.axes[0] if self.figure.axes else None
            if ax is not None:
                x_range = end - start + 1
                padding = max(x_range * 0.3, 10)
                ax.set_xlim(start - padding, end + padding)
                self.canvas.draw_idle()

    def _delete_selected_label(self):
        selected = self.label_table.selectedItems()
        if not selected:
            QMessageBox.information(self, "提示", "请先在表格中选中要删除的区间")
            return
        row = selected[0].row()
        if 0 <= row < len(self.labels):
            removed = self.labels.pop(row)
            self.selected_label_idx = -1
            self.mark_info.setText(f"已删除: [{removed[0]}, {removed[1]}] · 已自动保存")
            self.mark_info.setStyleSheet("color:#fbbf24;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
            self._update_label_table()
            self._update_plot()
            self._auto_save()

    def _clear_all_labels(self):
        if not self.labels:
            return
        reply = QMessageBox.question(self, "确认清空",
            f"确定要清空全部 {len(self.labels)} 个标注区间吗？",
            QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.labels.clear()
            self.selected_label_idx = -1
            self.mark_info.setText("已清空全部标注区间 · 已自动保存")
            self.mark_info.setStyleSheet("color:#64748b;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
            self._update_label_table()
            self._update_plot()
            self._auto_save()

    def _complete_normal(self):
        if self.dataframe is None:
            return
        n_rows = len(self.dataframe)
        if not self.labels:
            self.labels.append((1, n_rows, 0))
            self.selected_label_idx = 0
            self._update_label_table()
            self._update_plot()
            self._auto_save()
            self.mark_info.setText("无已标注区间，整段填充为正常 · 已自动保存")
            self.mark_info.setStyleSheet("color:#4ade80;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
            return

        sorted_labels = sorted(self.labels, key=lambda x: x[0])
        gaps = []
        last_end = 0

        for start, end, _ in sorted_labels:
            if start > last_end + 1:
                gaps.append((last_end + 1, start - 1, 0))
            last_end = max(last_end, end)

        if last_end < n_rows:
            gaps.append((last_end + 1, n_rows, 0))

        if not gaps:
            QMessageBox.information(self, "提示", "所有区域已被标注，无需补全")
            return

        reply = QMessageBox.question(self, "确认正常补全",
            f"将 {len(gaps)} 个未被标注的区域填充为「正常(0)」？",
            QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes:
            return

        self.labels.extend(gaps)
        self.labels.sort(key=lambda x: x[0])
        self.selected_label_idx = -1
        self._update_label_table()
        self._update_plot()
        self._auto_save()
        self.mark_info.setText(f"已补全 {len(gaps)} 个正常区间 · 已自动保存")
        self.mark_info.setStyleSheet("color:#4ade80;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")

    def _cancel_marking(self):
        self.marking = False
        self.drag_start = None
        self.drag_end = None

    def _show_help(self):
        help_text = (
            "快捷键:\n"
            "  0/1/2    - 切换标注模式 (编辑时=改标签)\n"
            "  Ctrl+滚轮 - 以鼠标位置为中心缩放横轴\n"
            "  底部横条  - 横向平移视图\n"
            "  Ctrl+S   - 保存标签到文件\n"
            "  Ctrl+L   - 选择显示列\n"
            "  Ctrl+O   - 打开数据目录\n"
            "  Del      - 删除选中的区间\n"
            "  Esc      - 退出编辑/取消拖拽标记\n"
            "  H        - 显示此帮助\n"
            "  左键拖拽  - 空白区=新建标记, 区间上=编辑\n"
            "  右键区间  - 弹出菜单改标签/删除\n"
            "  双击表格  - 导航跳转到对应区间\n\n"
            "编辑模式: 拖拽区间中间=平移 拖拽边线=缩放 0/1/2=改标签\n\n"
            "菜单栏:\n"
            "  文件 → 保存标签 / 打开数据目录\n"
            "  视图 → 选择显示列 / 自动选择默认列\n\n"
            "配置文件:\n"
            "  annotator_config.json 保存数据目录、标签目录"
        )
        QMessageBox.information(self, "快捷键帮助", help_text)

    def keyPressEvent(self, event: QKeyEvent):
        key = event.key()

        if key == Qt.Key_Escape:
            if self.edit_label_idx >= 0:
                if self.edit_orig:
                    self.labels[self.edit_label_idx] = self.edit_orig
                self.edit_label_idx = -1
                self.edit_anchor = None
                self.edit_orig = None
                self.edit_dragged = False
                self.mark_info.setText("已退出编辑模式 (已还原)")
                self.mark_info.setStyleSheet("color:#64748b;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
                self._update_label_table()
                self._update_plot()
                return
            if self.marking:
                self._cancel_marking()
                self.mark_info.setText("已取消标记")
                self.mark_info.setStyleSheet("color:#64748b;font-size:11px;padding:2px 4px;background:#0d0d0d;border-radius:4px")
                self._update_plot()
                return

        if key == Qt.Key_Delete or key == Qt.Key_Backspace:
            self._delete_selected_label()
            return

        if key == Qt.Key_0:
            if self.edit_label_idx >= 0:
                self._change_label_status(0)
            else:
                self.mode_radios[0].setChecked(True)
            return

        if key == Qt.Key_1:
            if self.edit_label_idx >= 0:
                self._change_label_status(1)
            else:
                self.mode_radios[1].setChecked(True)
            return

        if key == Qt.Key_2:
            if self.edit_label_idx >= 0:
                self._change_label_status(2)
            else:
                self.mode_radios[2].setChecked(True)
            return

        if key == Qt.Key_H:
            self._show_help()
            return

        if key == Qt.Key_L and event.modifiers() & Qt.ControlModifier:
            self._show_column_dialog()
            return

        super().keyPressEvent(event)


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
