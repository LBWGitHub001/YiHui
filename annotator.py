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
    QTreeWidget, QTreeWidgetItem, QPushButton, QLabel, QFileDialog,
    QScrollArea, QCheckBox, QGroupBox, QLineEdit, QSplitter,
    QStyleFactory,
)
from PySide6.QtCore import Qt

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure


BASE_DIR = Path(__file__).parent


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


class Annotator(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("数据集标注工具")
        self.resize(1600, 900)

        self.data_dir = BASE_DIR / "dataset" / "raw"
        self.current_file = None
        self.dataframe = None
        self.column_checkboxes = {}
        self.selected_columns = set()

        self._setup_ui()
        self._apply_theme()
        self._load_files()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        splitter = QSplitter(Qt.Horizontal)

        # === LEFT: folder + file list ===
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        left_layout.addWidget(QLabel("输入目录"))
        in_row = QHBoxLayout()
        self.in_path = QLineEdit(str(self.data_dir))
        self.in_path.setStyleSheet("background:#0f172a;border:1px solid #334155;padding:4px 8px;border-radius:4px;color:#e2e8f0")
        in_row.addWidget(self.in_path)
        btn_in = QPushButton("...")
        btn_in.setMaximumWidth(36)
        btn_in.clicked.connect(self._browse_input)
        btn_in.setStyleSheet("background:#334155;border:1px solid #475569;color:#e2e8f0;border-radius:4px;padding:4px 8px")
        in_row.addWidget(btn_in)
        left_layout.addLayout(in_row)

        left_layout.addWidget(QLabel("CSV 文件"))
        self.file_list = QTreeWidget()
        self.file_list.setHeaderHidden(True)
        self.file_list.setIndentation(0)
        self.file_list.itemClicked.connect(self._on_file_clicked)
        left_layout.addWidget(self.file_list)

        splitter.addWidget(left)

        # === CENTER: column selector + chart ===
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(6)

        self.file_info_label = QLabel("选择一个 CSV 文件")
        self.file_info_label.setStyleSheet("color:#94a3b8;font-size:12px")
        center_layout.addWidget(self.file_info_label)

        self.col_scroll = QScrollArea()
        self.col_scroll.setWidgetResizable(True)
        self.col_scroll.setMaximumHeight(160)
        self.col_scroll.setStyleSheet("QScrollArea{border:1px solid #334155;border-radius:4px;background:#1e293b}")
        self.col_container = QWidget()
        self.col_layout = QVBoxLayout(self.col_container)
        self.col_layout.setSpacing(2)
        self.col_layout.setContentsMargins(8, 4, 8, 4)
        self.col_scroll.setWidget(self.col_container)
        center_layout.addWidget(self.col_scroll)

        # matplotlib figure
        self.figure = Figure(figsize=(10, 6), dpi=100, facecolor='#0f172a')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("background:#0f172a")
        self.toolbar = NavigationToolbar(self.canvas, self)
        center_layout.addWidget(self.toolbar)
        center_layout.addWidget(self.canvas, 1)

        splitter.addWidget(center)

        splitter.setSizes([260, 1340])
        root.addWidget(splitter)

    def _apply_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #0f172a; color: #e2e8f0; font-family: -apple-system, 'Segoe UI', Roboto, sans-serif; font-size: 12px; }
            QTreeWidget { background: #1e293b; border: 1px solid #334155; border-radius: 6px; color: #cbd5e1; }
            QTreeWidget::item { padding: 4px 8px; border-radius: 3px; }
            QTreeWidget::item:hover { background: #334155; }
            QTreeWidget::item:selected { background: #1e3a5f; color: #38bdf8; }
            QScrollBar:vertical { background: #1e293b; width: 8px; border-radius: 4px; }
            QScrollBar::handle:vertical { background: #475569; border-radius: 4px; min-height: 30px; }
            QScrollBar::handle:vertical:hover { background: #64748b; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QCheckBox { color: #e2e8f0; spacing: 4px; font-size: 11px; }
            QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #475569; border-radius: 3px; background: #0f172a; }
            QCheckBox::indicator:checked { background: #38bdf8; border-color: #38bdf8; }
            QGroupBox { background: #1e293b; border: 1px solid #334155; border-radius: 6px; margin-top: 8px; padding-top: 14px; font-weight: bold; color: #38bdf8; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QLabel { color: #38bdf8; font-weight: bold; font-size: 12px; }
        """)

    def _browse_input(self):
        d = QFileDialog.getExistingDirectory(self, "选择数据目录", str(self.data_dir))
        if d:
            self.data_dir = Path(d)
            self.in_path.setText(str(self.data_dir))
            self.file_list.clear()
            self._load_files()

    def _load_files(self):
        csv_files = sorted(self.data_dir.glob("*.csv"),
                           key=lambda x: (int(re.search(r"(\d+)", x.stem).group(1))
                                          if re.search(r"(\d+)", x.stem) else 0))
        for f in csv_files:
            item = QTreeWidgetItem(self.file_list, [f.name])
            item.setData(0, Qt.UserRole, str(f))

    def _on_file_clicked(self, item, col):
        filepath = item.data(0, Qt.UserRole)
        if filepath:
            self.current_file = filepath
            self._load_data(filepath)

    def _load_data(self, filepath):
        try:
            self.dataframe = read_csv_fixed(filepath)
        except Exception as e:
            self.file_info_label.setText(f"加载失败: {e}")
            return

        n_rows, n_cols = self.dataframe.shape
        fname = Path(filepath).name
        self.file_info_label.setText(f"{fname}  —  {n_rows} 行 × {n_cols} 列")
        self._build_column_ui()
        self._auto_select_defaults()
        self._update_plot()

    def _build_column_ui(self):
        while self.col_layout.count():
            child = self.col_layout.takeAt(0)
            if child.widget():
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
            grp = QGroupBox(f" {gname} ({len(gcols)}列)")
            layout = QHBoxLayout()
            layout.setSpacing(6)
            layout.setContentsMargins(8, 4, 8, 6)

            for cname in gcols:
                cb = QCheckBox(cname)
                cb.toggled.connect(lambda checked, c=cname: self._on_col_toggle(c, checked))
                self.column_checkboxes[cname] = cb
                layout.addWidget(cb)

            layout.addStretch()
            grp.setLayout(layout)
            self.col_layout.addWidget(grp)

    def _auto_select_defaults(self):
        for cname, cb in self.column_checkboxes.items():
            if '加速度幅值' in cname:
                cb.setChecked(True)
            else:
                cb.setChecked(False)

    def _on_col_toggle(self, col_name, checked):
        if checked:
            self.selected_columns.add(col_name)
        else:
            self.selected_columns.discard(col_name)
        self._update_plot()

    def _update_plot(self):
        self.figure.clear()
        if self.dataframe is None or not self.selected_columns:
            self.canvas.draw()
            return

        ax = self.figure.add_subplot(111)
        ax.set_facecolor('#0f172a')
        ax.tick_params(colors='#94a3b8', labelsize=8)
        ax.spines['bottom'].set_color('#334155')
        ax.spines['top'].set_color('#334155')
        ax.spines['left'].set_color('#334155')
        ax.spines['right'].set_color('#334155')
        ax.grid(True, alpha=0.15, color='#e2e8f0')
        ax.set_xlabel('Row Index', color='#94a3b8', fontsize=9)

        colors = ['#38bdf8', '#f472b6', '#34d399', '#fbbf24', '#a78bfa',
                  '#fb923c', '#f87171', '#2dd4bf', '#e879f9', '#4ade80']

        x = np.arange(len(self.dataframe))
        for i, cname in enumerate(sorted(self.selected_columns)):
            vals = pd.to_numeric(self.dataframe[cname], errors='coerce')
            if vals.isna().all():
                continue
            ax.plot(x, vals.values, linewidth=0.6, color=colors[i % len(colors)],
                    label=cname, alpha=0.85)

        if len(self.selected_columns) > 1:
            ax.legend(loc='upper right', fontsize=7,
                      facecolor='#1e293b', edgecolor='#334155',
                      labelcolor='#cbd5e1', ncol=min(3, len(self.selected_columns)))
        ax.set_title(Path(self.current_file).name, color='#38bdf8', fontsize=11, fontweight='bold')

        self.figure.tight_layout()
        self.canvas.draw()


def main():
    app = QApplication(sys.argv)
    app.setStyle(QStyleFactory.create("Fusion"))
    window = Annotator()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
