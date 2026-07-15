#!/usr/bin/env python3
"""数据特征筛选工具 - 按需勾选列，批量导出"""

import sys
import os
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTreeWidget, QTreeWidgetItem, QPushButton, QLabel, QFileDialog,
    QSplitter, QGroupBox, QCheckBox, QScrollArea, QHeaderView,
    QTableWidget, QTableWidgetItem, QProgressBar, QMessageBox,
    QLineEdit, QStyleFactory, QTabWidget, QFrame, QSizePolicy, QAbstractItemView
)
from PySide6.QtCore import Qt, Signal, QThread
from PySide6.QtGui import QColor, QFont, QPalette, QBrush

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "dataset" / "raw"
LABEL_DIR = BASE_DIR / "dataset" / "labels"
OUTPUT_DIR = BASE_DIR / "dataset" / "selected"


def read_csv_fixed(filepath, **kwargs):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    lines = content.splitlines()
    header = lines[0]
    data_lines = [line.rstrip(",") for line in lines[1:] if line.strip()]
    return pd.read_csv(io.StringIO(header + "\n" + "\n".join(data_lines)), **kwargs)


def compute_column_stats(file_id, raw_dir, label_dir):
    """Compute per-column statistics for a given file ID."""
    fn = raw_dir / f"{file_id}.csv"
    label_fn = label_dir / f"{file_id}_clean.txt"

    df = read_csv_fixed(fn)
    labels = pd.read_csv(label_fn)

    status = np.zeros(len(df), dtype=int)
    for _, row in labels.iterrows():
        status[row['start_index'] - 1:row['end_index']] = row['status']

    stats = []
    for col in df.columns:
        vals = pd.to_numeric(df[col], errors='coerce')
        if vals.isna().all():
            stats.append({
                'name': col, 'type': 'string', 'variance': 0,
                'norm_mean': np.nan, 'anom_mean': np.nan, 'diff_pct': 0,
                'distinct_count': df[col].nunique()
            })
        else:
            norm_vals = vals[status == 0].dropna()
            anom_vals = vals[status == 1].dropna()
            nm = norm_vals.mean() if len(norm_vals) > 0 else np.nan
            am = anom_vals.mean() if len(anom_vals) > 0 else np.nan
            diff = abs(am - nm) / abs(nm) * 100 if (not np.isnan(nm) and abs(nm) > 1e-8) else 0

            stats.append({
                'name': col, 'type': 'numeric',
                'variance': vals.var() if not vals.isna().all() else 0,
                'norm_mean': nm, 'anom_mean': am, 'diff_pct': diff,
                'distinct_count': df[col].nunique()
            })
    return stats


def classify_column(name):
    """Return (category, axis) for a column."""
    c = name
    axis = ''
    if c.startswith('X轴') or c.startswith('X'): axis = 'X'
    elif c.startswith('Y轴') or c.startswith('Y'): axis = 'Y'
    elif c.startswith('Z轴') or c.startswith('Z'): axis = 'Z'

    if c in ['时间', '设备名称', '片上时间()']: return ('基础信息', '')
    if '温度' in c: return ('温度', '')
    if '谱能量' in c and '带' in c: return ('谱能量带', axis)
    if ('谱' in c and '总能量' in c) or '谱总能量' in c: return ('谱总能量', axis)
    if '谱能量' in c: return ('谱能量点', axis)
    if '故障诊断' in c: return ('故障诊断', axis)
    if '振动频率' in c: return ('振动频率', axis)
    if '幅值(g)' in c and '加速度' in c: return ('加速度幅值', axis)
    if '速度幅值' in c: return ('速度幅值', axis)
    if '位移幅值' in c: return ('位移幅值', axis)
    if any(k in c for k in ['波峰因素', '峭度值', '绝对平均值', '方差', '方根幅值',
                              '波形指标', '峰值指标', '脉冲系数', '偏斜度', 'RMS']):
        return ('统计特征', axis)
    if '加速度' in c: return ('加速度原始', axis)
    return ('其他', axis)


class LoadStatsWorker(QThread):
    finished = Signal(list)
    progress = Signal(int)

    def __init__(self, file_id, raw_dir, label_dir):
        super().__init__()
        self.file_id = file_id
        self.raw_dir = raw_dir
        self.label_dir = label_dir

    def run(self):
        stats = compute_column_stats(self.file_id, self.raw_dir, self.label_dir)
        self.finished.emit(stats)


class FeatureSelector(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("数据特征筛选工具")
        self.resize(1400, 850)

        self.raw_dir = RAW_DIR
        self.label_dir = LABEL_DIR
        self.current_file_id = "1"
        self.column_stats = []
        self.checkboxes = {}  # col_name -> QCheckBox
        self.categories = {}  # category -> [col_names]
        self.index_checkbox = None  # 序号 checkbox
        self.dataframe = None
        self.labels_df = None

        self._setup_ui()
        self._apply_dark_theme()
        self._load_files()
        self._load_stats("1")

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # === LEFT: file list ===
        left = QVBoxLayout()
        left.setSpacing(6)

        # input path
        left.addWidget(QLabel("输入目录"))
        in_row = QHBoxLayout()
        self.in_path = QLineEdit(str(RAW_DIR))
        self.in_path.setStyleSheet("background:#0f172a;border:1px solid #334155;padding:4px 8px;border-radius:4px;color:#e2e8f0")
        in_row.addWidget(self.in_path)
        btn_browse_in = QPushButton("...")
        btn_browse_in.setMaximumWidth(36)
        btn_browse_in.clicked.connect(self._browse_input)
        btn_browse_in.setStyleSheet("background:#334155;border:1px solid #475569;color:#e2e8f0;border-radius:4px;padding:4px 8px")
        in_row.addWidget(btn_browse_in)
        left.addLayout(in_row)

        lbl = QLabel("数据文件")
        lbl.setStyleSheet("font-weight:bold;font-size:13px;color:#38bdf8")
        left.addWidget(lbl)

        self.file_list = QTreeWidget()
        self.file_list.setHeaderHidden(True)
        self.file_list.setIndentation(12)
        self.file_list.setMaximumWidth(220)
        self.file_list.itemClicked.connect(self._on_file_clicked)
        left.addWidget(self.file_list)

        # output path
        left.addWidget(QLabel("输出目录"))
        out_row = QHBoxLayout()
        self.out_path = QLineEdit(str(OUTPUT_DIR))
        self.out_path.setStyleSheet("background:#0f172a;border:1px solid #334155;padding:4px 8px;border-radius:4px;color:#e2e8f0")
        out_row.addWidget(self.out_path)
        btn_browse = QPushButton("...")
        btn_browse.setMaximumWidth(36)
        btn_browse.clicked.connect(self._browse_output)
        btn_browse.setStyleSheet("background:#334155;border:1px solid #475569;color:#e2e8f0;border-radius:4px;padding:4px 8px")
        out_row.addWidget(btn_browse)
        left.addLayout(out_row)

        left.addStretch()
        root.addLayout(left)

        # === CENTER: column checklist ===
        center = QVBoxLayout()
        center.setSpacing(6)

        top_row = QHBoxLayout()
        self.file_info_label = QLabel("文件: -")
        self.file_info_label.setStyleSheet("color:#94a3b8;font-size:12px")
        top_row.addWidget(self.file_info_label)
        top_row.addStretch()

        btn_all = QPushButton("全选")
        btn_all.clicked.connect(lambda: self._toggle_all(True))
        btn_all.setStyleSheet(self._btn_style())
        btn_none = QPushButton("取消全选")
        btn_none.clicked.connect(lambda: self._toggle_all(False))
        btn_none.setStyleSheet(self._btn_style())
        btn_high = QPushButton("勾选高区分度 (差异>30%)")
        btn_high.clicked.connect(self._select_high_diff)
        btn_high.setStyleSheet(self._btn_style("#166534"))
        btn_smart = QPushButton("智能选择 (推荐)")
        btn_smart.clicked.connect(self._smart_select)
        btn_smart.setStyleSheet(self._btn_style("#1e3a5f"))

        top_row.addWidget(btn_all)
        top_row.addWidget(btn_none)
        top_row.addWidget(btn_high)
        top_row.addWidget(btn_smart)
        center.addLayout(top_row)

        self.progress = QProgressBar()
        self.progress.setMaximumHeight(6)
        self.progress.setVisible(False)
        self.progress.setStyleSheet("QProgressBar{background:#1e293b;border:none;border-radius:3px} QProgressBar::chunk{background:#38bdf8;border-radius:3px}")
        center.addWidget(self.progress)

        # Scrollable column groups
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setStyleSheet("QScrollArea{border:none;background:transparent}")
        self.col_container = QWidget()
        self.col_layout = QVBoxLayout(self.col_container)
        self.col_layout.setSpacing(4)
        self.col_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll.setWidget(self.col_container)
        center.addWidget(self.scroll, 1)

        # Preview label + count
        bottom_row = QHBoxLayout()
        self.selected_count_label = QLabel("已选: 0 列")
        self.selected_count_label.setStyleSheet("color:#38bdf8;font-weight:bold;font-size:13px")
        bottom_row.addWidget(self.selected_count_label)
        bottom_row.addStretch()
        self.btn_save = QPushButton("💾 导出选中列")
        self.btn_save.setStyleSheet(
            "QPushButton{background:#1e3a5f;border:1px solid #38bdf8;color:#38bdf8;padding:8px 24px;border-radius:6px;font-weight:bold;font-size:13px}"
            "QPushButton:hover{background:#2563eb;color:#fff}"
        )
        self.btn_save.clicked.connect(self._save_selected)
        bottom_row.addWidget(self.btn_save)
        center.addLayout(bottom_row)

        root.addLayout(center, 1)

        # === RIGHT: preview table ===
        right = QVBoxLayout()
        right.setSpacing(6)
        right_label = QLabel("数据预览 (前5行)")
        right_label.setStyleSheet("font-weight:bold;font-size:13px;color:#38bdf8")
        right.addWidget(right_label)

        self.preview_table = QTableWidget()
        self.preview_table.setStyleSheet("QTableWidget{background:#0f172a;border:1px solid #334155;gridline-color:#1e293b;color:#e2e8f0}")
        self.preview_table.horizontalHeader().setStyleSheet("QHeaderView::section{background:#1e293b;color:#94a3b8;border:1px solid #334155;padding:4px}")
        self.preview_table.verticalHeader().setStyleSheet("QHeaderView::section{background:#1e293b;color:#64748b;border:1px solid #334155;padding:2px}")
        self.preview_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        right.addWidget(self.preview_table, 1)

        root.addLayout(right, 1)

    def _btn_style(self, bg="#334155"):
        return f"QPushButton{{background:{bg};border:1px solid #475569;color:#cbd5e1;padding:5px 12px;border-radius:4px;font-size:11px}} QPushButton:hover{{background:#475569;color:#fff}}"

    def _apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #0f172a; color: #e2e8f0; font-family: -apple-system, 'Segoe UI', Roboto, sans-serif; }
            QTreeWidget { background: #1e293b; border: 1px solid #334155; border-radius: 6px; color: #cbd5e1; font-size: 12px; }
            QTreeWidget::item { padding: 4px 8px; border-radius: 3px; }
            QTreeWidget::item:hover { background: #334155; }
            QTreeWidget::item:selected { background: #1e3a5f; color: #38bdf8; }
            QScrollBar:vertical { background: #1e293b; width: 8px; border-radius: 4px; }
            QScrollBar::handle:vertical { background: #475569; border-radius: 4px; min-height: 30px; }
            QScrollBar::handle:vertical:hover { background: #64748b; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        """)

    def _load_files(self):
        raw_files = sorted(
            [f.name for f in self.raw_dir.glob("*.csv") if not f.name.endswith("_clean.csv")],
            key=lambda x: int(re.search(r"(\d+)", x).group(1))
        )
        root = QTreeWidgetItem(self.file_list, ["原始数据 .csv"])
        root.setFlags(root.flags() & ~Qt.ItemIsSelectable)
        font = QFont()
        font.setBold(True)
        root.setFont(0, font)
        for f in raw_files:
            item = QTreeWidgetItem(root, [f])
            item.setData(0, Qt.UserRole, f.replace('.csv', ''))
        root.setExpanded(True)

    def _on_file_clicked(self, item, col):
        fid = item.data(0, Qt.UserRole)
        if fid:
            self.current_file_id = fid
            self._load_stats(fid)

    def _load_stats(self, fid):
        self.file_info_label.setText(f"文件: {fid}.csv  —  加载中...")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.btn_save.setEnabled(False)

        self.worker = LoadStatsWorker(fid, self.raw_dir, self.label_dir)
        self.worker.finished.connect(self._on_stats_loaded)
        self.worker.start()

    def _on_stats_loaded(self, stats):
        self.column_stats = stats
        self.progress.setVisible(False)
        self.btn_save.setEnabled(True)
        self._build_column_ui()
        self._load_preview_data()
        self._update_selected_count()

    def _build_column_ui(self):
        # Clear
        while self.col_layout.count():
            child = self.col_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        self.checkboxes.clear()
        self.categories.clear()

        # 序号 checkbox (like clean CSV's "index" column)
        idx_grp = QGroupBox()
        idx_grp.setStyleSheet("QGroupBox{background:#1e293b;border:1px solid #38bdf8;border-radius:6px;margin-top:8px;padding-top:16px;font-weight:bold;color:#38bdf8;font-size:12px} QGroupBox::title{subcontrol-origin:margin;left:10px;padding:0 4px}")
        idx_layout = QHBoxLayout()
        idx_layout.setContentsMargins(8, 4, 8, 6)
        self.index_checkbox = QCheckBox("序号 (行索引, 从1开始)")
        self.index_checkbox.setToolTip("类似清洗数据中的 index 列，输出时作为第一列")
        self.index_checkbox.setStyleSheet("QCheckBox{color:#e2e8f0;font-size:11px;spacing:4px} QCheckBox::indicator{width:14px;height:14px;border:1px solid #475569;border-radius:3px;background:#0f172a} QCheckBox::indicator:checked{background:#38bdf8;border-color:#38bdf8}")
        self.index_checkbox.stateChanged.connect(self._update_selected_count)
        self.index_checkbox.setChecked(False)
        idx_layout.addWidget(self.index_checkbox)
        idx_layout.addStretch()
        idx_grp.setLayout(idx_layout)
        idx_grp.setTitle(" 序号")
        self.col_layout.addWidget(idx_grp)

        # Group columns by category + axis
        groups = {}
        for s in self.column_stats:
            cat, axis = classify_column(s['name'])
            key = f"{cat}"
            if axis: key += f" ({axis}轴)"
            if key not in groups:
                groups[key] = []
            groups[key].append(s)

        # Define a display order
        order = ['基础信息', '温度', '加速度原始', '加速度幅值', '速度幅值', '位移幅值',
                 '振动频率', '统计特征', '谱总能量', '谱能量带', '谱能量点', '故障诊断', '其他']
        sorted_groups = sorted(groups.items(), key=lambda x: order.index(x[0].split(' (')[0]) if x[0].split(' (')[0] in order else 99)

        for gname, gstats in sorted_groups:
            # Group header
            grp = QGroupBox()
            grp.setStyleSheet("QGroupBox{background:#1e293b;border:1px solid #334155;border-radius:6px;margin-top:8px;padding-top:16px;font-weight:bold;color:#38bdf8;font-size:12px} QGroupBox::title{subcontrol-origin:margin;left:10px;padding:0 4px}")

            layout = QHBoxLayout()
            layout.setSpacing(8)
            layout.setContentsMargins(8, 4, 8, 6)

            for s in gstats:
                name = s['name']
                diff = s['diff_pct']
                var = s['variance']

                # Determine color based on importance
                if s['type'] == 'string':
                    color = '#64748b'
                    tooltip = f"文本列，{s['distinct_count']} 个不同值"
                elif var < 1e-8:
                    color = '#475569'
                    tooltip = f"常数列 (方差≈0)，无信息量"
                elif diff > 100:
                    color = '#f87171'
                    tooltip = f"异常差异 +{diff:.0f}% — 高度区分"
                elif diff > 30:
                    color = '#fbbf24'
                    tooltip = f"异常差异 +{diff:.0f}% — 中等区分"
                elif diff > 5:
                    color = '#94a3b8'
                    tooltip = f"异常差异 +{diff:.0f}% — 低区分"
                else:
                    color = '#64748b'
                    tooltip = f"异常差异 +{diff:.0f}% — 几乎无区分"

                cb = QCheckBox(name)
                cb.setToolTip(tooltip)
                cb.setStyleSheet(f"QCheckBox{{color:{color};font-size:11px;spacing:4px}} QCheckBox::indicator{{width:14px;height:14px;border:1px solid #475569;border-radius:3px;background:#0f172a}} QCheckBox::indicator:checked{{background:#38bdf8;border-color:#38bdf8}}")
                cb.stateChanged.connect(self._update_selected_count)
                self.checkboxes[name] = cb
                layout.addWidget(cb)

            layout.addStretch()
            grp.setLayout(layout)
            grp.setTitle(f" {gname} ({len(gstats)}列)")
            self.col_layout.addWidget(grp)
            self.categories[gname] = [s['name'] for s in gstats]

        self.col_layout.addStretch()

        fid = self.current_file_id
        n = len(self.column_stats)
        self.file_info_label.setText(f"文件: {fid}.csv  —  {n} 列特征已加载 — 颜色=区分度 (红高/黄中/灰低/暗灰无用)")

    def _load_preview_data(self):
        try:
            fn = self.raw_dir / f"{self.current_file_id}.csv"
            self.dataframe = read_csv_fixed(fn)
            self._update_preview()
        except Exception as e:
            self.dataframe = None
            QMessageBox.warning(self, "加载失败", str(e))

    def _update_preview(self):
        selected = self._get_selected_columns()
        include_index = self.index_checkbox and self.index_checkbox.isChecked()
        if self.dataframe is None or (len(selected) == 0 and not include_index):
            self.preview_table.setRowCount(0)
            self.preview_table.setColumnCount(0)
            return

        cols = [c for c in selected if c in self.dataframe.columns]
        display_cols = (["序号"] if include_index else []) + cols
        preview = self.dataframe[cols].head(5) if cols else pd.DataFrame(index=range(5))

        self.preview_table.setColumnCount(len(display_cols))
        self.preview_table.setRowCount(5)
        self.preview_table.setHorizontalHeaderLabels(display_cols)

        ci = 0
        if include_index:
            for ri in range(5):
                item = QTableWidgetItem(str(ri + 1))
                item.setForeground(QColor("#38bdf8"))
                self.preview_table.setItem(ri, 0, item)
            ci = 1

        for cii, col in enumerate(cols):
            for ri in range(min(5, len(preview))):
                val = preview.iloc[ri, cii]
                item = QTableWidgetItem(str(val))
                item.setForeground(QColor("#e2e8f0"))
                self.preview_table.setItem(ri, ci + cii, item)

        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

    def _get_selected_columns(self):
        return [name for name, cb in self.checkboxes.items() if cb.isChecked()]

    def _update_selected_count(self):
        n = len(self._get_selected_columns())
        if self.index_checkbox and self.index_checkbox.isChecked():
            n += 1
        self.selected_count_label.setText(f"已选: {n} 列")
        self._update_preview()

    def _toggle_all(self, check):
        if self.index_checkbox:
            self.index_checkbox.setChecked(check)
        for cb in self.checkboxes.values():
            cb.setChecked(check)
        self._update_selected_count()

    def _select_high_diff(self):
        for s in self.column_stats:
            if s['type'] == 'numeric' and s['diff_pct'] > 30 and s['variance'] > 1e-8:
                self.checkboxes[s['name']].setChecked(True)
            elif s['type'] == 'string' and s['name'] in ['时间']:
                self.checkboxes[s['name']].setChecked(True)
        self._update_selected_count()

    def _smart_select(self):
        """Select the best features: drop constants, keep differentiating + basic info."""
        if self.index_checkbox:
            self.index_checkbox.setChecked(True)
        for s in self.column_stats:
            cb = self.checkboxes.get(s['name'])
            if not cb:
                continue
            name = s['name']
            # Always keep basic info
            if name in ['时间', '设备名称', '片上时间()']:
                cb.setChecked(True)
            elif name in ['温度(℃)']:
                cb.setChecked(False)  # temperature is constant
            elif s['type'] == 'numeric':
                if s['variance'] < 1e-8:
                    cb.setChecked(False)  # constant, skip
                elif s['diff_pct'] > 10:
                    cb.setChecked(True)  # useful differentiating feature
                elif '加速度' in name and '幅值' in name:
                    cb.setChecked(True)  # acceleration amplitude always useful
                elif '速度幅值' in name:
                    cb.setChecked(True)
                elif '位移幅值' in name:
                    cb.setChecked(True)
                elif '谱总能量' in name:
                    cb.setChecked(True)
                elif '振动频率' in name:
                    cb.setChecked(True)
                else:
                    cb.setChecked(False)
            else:
                cb.setChecked(False)

        self._update_selected_count()

    def _browse_input(self):
        d = QFileDialog.getExistingDirectory(self, "选择输入目录", str(self.raw_dir))
        if d:
            self.raw_dir = Path(d)
            self.in_path.setText(str(self.raw_dir))
            self.file_list.clear()
            self._load_files()

    def _browse_output(self):
        d = QFileDialog.getExistingDirectory(self, "选择输出目录", str(OUTPUT_DIR))
        if d:
            self.out_path.setText(d)

    def _save_selected(self):
        selected = self._get_selected_columns()
        include_index = self.index_checkbox and self.index_checkbox.isChecked()
        if not selected and not include_index:
            QMessageBox.warning(self, "提示", "请至少选择一列数据")
            return
        if self.dataframe is None:
            QMessageBox.warning(self, "提示", "请先加载数据")
            return

        out_dir = Path(self.out_path.text())
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{self.current_file_id}_selected.csv"

        cols = [c for c in selected if c in self.dataframe.columns]
        header = (["序号"] if include_index else []) + cols
        subset = self.dataframe[cols] if cols else None

        with open(out_file, "w", encoding="utf-8") as f:
            f.write(",".join(header) + "\n")
            for ri, (_, row) in enumerate(subset.iterrows() if subset is not None else [(i, {}) for i in range(len(self.dataframe))]):
                vals = []
                if include_index:
                    vals.append(str(ri + 1))
                if subset is not None:
                    vals.extend(str(v) for v in row)
                f.write(",".join(vals) + "\n")

        ncols = len(header)
        nrows = len(self.dataframe)
        QMessageBox.information(self, "导出成功",
            f"已保存 {ncols} 列 × {nrows} 行\n→ {out_file}")

        # Ask if batch export all files
        reply = QMessageBox.question(self, "批量导出",
            f"是否对所有 30 个文件应用相同选择，批量导出到 {out_dir}/ ?",
            QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self._batch_export(selected, out_dir)

    def _batch_export(self, selected, out_dir):
        all_files = sorted(
            [f.name for f in self.raw_dir.glob("*.csv") if not f.name.endswith("_clean.csv")],
            key=lambda x: int(re.search(r"(\d+)", x).group(1))
        )
        total = len(all_files)
        self.progress.setVisible(True)
        self.progress.setRange(0, total)
        self.btn_save.setEnabled(False)
        include_index = self.index_checkbox and self.index_checkbox.isChecked()

        for i, fname in enumerate(all_files, 1):
            fid = fname.replace('.csv', '')
            fn = self.raw_dir / fname
            if not fn.exists():
                continue
            try:
                df = read_csv_fixed(fn)
                cols = [c for c in selected if c in df.columns]
                header = (["序号"] if include_index else []) + cols
                subset = df[cols] if cols else None
                out_file = out_dir / f"{fid}_selected.csv"
                with open(out_file, "w", encoding="utf-8") as f:
                    f.write(",".join(header) + "\n")
                    for ri, (_, row) in enumerate(subset.iterrows() if subset is not None else [(j, {}) for j in range(len(df))]):
                        vals = []
                        if include_index:
                            vals.append(str(ri + 1))
                        if subset is not None:
                            vals.extend(str(v) for v in row)
                        f.write(",".join(vals) + "\n")
            except Exception as e:
                print(f"  [{fid}] 失败: {e}")
            self.progress.setValue(i)

        self.progress.setVisible(False)
        self.btn_save.setEnabled(True)
        QMessageBox.information(self, "批量导出完成",
            f"{total} 个文件已导出到 {out_dir}/  (每文件保留 {len(selected)} 列)")


def main():
    app = QApplication(sys.argv)
    app.setStyle(QStyleFactory.create("Fusion"))
    window = FeatureSelector()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
