#!/usr/bin/env python3
"""传感器数据可视化仪表板"""

import http.server
import json
import os
import re
import urllib.parse
import io
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "dataset" / "raw"
LABEL_DIR = BASE_DIR / "dataset" / "labels"


def read_csv_fixed(filepath, **kwargs):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    lines = content.splitlines()
    header = lines[0]
    data_lines = [line.rstrip(",") for line in lines[1:] if line.strip()]
    cleaned = header + "\n" + "\n".join(data_lines)
    return pd.read_csv(io.StringIO(cleaned), **kwargs)


HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>传感器数据可视化</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#0f172a;color:#e2e8f0;min-height:100vh}
.header{background:#1e293b;border-bottom:1px solid #334155;padding:10px 20px;display:flex;align-items:center;justify-content:space-between}
.header h1{font-size:1.1rem;font-weight:600;color:#38bdf8}
.layout{display:flex;height:calc(100vh - 45px)}
.sidebar{width:260px;background:#1e293b;border-right:1px solid #334155;overflow-y:auto;padding:12px;flex-shrink:0}
.sidebar .section{margin-bottom:16px}
.sidebar .section-title{font-size:.75rem;color:#64748b;text-transform:uppercase;letter-spacing:.05em;margin-bottom:6px;padding-left:4px}
.file-btn{display:block;width:100%;text-align:left;padding:7px 10px;border-radius:6px;cursor:pointer;border:1px solid transparent;background:none;color:#94a3b8;font-size:.8rem;transition:all .12s;margin-bottom:2px}
.file-btn:hover{background:#334155;color:#e2e8f0}
.file-btn.active{background:#1e3a5f;border-color:#38bdf8;color:#38bdf8}
.file-btn .badge{font-size:.6rem;padding:1px 5px;border-radius:3px;margin-left:6px;background:#334155}
.main{flex:1;overflow-y:auto;padding:20px}
.toolbar{display:flex;gap:12px;margin-bottom:16px;flex-wrap:wrap;align-items:center}
.toolbar .info-box{background:#1e293b;border-radius:8px;padding:8px 14px;font-size:.78rem;color:#94a3b8;border:1px solid #334155}
.toolbar .info-box b{color:#e2e8f0}
.chart-panel{display:grid;gap:16px}
.chart-panel.cols2{grid-template-columns:1fr 1fr}
.chart-panel.cols3{grid-template-columns:1fr 1fr 1fr}
@media(max-width:1100px){.chart-panel.cols3{grid-template-columns:1fr}.chart-panel.cols2{grid-template-columns:1fr}}
.card{background:#1e293b;border-radius:10px;padding:14px;border:1px solid #334155}
.card h3{font-size:.82rem;color:#64748b;margin-bottom:8px;text-transform:uppercase;letter-spacing:.05em}
.card h3 .tag{font-weight:400;font-size:.7rem;color:#475569}
.plot-box{min-height:350px}
.col-sel{display:flex;flex-wrap:wrap;gap:4px;max-height:180px;overflow-y:auto;padding:4px;margin-bottom:8px}
.col-chip{padding:3px 10px;border-radius:14px;font-size:.7rem;cursor:pointer;border:1px solid #475569;color:#94a3b8;transition:.12s;white-space:nowrap}
.col-chip:hover{border-color:#38bdf8;color:#e2e8f0}
.col-chip.on{background:#1e3a5f;border-color:#38bdf8;color:#38bdf8}
.col-chip.cat{font-weight:700;font-size:.65rem;padding:3px 6px;background:#0f172a;border:none;cursor:default;width:100%;margin-top:4px;border-radius:3px;color:#475569}
table.stats{width:100%;border-collapse:collapse;font-size:.72rem}
table.stats th{color:#38bdf8;text-align:left;padding:5px 8px;border-bottom:1px solid #334155;position:sticky;top:0;background:#1e293b}
table.stats td{padding:5px 8px;border-bottom:1px solid #1e293b;max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
table.stats tr:hover td{background:#0f172a}
.empty-state{display:flex;align-items:center;justify-content:center;height:250px;color:#475569;font-size:.85rem}
.loader{display:flex;align-items:center;justify-content:center;height:80px}
.loader::after{content:'';width:22px;height:22px;border:3px solid #334155;border-top-color:#38bdf8;border-radius:50%;animation:spin .7s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
</style>
</head>
<body>
<div class="header">
  <h1>传感器数据可视化</h1>
  <span style="font-size:.75rem;color:#64748b" id="statusBar">选择文件开始</span>
</div>
<div class="layout">
  <div class="sidebar" id="sidebar"></div>
  <div class="main" id="mainContent">
    <div class="empty-state">请从左侧选择一个数据文件</div>
  </div>
</div>

<script>
const API = '/api';
let files = [];
let currentId = null;
let currentType = null; // 'raw' or 'clean'
let rawData = null, cleanData = null, labels = null, rawCols = [];

// ====== INIT ======
async function init() {
  const r = await fetch(API+'/files');
  files = await r.json();
  renderSidebar();
  if (files.length) selectFile('1', 'raw');
}
init();

// ====== SIDEBAR ======
function renderSidebar() {
  const raw = files.filter(f => !f.includes('_clean'));
  const clean = files.filter(f => f.includes('_clean'));
  const html = [
    '<div class="section"><div class="section-title">原始数据 (raw .csv)</div>',
    ...raw.map(f => {
      const id = f.replace('.csv','');
      return `<button class="file-btn" data-id="${id}" data-type="raw" onclick="selectFile('${id}','raw')">📄 ${id}.csv</button>`;
    }),
    '</div>',
    '<div class="section"><div class="section-title">清洗数据 (clean .csv)</div>',
    ...clean.map(f => {
      const id = f.replace('_clean.csv','');
      return `<button class="file-btn" data-id="${id}" data-type="clean" onclick="selectFile('${id}','clean')">📊 ${id}_clean.csv</button>`;
    }),
    '</div>'
  ].join('');
  document.getElementById('sidebar').innerHTML = html;
}

function selectFile(id, type) {
  currentId = id; currentType = type;
  document.querySelectorAll('.file-btn').forEach(b => b.classList.remove('active'));
  document.querySelector(`[data-id="${id}"][data-type="${type}"]`)?.classList.add('active');
  document.getElementById('statusBar').textContent = `当前: ${type==='raw'?id+'.csv':id+'_clean.csv'}`;
  rawData = null; cleanData = null; labels = null; rawCols = [];
  loadAndRender();
}

// ====== DATA LOADING ======
async function loadAndRender() {
  const mc = document.getElementById('mainContent');
  mc.innerHTML = '<div class="loader"></div>';

  try {
    const [rd, cd, lb, rcols] = await Promise.all([
      fetch(API+'/data/'+currentId).then(r=>r.json()),
      fetch(API+'/data/'+currentId+'/clean').then(r=>r.json()),
      fetch(API+'/labels/'+currentId).then(r=>r.json()),
      fetch(API+'/columns/'+currentId).then(r=>r.json())
    ]);
    rawData = rd; cleanData = cd; labels = lb; rawCols = rcols;
    renderDashboard();
  } catch(e) {
    mc.innerHTML = `<div class="empty-state">加载失败: ${e.message}</div>`;
  }
}

// ====== DASHBOARD ======
function renderDashboard() {
  const mc = document.getElementById('mainContent');
  const hasRaw = rawData && rawData.data && rawData.data.length > 0;
  const hasClean = cleanData && cleanData.data && cleanData.data.length > 0;
  const hasLabels = labels && labels.length > 0;

  const n = hasRaw ? rawData.data.length : (hasClean ? cleanData.data.length : 0);
  const ncols = hasRaw ? rawCols.length : (hasClean ? cleanData.columns.length : 0);

  // build label ranges array for overlay
  // Labels use start_index/end_index (1-based), map to 0-based for arrays
  let labelRanges = [];
  if (hasLabels) {
    // Normalize to {start:0-based, end:0-based, status:0|1}
    labelRanges = labels.map(l => ({
      start: l.start_index - 1,
      end: l.end_index - 1,
      status: l.status
    }));
  }

  // Anomaly (status=1) regions as Plotly shapes
  let anomalyShapes = [];
  let labelSeg0=0, labelSeg1=0, labeledPts=0;
  if (hasLabels) {
    for (const l of labelRanges) {
      if (l.status === 1) {
        anomalyShapes.push({type:'rect',x0:l.start,x1:l.end+0.5,y0:0,y1:1,yref:'paper',
          fillcolor:'rgba(239,68,68,0.08)',line:{width:0}});
      }
      labeledPts += (l.end - l.start + 1);
    }
    labelSeg0 = labels.filter(l=>l.status===0).length;
    labelSeg1 = labels.filter(l=>l.status===1).length;
  }

  let html = '';

  // ---- INFO BAR ----
  html += `<div class="toolbar">
    <div class="info-box">文件: <b>${currentType==='raw'?currentId+'.csv':currentId+'_clean.csv'}</b></div>
    <div class="info-box">行数: <b>${n}</b></div>
    <div class="info-box">列数: <b>${ncols}</b></div>
    ${hasLabels ? `<div class="info-box">标签段: <b>${labels.length}</b> (正常${labelSeg0}/异常${labelSeg1}) · 标注行: <b>${labeledPts}</b></div>` : ''}
  </div>`;

  // ---- ROW 1: 3-axis acceleration overview ----
  // Pick acceleration amplitude columns from raw or use clean data
  html += '<div class="chart-panel cols3">';

  // Chart 1: Raw X/Y/Z accel amplitude (or clean if no raw)
  html += '<div class="card"><h3>加速度幅值 (g) <span class="tag">';
  if (hasRaw) {
    const xcol = rawCols.find(c=>c.includes('X加速度幅值'));
    const ycol = rawCols.find(c=>c.includes('Y加速度幅值'));
    const zcol = rawCols.find(c=>c.includes('Z加速度幅值'));
    html += '原始数据</span></h3><div class="plot-box" id="plotRawAccel"></div></div>';
    setTimeout(() => {
      const traces = [];
      if (xcol) traces.push({y:rawData.data.map(r=>r[xcol]),type:'scatter',mode:'lines',name:'X',line:{width:1.2,color:'#38bdf8'}});
      if (ycol) traces.push({y:rawData.data.map(r=>r[ycol]),type:'scatter',mode:'lines',name:'Y',line:{width:1.2,color:'#f472b6'}});
      if (zcol) traces.push({y:rawData.data.map(r=>r[zcol]),type:'scatter',mode:'lines',name:'Z',line:{width:1.2,color:'#34d399'}});
      Plotly.newPlot('plotRawAccel', traces, {
        margin:{t:10,r:10,b:35,l:45}, paper_bgcolor:'transparent', plot_bgcolor:'#0f172a',
        xaxis:{color:'#94a3b8',gridcolor:'#1e293b'}, yaxis:{color:'#94a3b8',gridcolor:'#1e293b'},
        shapes:anomalyShapes, showlegend:true, legend:{font:{color:'#94a3b8',size:9},orientation:'h',y:1.15},
        height:280
      }, {responsive:true});
    }, 30);
  } else {
    html += '清洗数据</span></h3><div class="plot-box" id="plotRawAccel"></div></div>';
    setTimeout(() => {
      const cols = cleanData.columns.slice(1);
      const cls = ['#38bdf8','#f472b6','#34d399'];
      const traces = cols.map((c,i) => ({
        x:cleanData.data.map(r=>r[cleanData.columns[0]]),
        y:cleanData.data.map(r=>r[c]), type:'scatter', mode:'lines', name:c.replace('_acc_amp_g',''),
        line:{width:1.2,color:cls[i]}
      }));
      Plotly.newPlot('plotRawAccel', traces, {
        margin:{t:10,r:10,b:35,l:45}, paper_bgcolor:'transparent', plot_bgcolor:'#0f172a',
        xaxis:{color:'#94a3b8',gridcolor:'#1e293b'}, yaxis:{color:'#94a3b8',gridcolor:'#1e293b'},
        shapes:anomalyShapes, showlegend:true, legend:{font:{color:'#94a3b8',size:9},orientation:'h',y:1.15},
        height:280
      }, {responsive:true});
    }, 30);
  }

  // Chart 2: Temperature
  html += '<div class="card"><h3>温度 (℃) <span class="tag">原始</span></h3><div class="plot-box" id="plotTemp"></div></div>';
  setTimeout(() => {
    if (hasRaw && rawCols.some(c=>c.includes('温度'))) {
      const tcol = rawCols.find(c=>c.includes('温度'));
      const vals = rawData.data.map(r=>r[tcol]);
      Plotly.newPlot('plotTemp', [{
        y:vals, type:'scatter', mode:'lines', name:'温度', line:{width:1.5,color:'#fbbf24'}
      }], {
        margin:{t:10,r:10,b:35,l:45}, paper_bgcolor:'transparent', plot_bgcolor:'#0f172a',
        xaxis:{color:'#94a3b8',gridcolor:'#1e293b'}, yaxis:{color:'#94a3b8',gridcolor:'#1e293b'},
        shapes:anomalyShapes, showlegend:false, height:280
      }, {responsive:true});
    }
  }, 40);

  // Chart 3: Label distribution
  html += '<div class="card"><h3>标签分布 <span class="tag">状态 0/1</span></h3><div class="plot-box" id="plotLabels"></div></div>';
  setTimeout(() => {
    if (hasLabels) {
      const xs=[],ys=[],cs=[];
      const colormap = {0:'#22c55e',1:'#ef4444'};
      for (const l of labelRanges) {
        for (let i=l.start;i<=l.end;i++) {
          xs.push(i); ys.push(l.status); cs.push(colormap[l.status]);
        }
      }
      Plotly.newPlot('plotLabels', [{
        x:xs, y:ys, type:'scatter', mode:'markers',
        marker:{color:cs,size:4,opacity:.6}, name:'标签'
      }], {
        margin:{t:10,r:10,b:35,l:40}, paper_bgcolor:'transparent', plot_bgcolor:'#0f172a',
        xaxis:{title:'行索引',color:'#94a3b8',gridcolor:'#1e293b'},
        yaxis:{color:'#94a3b8',gridcolor:'#1e293b',tickvals:[0,1],ticktext:['正常','异常'],range:[-0.1,1.1]},
        showlegend:false, height:280
      }, {responsive:true});
    }
  }, 50);

  html += '</div>'; // end row 1

  // ---- ROW 2: Raw vs Clean comparison ----
  if (hasRaw && hasClean) {
    html += '<div class="chart-panel cols2">';
    html += '<div class="card"><h3>原始数据 X/Y/Z 加速度幅值 (带标签)</h3><div class="plot-box" id="plotRawXYZ"></div></div>';
    html += '<div class="card"><h3>清洗数据 X/Y/Z 加速度幅值 (带标签)</h3><div class="plot-box" id="plotCleanXYZ"></div></div>';
    html += '</div>';
    setTimeout(() => {
      const xc = rawCols.find(c=>c.includes('X加速度幅值'));
      const yc = rawCols.find(c=>c.includes('Y加速度幅值'));
      const zc = rawCols.find(c=>c.includes('Z加速度幅值'));
      if (xc) {
        Plotly.newPlot('plotRawXYZ', [
          {y:rawData.data.map(r=>r[xc]),type:'scatter',mode:'lines',name:'X',line:{width:1,color:'#38bdf8'}},
          {y:rawData.data.map(r=>r[yc]),type:'scatter',mode:'lines',name:'Y',line:{width:1,color:'#f472b6'}},
          {y:rawData.data.map(r=>r[zc]),type:'scatter',mode:'lines',name:'Z',line:{width:1,color:'#34d399'}}
        ], {
          margin:{t:10,r:10,b:35,l:45}, paper_bgcolor:'transparent', plot_bgcolor:'#0f172a',
          xaxis:{color:'#94a3b8',gridcolor:'#1e293b'}, yaxis:{color:'#94a3b8',gridcolor:'#1e293b'},
          shapes:anomalyShapes, showlegend:true, legend:{font:{color:'#94a3b8',size:8},orientation:'h',y:1.15},
          height:300
        }, {responsive:true});
      }
      const ccols = cleanData.columns.slice(1);
      const cls = ['#38bdf8','#f472b6','#34d399'];
      Plotly.newPlot('plotCleanXYZ', ccols.map((c,i) => ({
        x:cleanData.data.map(r=>r[cleanData.columns[0]]),
        y:cleanData.data.map(r=>r[c]), type:'scatter', mode:'lines', name:c.replace('_acc_amp_g',''),
        line:{width:1,color:cls[i]}
      })), {
        margin:{t:10,r:10,b:35,l:45}, paper_bgcolor:'transparent', plot_bgcolor:'#0f172a',
        xaxis:{color:'#94a3b8',gridcolor:'#1e293b'}, yaxis:{color:'#94a3b8',gridcolor:'#1e293b'},
        shapes:anomalyShapes, showlegend:true, legend:{font:{color:'#94a3b8',size:8},orientation:'h',y:1.15},
        height:300
      }, {responsive:true});
    }, 60);
  }

  // ---- ROW 3: Velocity & Displacement ----
  if (hasRaw) {
    html += '<div class="chart-panel cols2">';
    const vcols = rawCols.filter(c => c.includes('速度幅值') && !c.includes('RMS'));
    const dcols = rawCols.filter(c => c.includes('位移幅值') && !c.includes('RMS'));
    if (vcols.length) {
      html += '<div class="card"><h3>速度幅值 (mm/s)</h3><div class="plot-box" id="plotVel"></div></div>';
    }
    if (dcols.length) {
      html += '<div class="card"><h3>位移幅值 (um)</h3><div class="plot-box" id="plotDisp"></div></div>';
    }
    html += '</div>';
    setTimeout(() => {
      if (vcols.length) {
        const pcls = ['#38bdf8','#f472b6','#34d399'];
        Plotly.newPlot('plotVel', vcols.map((c,i)=>({
          y:rawData.data.map(r=>r[c]),type:'scatter',mode:'lines',name:c.slice(0,1),line:{width:1,color:pcls[i%3]}
        })), {
          margin:{t:10,r:10,b:35,l:45}, paper_bgcolor:'transparent', plot_bgcolor:'#0f172a',
          xaxis:{color:'#94a3b8',gridcolor:'#1e293b'}, yaxis:{color:'#94a3b8',gridcolor:'#1e293b'},
          shapes:anomalyShapes, showlegend:true, legend:{font:{color:'#94a3b8',size:8},orientation:'h',y:1.15},
          height:280
        }, {responsive:true});
      }
      if (dcols.length) {
        const pcls = ['#38bdf8','#f472b6','#34d399'];
        Plotly.newPlot('plotDisp', dcols.map((c,i)=>({
          y:rawData.data.map(r=>r[c]),type:'scatter',mode:'lines',name:c.slice(0,1),line:{width:1,color:pcls[i%3]}
        })), {
          margin:{t:10,r:10,b:35,l:45}, paper_bgcolor:'transparent', plot_bgcolor:'#0f172a',
          xaxis:{color:'#94a3b8',gridcolor:'#1e293b'}, yaxis:{color:'#94a3b8',gridcolor:'#1e293b'},
          shapes:anomalyShapes, showlegend:true, legend:{font:{color:'#94a3b8',size:8},orientation:'h',y:1.15},
          height:280
        }, {responsive:true});
      }
    }, 70);
  }

  // ---- ROW 4: Custom column selector ----
  if (hasRaw && rawCols.length > 10) {
    const groups = groupColumns(rawCols);
    let selHtml = '<div class="card"><h3>自选列时序图 <span class="tag">点击下方列名添加</span></h3><div class="col-sel">';
    const gnames = {time_temp:'时间/温度',accel:'加速度/幅值',vel:'速度',disp:'位移',freq:'频率/振动/谱能量',diag:'故障诊断',other:'其他'};
    for (const [gk, gcols] of Object.entries(groups)) {
      if (!gcols.length) continue;
      selHtml += `<span class="col-chip cat">${gnames[gk]||gk}</span>`;
      for (const c of gcols) {
        selHtml += `<span class="col-chip" data-col="${escapeHtml(c)}" onclick="toggleCustomCol(this)">${c}</span>`;
      }
    }
    selHtml += '</div><div class="plot-box" id="plotCustom"></div></div>';
    html += selHtml;

    // Store for later
    setTimeout(() => { window._customGroups = groups; window._customDrawn = false; }, 80);
  }

  // ---- ROW 5: Statistics table & box plot ----
  html += '<div class="card"><h3>统计摘要 <span class="tag">前25个数值列</span></h3>';
  html += '<div style="max-height:300px;overflow-y:auto;margin-bottom:12px"><table class="stats"><thead><tr><th>列名</th><th>Min</th><th>P25</th><th>中位数</th><th>均值</th><th>P75</th><th>Max</th><th>标准差</th></tr></thead><tbody id="statsBody"></tbody></table></div>';
  html += '<div class="plot-box" id="plotBox" style="min-height:300px"></div></div>';

  mc.innerHTML = html;

  // Render stats after DOM update
  setTimeout(() => {
    const data = hasRaw ? rawData : cleanData;
    const cols = hasRaw ? rawCols : data.columns;
    const numCols = cols.filter(c => {
      return data.data.some(r => r[c] != null && !isNaN(r[c]));
    });
    renderStats(numCols.slice(0,25), data.data);
    renderBoxPlot(numCols.slice(0,18), data.data);
  }, 120);
}

// ====== CUSTOM COLUMN SELECTOR ======
window._selectedCustomCols = new Set();
function toggleCustomCol(el) {
  const col = el.dataset.col;
  if (window._selectedCustomCols.has(col)) {
    window._selectedCustomCols.delete(col);
    el.classList.remove('on');
  } else {
    window._selectedCustomCols.add(col);
    el.classList.add('on');
  }
  renderCustomPlot();
}
function renderCustomPlot() {
  if (!rawData || window._selectedCustomCols.size===0) {
    const el = document.getElementById('plotCustom');
    if (el) el.innerHTML = '';
    return;
  }
  const cols = [...window._selectedCustomCols];
  const pcls = ['#38bdf8','#f472b6','#fbbf24','#34d399','#a78bfa','#fb923c','#f87171','#2dd4bf','#e879f9','#4ade80'];
  const anomalyShapes = [];
  if (labels) {
    for (const l of labels) {
      if (l.status===1) anomalyShapes.push({type:'rect',x0:l.start_index-1,x1:l.end_index-0.5,y0:0,y1:1,yref:'paper',
        fillcolor:'rgba(239,68,68,0.08)',line:{width:0}});
    }
  }
  Plotly.newPlot('plotCustom', cols.map((c,i) => ({
    y:rawData.data.map(r=>r[c]), type:'scatter', mode:'lines', name:c, line:{width:1,color:pcls[i%pcls.length]}
  })), {
    margin:{t:10,r:20,b:35,l:55}, paper_bgcolor:'transparent', plot_bgcolor:'#0f172a',
    xaxis:{color:'#94a3b8',gridcolor:'#1e293b'}, yaxis:{color:'#94a3b8',gridcolor:'#1e293b'},
    shapes:anomalyShapes, showlegend:true, legend:{font:{color:'#94a3b8',size:9},orientation:'h',y:1.15},
    height:400
  }, {responsive:true});
}

// ====== HELPERS ======
function groupColumns(cols) {
  const groups = {time_temp:[], accel:[], vel:[], disp:[], freq:[], diag:[], other:[]};
  for (const c of cols) {
    if (c.includes('时间')||c.includes('温度')) groups.time_temp.push(c);
    else if (c.includes('速度')&&!c.includes('谱能量')) groups.vel.push(c);
    else if (c.includes('位移')&&!c.includes('谱能量')) groups.disp.push(c);
    else if (c.includes('故障')) groups.diag.push(c);
    else if (c.includes('频率')||c.includes('振动')||c.includes('谱能量')||c.includes('RMS')||c.includes('波峰')||c.includes('峭度')||c.includes('波形')||c.includes('峰值')||c.includes('脉冲')||c.includes('偏斜')||c.includes('绝对平均')||c.includes('方差')||c.includes('方根')) groups.freq.push(c);
    else if (c.includes('加速度')) groups.accel.push(c);
    else groups.other.push(c);
  }
  return groups;
}

function renderStats(cols, data) {
  const rows = cols.map(c => {
    const vals = data.map(r=>r[c]).filter(v=>v!=null&&!isNaN(v)).sort((a,b)=>a-b);
    if (!vals.length) return null;
    const n = vals.length;
    const mean = vals.reduce((a,b)=>a+b,0)/n;
    const std = Math.sqrt(vals.reduce((s,v)=>s+(v-mean)**2,0)/n);
    return {col:c,min:vals[0],p25:vals[Math.floor(n*.25)],p50:vals[Math.floor(n*.5)],mean,p75:vals[Math.floor(n*.75)],max:vals[n-1],std};
  }).filter(Boolean);
  document.getElementById('statsBody').innerHTML = rows.map(s =>
    `<tr><td>${s.col}</td><td>${s.min.toFixed(4)}</td><td>${s.p25.toFixed(4)}</td><td>${s.p50.toFixed(4)}</td><td style="color:#38bdf8">${s.mean.toFixed(4)}</td><td>${s.p75.toFixed(4)}</td><td>${s.max.toFixed(4)}</td><td>${s.std.toFixed(4)}</td></tr>`
  ).join('');
}

function renderBoxPlot(cols, data) {
  const traces = cols.map(c => ({
    y: data.map(r=>r[c]).filter(v=>v!=null&&!isNaN(v)),
    type:'box', name:c.length>20?c.slice(0,18)+'...':c, marker:{color:'#38bdf8'}, boxpoints:false
  }));
  Plotly.newPlot('plotBox', traces, {
    margin:{t:10,r:20,b:130,l:55}, paper_bgcolor:'transparent', plot_bgcolor:'#0f172a',
    xaxis:{tickangle:-45,color:'#94a3b8',gridcolor:'#1e293b'},
    yaxis:{color:'#94a3b8',gridcolor:'#1e293b'},
    showlegend:false, height:350
  }, {responsive:true});
}

function escapeHtml(s) { return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#039;'); }
</script>
</body>
</html>"""


class APIHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def send_cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")

    def json_response(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_cors()
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False, default=str).encode())

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_cors()
            self.end_headers()
            self.wfile.write(HTML.encode())
            return

        if path == "/api/files":
            raw_files = sorted(
                [f.name for f in RAW_DIR.glob("*.csv")],
                key=lambda x: (0 if "_clean" in x else 1, int(re.search(r"(\d+)", x).group(1)))
            )
            self.json_response(raw_files)
            return

        m = re.match(r"/api/columns/(\d+)", path)
        if m:
            fid = m.group(1)
            fn = RAW_DIR / f"{fid}.csv"
            if fn.exists():
                df = read_csv_fixed(fn, nrows=0)
                self.json_response(list(df.columns))
            else:
                self.json_response({"error": "not found"}, 404)
            return

        m = re.match(r"/api/data/(\d+)$", path)
        if m:
            fid = m.group(1)
            fn = RAW_DIR / f"{fid}.csv"
            if fn.exists():
                df = read_csv_fixed(fn)
                self.json_response({"columns": list(df.columns), "data": df.to_dict(orient="records")})
            else:
                self.json_response({"error": "not found"}, 404)
            return

        m = re.match(r"/api/data/(\d+)/clean", path)
        if m:
            fid = m.group(1)
            fn = RAW_DIR / f"{fid}_clean.csv"
            if fn.exists():
                df = pd.read_csv(fn)
                self.json_response({"columns": list(df.columns), "data": df.to_dict(orient="records")})
            else:
                self.json_response({"error": "not found"}, 404)
            return

        m = re.match(r"/api/labels/(\d+)", path)
        if m:
            fid = m.group(1)
            fn = LABEL_DIR / f"{fid}_clean.txt"
            if fn.exists():
                df = pd.read_csv(fn)
                self.json_response(df.to_dict(orient="records"))
            else:
                self.json_response({"error": "not found"}, 404)
            return

        self.json_response({"error": "not found"}, 404)


if __name__ == "__main__":
    PORT = 8899
    server = http.server.HTTPServer(("0.0.0.0", PORT), APIHandler)
    print(f"可视化服务启动: http://localhost:{PORT}")
    server.serve_forever()
