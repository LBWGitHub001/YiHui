"""
配置加载模块
从 config.yaml 读取所有参数，暴露为模块级常量。
用法: from config import WINDOW_SIZE, BATCH_SIZE, ...

支持通过环境变量 YH_CONFIG_PATH 指定配置文件路径:
  export YH_CONFIG_PATH=/path/to/my_config.yaml
  python train.py
"""
import os
from pathlib import Path
import yaml

_CFG_PATH = Path(os.environ.get('YH_CONFIG_PATH',
                                Path(__file__).parent / 'config.yaml'))

with open(_CFG_PATH, 'r', encoding='utf-8') as _f:
    _CFG = yaml.safe_load(_f)

# ============================================================
# 路径配置
# ============================================================
_p = _CFG['paths']
DATA_DIR = str(_p['data_dir'])
DATA_SUBDIR = str(_p['data_subdir'])
LABEL_SUBDIR = str(_p['label_subdir'])
DATA_FILE_PATTERN = str(_p['data_file_pattern'])
LABEL_FILE_PATTERN = str(_p['label_file_pattern'])
MODEL_PATH = str(_p['model_path'])
RESULT_DIR = Path(_p['result_dir'])

# ============================================================
# CSV 读取参数
# ============================================================
_c = _CFG['csv']
CSV_DELIMITER = str(_c['delimiter'])
CSV_SKIPROWS = int(_c['skiprows'])

# ============================================================
# 数据分组参数
# ============================================================
_d = _CFG['data']
GROUP_NAMES = list(_d['group_names'])
GROUP_INDICES = [list(gi) for gi in _d['group_indices']]
NUM_GROUPS = len(GROUP_INDICES)

# ============================================================
# 滑窗参数
# ============================================================
_w = _CFG['window']
WINDOW_SIZE = int(_w['size'])
STRIDE = int(_w['stride'])

# ============================================================
# 模型架构参数
# ============================================================
_m = _CFG['model']
BRANCH_HIDDEN = tuple(_m['branch_hidden'])
MERGE_HIDDEN = tuple(_m['merge_hidden'])
DROPOUT = float(_m['dropout'])
NUM_CLASSES = int(_m['num_classes'])
ACTIVATION = str(_m.get('activation', 'relu'))
NORMALIZATION = str(_m.get('normalization', 'batch'))
BACKBONE = str(_m.get('backbone', 'rnn'))
RNN_TYPE = str(_m.get('rnn_type', 'gru'))
RNN_HIDDEN = int(_m.get('rnn_hidden', 128))
RNN_LAYERS = int(_m.get('rnn_layers', 2))
RNN_BIDIRECTIONAL = bool(_m.get('rnn_bidirectional', True))

# ============================================================
# 训练参数
# ============================================================
_t = _CFG['training']
SEED = int(_t['seed'])
TRAIN_RATIO = float(_t['train_ratio'])
VAL_RATIO = float(_t['val_ratio'])
BATCH_SIZE = int(_t['batch_size'])
NUM_WORKERS = int(_t['num_workers'])
EPOCHS = int(_t['epochs'])
LEARNING_RATE = float(_t['learning_rate'])
WEIGHT_DECAY = float(_t['weight_decay'])
EARLY_STOP_PATIENCE = int(_t['early_stop_patience'])
SCHEDULER_FACTOR = float(_t['scheduler_factor'])
SCHEDULER_PATIENCE = int(_t['scheduler_patience'])

# ============================================================
# 推理/评估参数
# ============================================================
_i = _CFG['inference']
VOTE_THRESHOLD = float(_i['vote_threshold'])
INFERENCE_BATCH_SIZE = int(_i['batch_size'])

# ============================================================
# 支持环境变量覆盖 (可选): export YH_WINDOW_SIZE=64
# ============================================================
_ENV_MAP = {
    'YH_WINDOW_SIZE': 'WINDOW_SIZE',
    'YH_STRIDE': 'STRIDE',
    'YH_BATCH_SIZE': 'BATCH_SIZE',
    'YH_EPOCHS': 'EPOCHS',
    'YH_LEARNING_RATE': 'LEARNING_RATE',
    'YH_SEED': 'SEED',
    'YH_VOTE_THRESHOLD': 'VOTE_THRESHOLD',
    'YH_DROPOUT': 'DROPOUT',
}
for _ev, _av in _ENV_MAP.items():
    _val = os.environ.get(_ev)
    if _val is not None:
        _type = type(globals()[_av])
        globals()[_av] = _type(_val)
