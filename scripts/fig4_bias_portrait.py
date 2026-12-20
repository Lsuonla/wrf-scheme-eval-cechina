import os
import re
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import cmocean
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.transforms import Affine2D
from matplotlib.offsetbox import TextArea, HPacker, AnnotationBbox
from string import ascii_lowercase

# =============================================================================
# ██████████████████ 目标图 参数区（保持原代码不变） ██████████████████
# =============================================================================

# ---------- 坐标轴：刻度 & 标签 ----------
AXIS_TICK_FONTSIZE   = 24      # 坐标轴刻度数字字号
AXIS_LABEL_FONTSIZE  = 24      # 坐标轴标签字号
AXIS_LABEL_PAD       = 4       # 坐标轴标签与轴线的距离（单位：pt）
AXIS_TICK_LENGTH     = 3       # 刻度线长度（单位：pt）
AXIS_TICK_WIDTH      = 0.7     # 刻度线线宽
AXIS_TICK_PAD        = 2       # 刻度数字与轴线的距离（单位：pt）
AXIS_LIMIT           = 0.9     # 坐标轴显示范围（对称：-AXIS_LIMIT ~ +AXIS_LIMIT）

# ---------- 原点偏移：使 Obs(0,0) 不再位于子图正中心 ----------
ORIGIN_OFFSET_X      = 0.3     # 视野 X 方向偏移量；例如 0.3 表示聚焦右侧象限
ORIGIN_OFFSET_Y      = 0.3     # 视野 Y 方向偏移量；例如 -0.2 表示聚焦下方象限

# ---------- 同心圆：绘制数量控制 ----------
RING_DRAW_COUNT      = 5       # 实际绘制同心圆的个数

# ---------- 轴内变量名标签（E / H / PR / T2M ...） ----------
VAR_LABEL_FONTSIZE   = 18      # 变量名字号
VAR_LABEL_WEIGHT     = 'bold'  # 变量名粗细：'normal' 或 'bold'
VAR_LABEL_X          = 0.035   # 变量名相对轴框的 X 位置（0=左，1=右）
VAR_LABEL_Y          = 0.965   # 变量名相对轴框的 Y 位置（0=下，1=上）

# ---------- 子图编号 (a)/(b)/(c) ... ----------
SUBLABEL_ENABLE      = True    # 是否显示子图编号
SUBLABEL_FONTSIZE    = 24      # 子图编号字号（与主图完全一致）
SUBLABEL_WEIGHT      = 'bold'  # 子图编号粗细：'normal' 或 'bold'
SUBLABEL_FMT         = '({})'  # 编号格式，{} 会被替换为 a/b/c ...
SUBLABEL_GAP         = 4       # 子图编号与变量名之间的间隔（单位：pt）

# ---------- 同心圆半径标注 ----------
RING_LABEL_FONTSIZE  = 16      # 半径值（0.8 / 1.0）字号
RING_LABEL_RADII     = {0.8, 1.0}   # 哪些半径圆上标注数字

# ---------- Obs 观测点（每个子图中央的空心圆） ----------
OBS_SIZE             = 26      # Obs 空心圆面积大小
OBS_EDGE_WIDTH       = 1.2     # Obs 空心圆边线粗细

# ---------- 实验散点（每个 C1…C27） ----------
POINT_SIZE           = 75      # 实验点面积大小
POINT_EDGE_WIDTH     = 0.5     # 实验点边线粗细

# ---------- 色带（Colorbar，全图最底部横向排列） ----------
CBAR_LABEL_FONTSIZE  = 18      # 色带标题字号
CBAR_TICK_FONTSIZE   = 18      # 色带刻度数字字号
CBAR_LABEL_PAD       = 4       # 色带标题距离（现已改用右侧文字，此参数保留以备不时之需）
CBAR_TICK_PAD        = 2       # 色带刻度数字与色带的距离（pt）
CBAR_OUTLINE_WIDTH   = 0.6     # 色带外框线宽

# ---------- 主图例（Experiments，全图最底部居中） ----------
LEGEND_ENABLE          = True    # 是否显示图例总开关
LEGEND_NCOL            = 14      # 每行显示 14 个图标（28 项刚好分成整齐的两行）
LEGEND_FONTSIZE        = 22      # 编号字号
LEGEND_TITLE           = ""      # 图例标题文字
LEGEND_TITLE_FONTSIZE  = 22      # 图例标题字号
LEGEND_MARKER_SIZE     = 20      # 图例中实验图标大小
LEGEND_OBS_MARKER_SIZE = 20      # 图例中 Obs 图标大小
LEGEND_HANDLETEXTPAD   = -0.3    # 图例中图标与文字之间的距离
LEGEND_COLUMNSPACING   = 0.3     # 图例列与列之间的间距
LEGEND_LABELSPACING    = 0.32    # 图例行与行之间的间距
LEGEND_MARKER_EDGEW    = 0.4     # 图例中实验图标边线粗细
LEGEND_FRAME_LW        = 1.5     # 图例外框线宽
LEGEND_FRAME_LS        = '--'    # 图例外框线型
LEGEND_FRAME_EC        = '#666666'  # 图例外框颜色

# ★ 主图例位置控制（在底部 H_LEGEND 区域内的相对锚点，0~1）
#   (0.5, 0.5) = 图例区域正中心
#   (0.5, 0.0) = 图例区域最底部中央
LEGEND_REGION_ANCHOR   = (0.5, 1.6)
LEGEND_LOC             = 'center'   # 锚点对齐方式

# ---------- 误差分项统计（右下角 (k) Mean squared-error contribution） ----------
SUMMARY_RECT             = [0.6, 0.1, 0.38, 0.25] # 占据右下角 2 个格子的区域
SUMMARY_YLABEL_FONTSIZE  = 16    # y 轴变量名字号
SUMMARY_XTICK_FONTSIZE   = 16    # x 轴百分比刻度字号
SUMMARY_TITLE_FONTSIZE   = 18    # 标题字号（仅控制文字，不控制图号）
SUMMARY_TITLE_PAD        = 2     # 标题与图形顶部的距离（pt）
SUMMARY_BAR_HEIGHT       = 0.68  # 条形粗细（0-1，1 表示占满整行）
SUMMARY_LEGEND_FONTSIZE  = 16    # 误差统计图例字号
SUMMARY_LEGEND_NCOL      = 3     # 误差统计图例每行几个色块
SUMMARY_LEGEND_X         = 0.5   # ★ 图例相对轴的水平锚点（0=左，1=右）
SUMMARY_LEGEND_Y         = -0.05 # ★ 图例相对轴的垂直锚点（负值=轴下方）
SUMMARY_LEGEND_COLSPACE  = 0.7   # 图例列间距
SUMMARY_LEGEND_HANDLELEN = 1.2   # 图例色块长度
SUMMARY_GRID_ALPHA       = 0.15  # x 向网格线透明度
SUMMARY_GRID_WIDTH       = 0.5   # x 向网格线宽度

# ---------- 目标图内部布局 ----------
MAX_COLS         = 4       # 每行最多几列子图
FIGURE_LEFT      = 0.06    # 目标图区域内部左边距
FIGURE_RIGHT     = 0.985   # 目标图区域内部右边距
SUBPLOT_HSPACE   = 0.0     # 子图行间距（0=无缝拼接）
SUBPLOT_WSPACE   = 0.0     # 子图列间距

# ---------- 输出 ----------
DPI                = 600   # 导出图片分辨率
SHOW_ERROR_SUMMARY = True  # ★ 是否显示右下角误差分项统计 (k)

# =============================================================================
# ██████████████████ 肖像图 参数区（保持原代码不变） ██████████████████
# =============================================================================

# [KGE 数值与颜色]
VMIN = -0.5           # 色带的最小值 (低于此值的显示为最深红色)
VMAX = 1.0            # 色带的最大值 (高于此值的显示为最深蓝色)
SHOW_VALUES = True    # 是否在格子中显示 KGE 具体数值 (True: 显示, False: 不显示)
SHOW_DISTRIBUTION = True # 是否显示右侧的箱线图分布
CBAR_TICKS = [-0.5, 0, 0.5, 1.0] # 色带及箱线图 X 轴的自定义刻度

# [宽度与高度比例调节] —— 由于移除了右侧色带，总宽减少，这里直接按比例排布
W_DIST = 3.5          # 右侧箱线图宽度权重 (数值越大，箱线图越宽)
H_BOT = 0.6           # 底部 X 轴标签高度权重

# ★ 顶部三层标签的独立高度权重 ★
H_MP_WEIGHT = 0.5     # 顶层微物理方案的高度权重
H_CU_WEIGHT = 0.6     # 中层积云方案的高度权重
H_PBL_WEIGHT = 1.2    # 底层边界层方案的高度权重

# [字体大小调节面板] (全局统一使用 Times New Roman)
FS_MAIN = 14          # 坐标轴标题字号 (如 "Scheme combinations", "Variable")
FS_TICK = 18          # 热力图 X/Y 轴刻度标签字号 (如 "C1", "WSM6" 等)
FS_HEADER_MP = 14     # 顶层微物理方案 (WSM6 等) 标签字号
FS_HEADER_CU = 12     # 中层积云方案 (GF 等) 标签字号
FS_HEADER_PBL = 12    # 底层边界层方案 (YSU 等) 标签字号
FS_CBAR_LABEL = 16    # 色条标签 ("MKGE") 字号
FS_CBAR_TICK = 18     # 色条刻度数字字号
FS_DIST_TITLE = 18    # 右侧箱线图标题字号
FS_DIST_TICK = 16     # 箱线图 X 轴刻度数字字号 (独立于 FS_TICK)
FS_DIST_LABEL = 16    # 箱线图 X 轴标题 ("MKGE distribution") 字号
FS_ANNOT = 16         # 热力图格子内部数字的字体大小

# ★ 箱线图线条粗细调节 ★
LW_BOX = 1.0          # 箱体边框粗细
LW_MEDIAN = 0.5       # 箱体内部中位数横线粗细
LW_WHISKER = 1.0      # 须线（贯穿箱体的长线）粗细
LW_CAP = 1.5          # 须线两端端帽（短线）粗细

# [肖像图内部布局与留白调节]
# 由于目标图与肖像图在外层已完全分离，这里的留白仅作用于肖像图区域内部
TOP_MARGIN = 0.95     # 图表顶部留白位置 (0~1 之间，越大越靠上)
BOTTOM_MARGIN = 0.11  # 图表底部留白位置 (0~1 之间，越小越靠下)
LEFT_MARGIN = 0.05    # 左侧 Y 轴标签留白
RIGHT_MARGIN = 0.98   # 右侧箱线图留白（由于没有色带，可以适当放大）

# [间隙调节面板] —— 均为"宽度权重"
GAP_DIST = 0.4        # 热力图右侧与箱线图之间的横向间隙权重

# =============================================================================
# ██████████████████ 合并布局参数区（★ 用户可完全控制） ██████████████████
# =============================================================================

# ---------- 画布总宽度（两图共享） ----------
FIG_WIDTH = 16.5      # 整个画布的物理宽度（英寸）

# ---------- 目标图区域高度计算模式 ----------
# 'auto'  : 根据子图宽高比自动计算，确保子图为正方形
# 'manual': 直接使用 TARGET_HEIGHT_INCH（可能会导致子图被拉伸）
TARGET_HEIGHT_MODE = 'auto'
TARGET_HEIGHT_INCH = 14.0        # 仅 'manual' 模式生效
H_TARGET_PADDING_INCH = 1.2      # 'auto' 模式下，留给底部 X 轴标签的绝对高度（英寸）

# ---------- 肖像图区域高度计算模式 ----------
PORTRAIT_HEIGHT_MODE = 'auto'
PORTRAIT_HEIGHT_INCH = 8.0       # 仅 'manual' 模式生效

# ---------- 图间间隙与底部区域高度（全部为绝对英寸，彻底解决间距失控） ----------
GAP_TARGET_PORTRAIT = -0.6     # 目标图与肖像图之间的间距（英寸，支持负值压缩）
H_CBAR_REGION       = 1.2      # 底部双色带区域高度（英寸）
H_LEGEND            = 1.0      # 最底部图例区域高度（英寸）

# ---------- 双横向色带在底部色带区域内的相对位置与大小 ----------
# 格式: [x, y, width, height]，均为 0~1。
# x, width 相对于整幅画布的宽度；y, height 相对于 H_CBAR_REGION 的高度。
# 修改 y 可以让色带在区域内上下移动（0 是最底部，1 是最顶部）。
CBAR_LEFT_RECT  = [0.03, 1.2, 0.35, 0.25]  # 左侧：目标图 Correlation Coefficient (R)
CBAR_RIGHT_RECT = [0.56, 1.2, 0.35, 0.25]  # 右侧：肖像图 MKGE

# =============================================================================
# ██████████████████ 数据与输出 ██████████████████
# =============================================================================
INPUT_CSV       = r"D:\Data\WRF_sens_plots\Taylor_diagrams\all_comparison_china.csv"  # 目标图与肖像图共用的输入 CSV
OUTPUT_DIR      = r"D:\Data\VScode\PythonCode"                                         # 输出目录
TARGET_DOM      = "d02"                                                                # 目标区域: "d01", "d02" 或 "all"

# 全局数据过滤控制（默认空表示取全部）
TARGET_VARS = []       # 留空时自动取数据集中所有变量
EXPERIMENTS = []       # 留空时自动取数据集中所有实验编号
CORR_COL    = 'corr'   # 相关性系数列名

# =============================================================================
# 全局字体与样式
# =============================================================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['axes.unicode_minus'] = False

plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Times New Roman'
plt.rcParams['mathtext.it'] = 'Times New Roman:italic'
plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'

mpl.rcParams.update({
    'font.size':          10,
    'axes.linewidth':     0.8,
    'axes.edgecolor':     '#333333',
    'axes.labelsize':     AXIS_LABEL_FONTSIZE,
    'axes.titlesize':     10,
    'xtick.direction':    'out',
    'ytick.direction':    'out',
    'xtick.major.width':  AXIS_TICK_WIDTH,
    'ytick.major.width':  AXIS_TICK_WIDTH,
    'xtick.major.size':   AXIS_TICK_LENGTH,
    'ytick.major.size':   AXIS_TICK_LENGTH,
    'xtick.labelsize':    AXIS_TICK_FONTSIZE,
    'ytick.labelsize':    AXIS_TICK_FONTSIZE,
    'savefig.bbox':       'tight',
    'savefig.pad_inches': 0.1,
    'pdf.fonttype':       42,
    'ps.fonttype':        42,
    'legend.frameon':     False,
})

# =============================================================================
# 实验组合编号映射（两图共用）
# =============================================================================
_COMBO_TABLE = {
    'C1':  ('WSM6',     'GF',   'YSU'),   'C2':  ('WSM6',     'GF',   'MYNN'),
    'C3':  ('WSM6',     'GF',   'ACM2'),  'C4':  ('WSM6',     'MSKF', 'YSU'),
    'C5':  ('WSM6',     'MSKF', 'MYNN'),  'C6':  ('WSM6',     'MSKF', 'ACM2'),
    'C7':  ('WSM6',     'KSAS', 'YSU'),   'C8':  ('WSM6',     'KSAS', 'MYNN'),
    'C9':  ('WSM6',     'KSAS', 'ACM2'),  'C10': ('Thompson', 'GF',   'YSU'),
    'C11': ('Thompson', 'GF',   'MYNN'),  'C12': ('Thompson', 'GF',   'ACM2'),
    'C13': ('Thompson', 'MSKF', 'YSU'),   'C14': ('Thompson', 'MSKF', 'MYNN'),
    'C15': ('Thompson', 'MSKF', 'ACM2'),  'C16': ('Thompson', 'KSAS', 'YSU'),
    'C17': ('Thompson', 'KSAS', 'MYNN'),  'C18': ('Thompson', 'KSAS', 'ACM2'),
    'C19': ('Morrison', 'GF',   'YSU'),   'C20': ('Morrison', 'GF',   'MYNN'),
    'C21': ('Morrison', 'GF',   'ACM2'),  'C22': ('Morrison', 'MSKF', 'YSU'),
    'C23': ('Morrison', 'MSKF', 'MYNN'),  'C24': ('Morrison', 'MSKF', 'ACM2'),
    'C25': ('Morrison', 'KSAS', 'YSU'),   'C26': ('Morrison', 'KSAS', 'MYNN'),
    'C27': ('Morrison', 'KSAS', 'ACM2'),
}

_MP_CODE  = {'WSM6': 6,  'Thompson': 8,  'Morrison': 10}
_CU_CODE  = {'GF': 3,    'MSKF': 11,     'KSAS': 14}
_PBL_CODE = {'YSU': 1,   'MYNN': 5,      'ACM2': 7}

_CODE_STR_TO_C   = {}
_CODE_TUPLE_TO_C = {}
for _cname, (_mp, _cu, _pbl) in _COMBO_TABLE.items():
    _m, _c, _p = _MP_CODE[_mp], _CU_CODE[_cu], _PBL_CODE[_pbl]
    _CODE_TUPLE_TO_C[(_m, _c, _p)] = _cname
    _CODE_STR_TO_C[f"{_m}-{_c}-{_p}"]            = _cname
    _CODE_STR_TO_C[f"{_m}_{_c}_{_p}"]            = _cname
    _CODE_STR_TO_C[f"{_m}{_c}{_p}"]              = _cname
    _CODE_STR_TO_C[f"{_m}{_c:02d}{_p:02d}"]      = _cname


def exp_to_c(exp):
    """将任意实验编号映射为 C1…C27。"""
    s = str(exp).strip()
    if s in _CODE_STR_TO_C: return _CODE_STR_TO_C[s]
    nums = re.findall(r'\d+', s)
    if len(nums) >= 3:
        tup = (int(nums[0]), int(nums[1]), int(nums[2]))
        if tup in _CODE_TUPLE_TO_C: return _CODE_TUPLE_TO_C[tup]
    return s

def _exp_sort_key(s):
    """按实验编号数字自然排序。"""
    m = re.search(r'\d+', str(s))
    return int(m.group()) if m else 10 ** 9

# =============================================================================
# Path 工具
# =============================================================================
_UNICODE_FONT = FontProperties(family='DejaVu Sans')

def _normalize_path(path):
    v = path.vertices.copy()
    v -= v.mean(axis=0)
    m = np.abs(v).max()
    if m > 0: v = v / m
    return Path(v, path.codes)

def unicode_marker(char, font=_UNICODE_FONT):
    tp = TextPath((0, 0), char, size=1, prop=font)
    if len(tp.vertices) == 0: raise ValueError(f"找不到字形: {char!r}")
    return _normalize_path(tp)

def _make_poly_path(verts):
    codes = ([Path.MOVETO] + [Path.LINETO] * (len(verts) - 2) + [Path.CLOSEPOLY])
    return Path(verts, codes)

def _make_ellipse_path(rx, ry, n=64):
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    verts = np.column_stack([rx * np.cos(theta), ry * np.sin(theta)])
    verts = np.vstack([verts, verts[0]])
    codes = [Path.MOVETO] + [Path.LINETO] * (n - 1) + [Path.CLOSEPOLY]
    return Path(verts, codes)

_ELLIPSE_WIDE = _make_ellipse_path(1.0, 0.45)
_ELLIPSE_TALL = _make_ellipse_path(0.45, 1.0)
_t_verts = [(-1.0, 1.0), (1.0, 1.0), (1.0, 0.7), (0.225, 0.7),
            (0.225, -1.0), (-0.225, -1.0), (-0.225, 0.7), (-1.0, 0.7), (-1.0, 1.0)]
_T_UP    = _make_poly_path(_t_verts)
_T_RIGHT = _T_UP.transformed(Affine2D().rotate_deg(-90))
_T_DOWN  = _T_UP.transformed(Affine2D().rotate_deg(180))
_T_LEFT  = _T_UP.transformed(Affine2D().rotate_deg(90))

MARKER_POOL = [
    unicode_marker('●'), unicode_marker('■'), unicode_marker('◆'),
    unicode_marker('⬟'), unicode_marker('⬢'), unicode_marker('⬣'),
    unicode_marker('★'), unicode_marker('✚'), unicode_marker('✖'),
    unicode_marker('▲'), unicode_marker('▼'), unicode_marker('◀'),
    unicode_marker('▶'), unicode_marker('◢'), unicode_marker('◣'),
    unicode_marker('◤'), unicode_marker('◥'), unicode_marker('♣'),
    unicode_marker('♦'), unicode_marker('♥'), unicode_marker('♠'),
    _ELLIPSE_WIDE, _ELLIPSE_TALL,
    _T_UP, _T_DOWN, _T_LEFT, _T_RIGHT,
]

# =============================================================================
# 颜色与颜色映射
# =============================================================================
RING_RADII       = [0.2, 0.4, 0.6, 0.8, 1.0]
RING_LINE_COLOR  = '#c8c8c8'
RING_LINE_STYLE  = (0, (4, 3))
RING_LINE_WIDTH  = 0.6
RING_LABEL_COLOR = '#9a9a9a'

OBS_COLOR        = 'crimson'
POINT_EDGE_COLOR = '#1a1a1a'

CMAP_CORR = LinearSegmentedColormap.from_list(
    "corr_rg",
    ["#a50026", "#d73027", "#f46d43", "#fdae61", "#fee08b",
     "#ffffbf", "#d9ef8b", "#a6d96a", "#66bd63", "#1a9850", "#006837"],
    N=256,
)
CBAR_LABEL = 'Correlation'
LEGEND_MARKER_COLOR = '#3a3a3a'

def truncate_colormap(cmap, minval=0.2, maxval=0.8, n=256):
    colors = cmap(np.linspace(minval, maxval, n))
    return mcolors.LinearSegmentedColormap.from_list("KGE_balance", colors, N=n)

CMAP_KGE = truncate_colormap(cmocean.cm.balance_r, 0.2, 0.8)

# =============================================================================
# 通用辅助函数
# =============================================================================
def generate_marker_map(exp_list):
    n = len(exp_list)
    if n > len(MARKER_POOL):
        print(f"⚠️ 实验数 {n} 超过标记池 {len(MARKER_POOL)}")
    return {exp: MARKER_POOL[i % len(MARKER_POOL)] for i, exp in enumerate(exp_list)}

def round_down_to_01(x):
    return np.floor(x * 10) / 10

# =============================================================================
# 目标图绘制函数
# =============================================================================
def draw_error_summary(ax, agg, variables, sublabel_str=None):
    """绘制误差分项统计（横向堆叠柱状图）。"""
    records = []
    for var in variables:
        d = agg[agg["var"] == var].copy()
        components = np.column_stack([
            (1 - d["r_mean"].to_numpy()) ** 2,
            d["y"].to_numpy() ** 2,
            d["x"].to_numpy() ** 2,
        ])
        total = np.sum(components, axis=1)
        valid = np.isfinite(total) & (total > 1e-12)
        if not np.any(valid):
            records.append([np.nan] * 3)
        else:
            fractions = components[valid] / total[valid, None]
            records.append(np.mean(fractions, axis=0))

    values = np.array(records)
    colors = ["#4A8195", "#E0B05B", "#BD7777"]
    labels = ["Correlation", "Mean bias", "Variability"]

    ypos = np.arange(len(variables))
    left = np.zeros(len(variables))

    for j in range(3):
        v = np.nan_to_num(values[:, j])
        ax.barh(ypos, v, left=left, height=SUMMARY_BAR_HEIGHT,
                color=colors[j], edgecolor="white", linewidth=0.3, label=labels[j])
        left += v

    ax.set_yticks(ypos)
    ax.set_yticklabels(variables, fontsize=SUMMARY_YLABEL_FONTSIZE)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "50", "100%"], fontsize=SUMMARY_XTICK_FONTSIZE)

    if sublabel_str is not None:
        sublabel_ta = TextArea(
            sublabel_str,
            textprops=dict(fontsize=SUBLABEL_FONTSIZE,
                           fontweight=SUBLABEL_WEIGHT,
                           color='#222222'))
        title_ta = TextArea(
            "Mean squared-error contribution",
            textprops=dict(fontsize=SUMMARY_TITLE_FONTSIZE,
                           color='#222222'))
        packed = HPacker(children=[sublabel_ta, title_ta],
                         align='center', pad=0, sep=SUBLABEL_GAP)
        ab = AnnotationBbox(
            packed, (0.0, 1.0),
            xycoords='axes fraction',
            box_alignment=(0.0, 0.0),
            frameon=False,
            xybox=(0, SUMMARY_TITLE_PAD),
            boxcoords='offset points')
        ax.add_artist(ab)
    else:
        ax.set_title("Mean squared-error contribution", fontsize=SUMMARY_TITLE_FONTSIZE,
                     loc="left", pad=SUMMARY_TITLE_PAD)

    ax.legend(loc="upper center",
              bbox_to_anchor=(SUMMARY_LEGEND_X, SUMMARY_LEGEND_Y),
              ncol=SUMMARY_LEGEND_NCOL, frameon=False,
              fontsize=SUMMARY_LEGEND_FONTSIZE,
              columnspacing=SUMMARY_LEGEND_COLSPACE,
              handlelength=SUMMARY_LEGEND_HANDLELEN)

    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=SUMMARY_GRID_ALPHA, linewidth=SUMMARY_GRID_WIDTH)
    ax.set_axisbelow(True)


def draw_target_on_ax(ax, exp_points, exp_r_map, exp_marker_map,
                      axis_limit, vmin, vmax, cmap,
                      offset_x=0.0, offset_y=0.0):
    """绘制单个目标图子图。"""
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(-axis_limit + offset_x, axis_limit + offset_x)
    ax.set_ylim(-axis_limit + offset_y, axis_limit + offset_y)

    ax.axhline(0, color='#888888', lw=0.6, zorder=1)
    ax.axvline(0, color='#888888', lw=0.6, zorder=1)

    rings_to_draw = [r for r in RING_RADII[:RING_DRAW_COUNT] if 0 < r]
    for r in rings_to_draw:
        ax.add_patch(Circle((0, 0), r, fill=False, ec=RING_LINE_COLOR,
                            lw=RING_LINE_WIDTH, ls=RING_LINE_STYLE, zorder=1))
        if r in RING_LABEL_RADII and r <= axis_limit + max(abs(offset_x), abs(offset_y)):
            ax.text(r, 0.02, f'{r:.1f}', ha='center', va='bottom',
                    fontsize=RING_LABEL_FONTSIZE, color=RING_LABEL_COLOR, zorder=2)

    ax.scatter(0, 0, marker='o', s=OBS_SIZE, facecolor='white', edgecolor=OBS_COLOR,
               linewidths=OBS_EDGE_WIDTH, zorder=10)

    norm = Normalize(vmin=vmin, vmax=vmax)
    sc = None
    for exp, (x, y) in exp_points.items():
        r_val = np.clip(exp_r_map.get(exp, 0.0), vmin, vmax)
        sc = ax.scatter(x, y, c=[r_val], norm=norm, cmap=cmap,
                        marker=exp_marker_map[exp], s=POINT_SIZE,
                        edgecolors=POINT_EDGE_COLOR, linewidths=POINT_EDGE_WIDTH, zorder=5)
    return sc


# =============================================================================
# 肖像图绘制函数
# =============================================================================
def draw_physics_headers(ax, exp_order, h_mp, h_cu, h_pbl):
    """绘制肖像图顶部三层物理方案标签。"""
    n = len(exp_order)
    ax.set_xlim(0, n)

    total_y = h_mp + h_cu + h_pbl
    ax.set_ylim(0, total_y)
    ax.axis("off")

    mp_colors = {"WSM6": "#C6E2C4", "Thompson": "#BBD4F2", "Morrison": "#D8C5E3"}
    cu_colors = {"GF": "#F5B7B1", "MSKF": "#FDEBD0", "KSAS": "#F9E79F"}
    pbl_colors = {"YSU": "#F2F3F4", "MYNN": "#D5D8DC", "ACM2": "#ABB2B9"}

    y_pbl_0, y_pbl_1 = 0.0, h_pbl
    y_cu_0,  y_cu_1  = h_pbl, h_pbl + h_cu
    y_mp_0,  y_mp_1  = h_pbl + h_cu, total_y

    for start in range(0, n, 9):
        group = exp_order[start:start + 9]
        if not group: continue
        mp = _COMBO_TABLE[group[0]][0]
        width = len(group)
        ax.add_patch(plt.Rectangle((start, y_mp_0), width, h_mp,
                                   facecolor=mp_colors[mp], edgecolor="none"))
        ax.text(start + width / 2, (y_mp_0 + y_mp_1) / 2, mp, ha="center", va="center",
                fontsize=FS_HEADER_MP, fontweight="bold", color="black")

    for start in range(0, n, 3):
        group = exp_order[start:start + 3]
        if not group: continue
        cu = _COMBO_TABLE[group[0]][1]
        width = len(group)
        ax.add_patch(plt.Rectangle((start, y_cu_0), width, h_cu,
                                   facecolor=cu_colors[cu], edgecolor="none"))
        ax.text(start + width / 2, (y_cu_0 + y_cu_1) / 2, cu, ha="center", va="center",
                fontsize=FS_HEADER_CU, color="black")

    for i, exp in enumerate(exp_order):
        pbl = _COMBO_TABLE[exp][2]
        ax.add_patch(plt.Rectangle((i, y_pbl_0), 1.0, h_pbl,
                                   facecolor=pbl_colors[pbl], edgecolor="none"))
        ax.text(i + 0.5, (y_pbl_0 + y_pbl_1) / 2, pbl, ha="center", va="center", rotation=90,
                fontsize=FS_HEADER_PBL, color="black")

    for x in range(3, n, 3):
        ax.plot([x, x], [0, total_y], color="#AAAAAA", lw=0.8, zorder=10)
    for x in range(9, n, 9):
        ax.plot([x, x], [0, total_y], color="#333333", lw=1.2, zorder=10)

    ax.plot([0, n], [y_cu_0, y_cu_0], color="#AAAAAA", lw=0.8, zorder=10)
    ax.plot([0, n], [y_mp_0, y_mp_0], color="#AAAAAA", lw=0.8, zorder=10)


def draw_distribution(ax, portrait):
    """绘制肖像图右侧的 KGE 箱线图分布（每个变量一行，已添加完整边框）。"""
    nvars = len(portrait.index)
    distributions = [portrait.loc[var].dropna().to_numpy() for var in portrait.index]
    positions = np.arange(nvars) + 0.5

    ax.boxplot(
        distributions, vert=False, positions=positions, widths=0.48,
        patch_artist=True, showfliers=False, whis=(0, 100), manage_ticks=False,
        medianprops={"color": "#FFFFFF", "linewidth": LW_MEDIAN},
        boxprops={"facecolor": "#4B8797", "edgecolor": "#356271", "linewidth": LW_BOX},
        whiskerprops={"color": "#5C777E", "linewidth": LW_WHISKER},
        capprops={"color": "#5C777E", "linewidth": LW_CAP}
    )

    for y, values in zip(positions, distributions):
        if len(values) == 0: continue
        median = np.median(values)
        ax.scatter(median, y, s=12, color="#173D49", zorder=5)

    ax.set_ylim(nvars, 0)
    ax.set_yticks([])
    ax.set_xlim(VMIN, VMAX)

    ax.set_xticks(CBAR_TICKS)
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="x", labelsize=FS_DIST_TICK, length=3, top=True, bottom=False, pad=4)
    plt.setp(ax.get_xticklabels(), fontsize=FS_DIST_TICK)

    ax.axvline(0, color="#AAAAAA", linestyle="--", linewidth=0.7, zorder=0)
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.5)
    ax.set_axisbelow(True)

    # ★ 为箱线图加上完整的矩形边框（包含上、下、左、右）
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#444444")
        spine.set_linewidth(0.8)

    # 箱线图 X 轴标题单独控制字号
    ax.set_xlabel("MKGE distribution", fontsize=FS_DIST_LABEL, labelpad=8)
    ax.xaxis.label.set_fontsize(FS_DIST_LABEL)

    ax.set_title("", fontsize=FS_DIST_TITLE, pad=10)


# =============================================================================
# 主程序
# =============================================================================
if __name__ == "__main__":
    if not os.path.exists(INPUT_CSV):
        print(f"❌ 找不到文件: {INPUT_CSV}")
        raise SystemExit(1)

    df = pd.read_csv(INPUT_CSV)
    if CORR_COL not in df.columns:
        print(f"❌ 错误：CSV 中找不到列名 '{CORR_COL}'")
        raise SystemExit(1)

    if 'exp' not in df.columns:
        print("❌ 错误：CSV 中找不到列名 'exp'")
        raise SystemExit(1)

    df['exp'] = df['exp'].map(exp_to_c)
    _mapped_exps = sorted(df['exp'].unique(), key=_exp_sort_key)
    print(f"✅ 实验编号映射: {_mapped_exps}")

    if TARGET_DOM.lower() == "all":
        domains = sorted(df['dom'].unique())
    else:
        df = df[df['dom'] == TARGET_DOM]
        domains = [TARGET_DOM]

    if not TARGET_VARS:
        TARGET_VARS = sorted(df['var'].unique())
    df = df[df['var'].isin(TARGET_VARS)]

    if not EXPERIMENTS:
        exp_list = sorted(df['exp'].unique(), key=_exp_sort_key)
    else:
        exp_list = [e for e in EXPERIMENTS if e in df['exp'].unique()]
    print(f"✅ 共 {len(exp_list)} 个实验")

    exp_marker_map = generate_marker_map(exp_list)

    for dom in domains:
        dom_data = df[df['dom'] == dom]
        variables = sorted(dom_data['var'].unique())
        if not variables: continue

        # 5.1 目标图数据聚合
        agg = (dom_data.groupby(['var', 'exp'])
               .agg(gamma_mean=('kge_gamma', 'mean'),
                    beta_mean=('kge_beta', 'mean'),
                    r_mean=(CORR_COL, 'mean'))
               .reset_index())
        agg['x'] = agg['gamma_mean'] - 1
        agg['y'] = agg['beta_mean'] - 1

        min_r = agg['r_mean'].min()
        vmin = max(0.0, round_down_to_01(min_r))
        vmax = 1.0
        if vmin >= vmax: vmin = 0.0

        # 5.2 肖像图数据聚合
        avg_kge = dom_data.groupby(["exp", "var"])["kge"].mean().reset_index()
        portrait = avg_kge.pivot(index="var", columns="exp", values="kge")
        exp_order = sorted(portrait.columns, key=_exp_sort_key)
        portrait = portrait[exp_order]
        exp_order = [e for e in exp_order if e in _COMBO_TABLE]

        unknown = [e for e in portrait.columns if e not in _COMBO_TABLE]
        if unknown:
            raise ValueError(f"Unrecognized experiments: {unknown}")

        nvars_p, nexps = portrait.shape

        # 5.3 布局尺寸计算（绝对英寸，解决间距失控与列间缝隙问题）
        axis_limit = AXIS_LIMIT
        n_vars = len(variables)
        ncols = min(MAX_COLS, n_vars)
        nrows = int(np.ceil(n_vars / ncols))
        is_special_layout = (n_vars == 10 and ncols == 4)

        W_total = FIG_WIDTH

        # --- 目标图区域高度 ---
        subplot_w = W_total * (FIGURE_RIGHT - FIGURE_LEFT) / ncols
        
        if TARGET_HEIGHT_MODE == 'manual':
            H_target = TARGET_HEIGHT_INCH
            gs_top = 0.985
            gs_bottom = 0.16 if is_special_layout else 0.20
        else:
            FIGURE_TOP_INCH = 0.1  # 顶部防裁切留白
            H_target = subplot_w * nrows + H_TARGET_PADDING_INCH + FIGURE_TOP_INCH
            # 动态计算上下边界，确保内部网格的物理宽高完全 1:1，从而消除列间隙
            gs_top = 1.0 - FIGURE_TOP_INCH / H_target
            gs_bottom = H_TARGET_PADDING_INCH / H_target

        # --- 肖像图区域高度 ---
        W_HEAT = nexps
        H_HEAT = nvars_p
        H_TOP_TOTAL = H_MP_WEIGHT + H_CU_WEIGHT + H_PBL_WEIGHT
        total_w_portrait = W_HEAT + GAP_DIST + W_DIST
        total_h_portrait = H_TOP_TOTAL + H_HEAT + H_BOT
        
        # 自动计算肖像图高度
        # ★ 修复：需要除以 (TOP_MARGIN - BOTTOM_MARGIN)，以补偿外部预留留白造成的垂直压缩
        H_portrait_auto = W_total * (total_h_portrait / total_w_portrait) / (TOP_MARGIN - BOTTOM_MARGIN)

        if PORTRAIT_HEIGHT_MODE == 'manual':
            H_portrait = PORTRAIT_HEIGHT_INCH
        else:
            H_portrait = H_portrait_auto

        # --- 画布总高度 ---
        H_total = H_target + GAP_TARGET_PORTRAIT + H_portrait + H_CBAR_REGION + H_LEGEND

        fig = plt.figure(figsize=(W_total, H_total), facecolor='white')

        # 各区域的纵向边界
        target_region_bottom   = (H_LEGEND + H_CBAR_REGION + H_portrait + GAP_TARGET_PORTRAIT) / H_total
        target_region_top      = 1.0
        target_region_height   = target_region_top - target_region_bottom

        portrait_region_bottom = (H_LEGEND + H_CBAR_REGION) / H_total
        portrait_region_top    = (H_LEGEND + H_CBAR_REGION + H_portrait) / H_total
        portrait_region_height = portrait_region_top - portrait_region_bottom

        cbar_region_bottom     = H_LEGEND / H_total
        cbar_region_height     = H_CBAR_REGION / H_total

        legend_region_bottom   = 0.0
        legend_region_height   = H_LEGEND / H_total

        # 5.4 绘制目标图
        gs_target = fig.add_gridspec(
            nrows, ncols,
            left=FIGURE_LEFT, right=FIGURE_RIGHT,
            top=target_region_bottom + target_region_height * gs_top,
            bottom=target_region_bottom + target_region_height * gs_bottom,
            hspace=SUBPLOT_HSPACE, wspace=SUBPLOT_WSPACE)

        axes_grid = np.empty((nrows, ncols), dtype=object)
        for r in range(nrows):
            for c in range(ncols):
                axes_grid[r, c] = fig.add_subplot(gs_target[r, c])
        axes_flat = axes_grid.flatten()

        scatters = []
        for i, var in enumerate(variables):
            ax = axes_flat[i]
            var_data = agg[agg['var'] == var]
            exp_points, exp_r_map = {}, {}
            for exp in exp_list:
                row = var_data[var_data['exp'] == exp]
                if not row.empty:
                    exp_points[exp] = (row['x'].values[0], row['y'].values[0])
                    exp_r_map[exp] = row['r_mean'].values[0]

            sc = draw_target_on_ax(ax, exp_points, exp_r_map, exp_marker_map,
                                   axis_limit, vmin, vmax, CMAP_CORR,
                                   ORIGIN_OFFSET_X, ORIGIN_OFFSET_Y)
            if sc is not None: scatters.append(sc)

            if SUBLABEL_ENABLE:
                letter = ascii_lowercase[i] if i < 26 else f'z{i - 25}'
                sublabel_ta = TextArea(
                    SUBLABEL_FMT.format(letter),
                    textprops=dict(fontsize=SUBLABEL_FONTSIZE,
                                   fontweight=SUBLABEL_WEIGHT,
                                   color='#222222'))
                varname_ta = TextArea(
                    var,
                    textprops=dict(fontsize=VAR_LABEL_FONTSIZE,
                                   fontweight=VAR_LABEL_WEIGHT,
                                   color='#222222'))
                packed = HPacker(children=[sublabel_ta, varname_ta],
                                 align='center', pad=0, sep=SUBLABEL_GAP)
                ab = AnnotationBbox(packed, (VAR_LABEL_X, VAR_LABEL_Y),
                                    xycoords='axes fraction',
                                    box_alignment=(0.0, 1.0),
                                    frameon=False, zorder=15)
                ax.add_artist(ab)
            else:
                ax.text(VAR_LABEL_X, VAR_LABEL_Y, var, transform=ax.transAxes,
                        fontsize=VAR_LABEL_FONTSIZE, fontweight=VAR_LABEL_WEIGHT,
                        va='top', ha='left', color='#222222', zorder=15)

        for j in range(n_vars, len(axes_flat)):
            axes_flat[j].set_visible(False)

        for ax in axes_flat:
            ax.tick_params(axis='x', bottom=False, labelbottom=False)
            ax.tick_params(axis='y', left=False, labelleft=False)

        for i in range(n_vars):
            ax = axes_flat[i]
            row = i // ncols
            col = i % ncols
            if row == nrows - 1:
                ax.tick_params(axis='x', bottom=True, labelbottom=True,
                               length=AXIS_TICK_LENGTH, width=AXIS_TICK_WIDTH, pad=AXIS_TICK_PAD)
            if col == 0:
                ax.tick_params(axis='y', left=True, labelleft=True,
                               length=AXIS_TICK_LENGTH, width=AXIS_TICK_WIDTH, pad=AXIS_TICK_PAD)

        last_row_start = (nrows - 1) * ncols
        for i in range(last_row_start, min(last_row_start + ncols, n_vars)):
            axes_flat[i].set_xlabel(r'$\gamma - 1$',
                                    fontsize=AXIS_LABEL_FONTSIZE, labelpad=AXIS_LABEL_PAD)
        for i in range(nrows):
            idx = i * ncols
            if idx < n_vars:
                axes_flat[idx].set_ylabel(r'$\beta - 1$',
                                          fontsize=AXIS_LABEL_FONTSIZE, labelpad=AXIS_LABEL_PAD)

        if is_special_layout and SHOW_ERROR_SUMMARY:
            summary_rect_combined = [
                SUMMARY_RECT[0],
                target_region_bottom + target_region_height * SUMMARY_RECT[1],
                SUMMARY_RECT[2],
                target_region_height * SUMMARY_RECT[3]
            ]
            summary_ax = fig.add_axes(summary_rect_combined)
            if SUBLABEL_ENABLE:
                idx_k = len(variables)
                letter_k = ascii_lowercase[idx_k] if idx_k < 26 else f'z{idx_k - 25}'
                sublabel_k = SUBLABEL_FMT.format(letter_k)
            else:
                sublabel_k = None
            draw_error_summary(summary_ax, agg, variables, sublabel_str=sublabel_k)

        # 5.5 绘制肖像图
        gs_portrait = fig.add_gridspec(
            3, 3,
            left=LEFT_MARGIN, right=RIGHT_MARGIN,
            top=portrait_region_bottom + portrait_region_height * TOP_MARGIN,
            bottom=portrait_region_bottom + portrait_region_height * BOTTOM_MARGIN,
            height_ratios=[H_TOP_TOTAL, H_HEAT, H_BOT],
            width_ratios=[W_HEAT, GAP_DIST, W_DIST],
            wspace=0.0, hspace=0.0)

        ax_header = fig.add_subplot(gs_portrait[0, 0])
        ax_heat = fig.add_subplot(gs_portrait[1, 0])
        if SHOW_DISTRIBUTION:
            ax_dist = fig.add_subplot(gs_portrait[1, 2])

        # ★ 为肖像图添加子图编号 (l)
        if SUBLABEL_ENABLE:
            idx_l = len(variables) + 1
            letter_l = ascii_lowercase[idx_l] if idx_l < 26 else f'z{idx_l - 25}'
            sublabel_l = SUBLABEL_FMT.format(letter_l)
            fig.text(LEFT_MARGIN - 0.03, 
                     portrait_region_bottom + portrait_region_height * TOP_MARGIN, 
                     sublabel_l, 
                     fontsize=SUBLABEL_FONTSIZE, 
                     fontweight=SUBLABEL_WEIGHT, 
                     color='#222222', 
                     ha='left', va='bottom')

        draw_physics_headers(ax_header, exp_order, H_MP_WEIGHT, H_CU_WEIGHT, H_PBL_WEIGHT)

        sns.heatmap(
            portrait, ax=ax_heat, cmap=CMAP_KGE, vmin=VMIN, vmax=VMAX, center=0,
            annot=SHOW_VALUES, fmt=".2f",
            annot_kws={"fontsize": FS_ANNOT},
            linewidths=1.0, linecolor="white",
            cbar=False,
        )
        for text in ax_heat.texts:
            text.set_color("black")

        for x in range(3, nexps, 3):
            ax_heat.axvline(x, color="#777777", linewidth=0.8)
        for x in range(9, nexps, 9):
            ax_heat.axvline(x, color="#333333", linewidth=1.5)

        ax_heat.set_xticks(np.arange(nexps) + 0.5)
        ax_heat.set_xticklabels(exp_order, rotation=0, fontsize=FS_TICK)
        ax_heat.set_yticklabels(portrait.index, rotation=0, fontsize=FS_TICK)
        ax_heat.tick_params(axis="both", length=0)
        ax_heat.set_xlabel("", fontsize=FS_MAIN, labelpad=9)
        ax_heat.set_ylabel("", fontsize=FS_MAIN)

        if SHOW_DISTRIBUTION:
            draw_distribution(ax_dist, portrait)

        # 5.6 底部双横向色带
        cbar_left_rect = [
            CBAR_LEFT_RECT[0],
            cbar_region_bottom + cbar_region_height * CBAR_LEFT_RECT[1],
            CBAR_LEFT_RECT[2],
            cbar_region_height * CBAR_LEFT_RECT[3]
        ]
        cbar_left_ax = fig.add_axes(cbar_left_rect)
        norm_corr = Normalize(vmin=vmin, vmax=vmax)
        cbar_left = fig.colorbar(scatters[0], cax=cbar_left_ax, norm=norm_corr,
                                 orientation='horizontal',
                                 ticks=[vmin, (vmin + vmax) / 2, vmax])
        cbar_left.set_ticklabels([f'{vmin:.2f}', f'{(vmin + vmax) / 2:.2f}', f'{vmax:.2f}'])
        cbar_left.ax.tick_params(labelsize=CBAR_TICK_FONTSIZE, length=2, width=0.6, pad=CBAR_TICK_PAD)
        cbar_left.ax.text(1.05, 0.5, CBAR_LABEL, transform=cbar_left.ax.transAxes,
                          fontsize=CBAR_LABEL_FONTSIZE, va='center', ha='left')
        cbar_left.outline.set_linewidth(CBAR_OUTLINE_WIDTH)
        cbar_left.outline.set_edgecolor('#888888')

        cbar_right_rect = [
            CBAR_RIGHT_RECT[0],
            cbar_region_bottom + cbar_region_height * CBAR_RIGHT_RECT[1],
            CBAR_RIGHT_RECT[2],
            cbar_region_height * CBAR_RIGHT_RECT[3]
        ]
        cbar_right_ax = fig.add_axes(cbar_right_rect)
        sm_kge = mpl.cm.ScalarMappable(norm=Normalize(vmin=VMIN, vmax=VMAX), cmap=CMAP_KGE)
        cbar_right = fig.colorbar(sm_kge, cax=cbar_right_ax, orientation='horizontal',
                                  ticks=CBAR_TICKS)
        cbar_right.ax.tick_params(labelsize=FS_CBAR_TICK, length=3, width=0.6, pad=2)
        cbar_right.ax.text(1.05, 0.5, "MKGE", transform=cbar_right.ax.transAxes,
                           fontsize=FS_CBAR_LABEL, va='center', ha='left')
        cbar_right.outline.set_linewidth(CBAR_OUTLINE_WIDTH)
        cbar_right.outline.set_edgecolor('#888888')

        # 5.7 最底部主图例
        if LEGEND_ENABLE:
            legend_handles = [Line2D([0], [0], marker='o', color='none',
                                     markerfacecolor='white', markeredgecolor=OBS_COLOR,
                                     markeredgewidth=OBS_EDGE_WIDTH,
                                     markersize=LEGEND_OBS_MARKER_SIZE,
                                     linestyle='None', label='Obs')]
            for exp in exp_list:
                legend_handles.append(Line2D([0], [0], marker=exp_marker_map[exp],
                                             color='none', markerfacecolor=LEGEND_MARKER_COLOR,
                                             markeredgecolor=LEGEND_MARKER_COLOR,
                                             markeredgewidth=LEGEND_MARKER_EDGEW,
                                             markersize=LEGEND_MARKER_SIZE,
                                             linestyle='None', label=exp))

            anchor_x = LEGEND_REGION_ANCHOR[0]
            anchor_y = legend_region_bottom + legend_region_height * LEGEND_REGION_ANCHOR[1]
            leg = fig.legend(handles=legend_handles, loc=LEGEND_LOC,
                             bbox_to_anchor=(anchor_x, anchor_y),
                             bbox_transform=fig.transFigure,
                             fontsize=LEGEND_FONTSIZE, title=LEGEND_TITLE,
                             title_fontsize=LEGEND_TITLE_FONTSIZE,
                             frameon=True, edgecolor=LEGEND_FRAME_EC, facecolor='none',
                             ncol=LEGEND_NCOL, columnspacing=LEGEND_COLUMNSPACING,
                             handletextpad=LEGEND_HANDLETEXTPAD,
                             labelspacing=LEGEND_LABELSPACING)
            leg.get_frame().set_linestyle(LEGEND_FRAME_LS)
            leg.get_frame().set_linewidth(LEGEND_FRAME_LW)

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out_path = os.path.join(OUTPUT_DIR, f"Figure_4.png")
        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)
        print(f"✅ 已保存: {out_path}")

    print("\n🎉 完成！")
