import os
import re
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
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
# ██████████████████████████ 硬编码控制参数 ██████████████████████████
# =============================================================================

# ---------- 坐标轴：刻度 & 标签 ----------
AXIS_TICK_FONTSIZE   = 24      # 坐标轴刻度数字字号
AXIS_LABEL_FONTSIZE  = 24      # 坐标轴标签字号
AXIS_LABEL_PAD       = 4       # 坐标轴标签与轴线的距离（单位：pt）
AXIS_TICK_LENGTH     = 3       # 刻度线长度（单位：pt）
AXIS_TICK_WIDTH      = 0.7     # 刻度线线宽
AXIS_TICK_PAD        = 2       # 刻度数字与轴线的距离（单位：pt）
AXIS_LIMIT           = 0.6     # 坐标轴显示范围（对称：-AXIS_LIMIT ~ +AXIS_LIMIT）

# ---------- 原点偏移：使 Obs(0,0) 不再位于子图正中心 ----------
ORIGIN_OFFSET_X      = 0.3     # 视野 X 方向偏移量
ORIGIN_OFFSET_Y      = 0.3     # 视野 Y 方向偏移量

# ---------- 同心圆：绘制数量控制 ----------
# 从 RING_RADII 中按顺序取前 RING_DRAW_COUNT 个半径进行绘制。
# 注意：不再限制半径大小，如果半径超出视野，超出部分会被坐标轴自动裁切。
RING_DRAW_COUNT      = 4       # 实际绘制同心圆的个数

# ---------- 轴内变量名标签（E / H / PR / T2M ...） ----------
VAR_LABEL_FONTSIZE   = 18      # 变量名字号
VAR_LABEL_WEIGHT     = 'bold'  # 变量名粗细：'normal' 或 'bold'
VAR_LABEL_X          = 0.035   # 变量名相对轴框的 X 位置（0=左，1=右）
VAR_LABEL_Y          = 0.965   # 变量名相对轴框的 Y 位置（0=下，1=上）

# ---------- 子图编号 (a)/(b)/(c) ... ----------
SUBLABEL_ENABLE      = True    # 是否显示子图编号
SUBLABEL_FONTSIZE    = 20      # 子图编号字号（与主图完全一致）
SUBLABEL_WEIGHT      = 'bold' # 子图编号粗细：'normal' 或 'bold'
SUBLABEL_FMT         = '({})'  # 编号格式，{} 会被替换为 a/b/c ...
SUBLABEL_GAP         = 4       # 子图编号与变量名之间的间隔（单位：pt）

# ---------- 同心圆半径标注 ----------
RING_LABEL_FONTSIZE  = 16      # 半径值（0.8 / 1.0）字号
RING_LABEL_RADII     = {0.6, 0.8}   # 哪些半径圆上标注数字

# ---------- Obs 观测点（每个子图中央的空心圆） ----------
OBS_SIZE             = 26      # Obs 空心圆面积大小
OBS_EDGE_WIDTH       = 1.2     # Obs 空心圆边线粗细

# ---------- 实验散点（每个方案+年份） ----------
POINT_SIZE           = 75      # 实验点面积大小
POINT_EDGE_WIDTH     = 0.5     # 实验点边线粗细

# ---------- 色带（Colorbar，全图最底部） ----------
CBAR_RECT            = [0.15, 0.00, 0.50, 0.012]  # [左, 底, 宽, 高]
CBAR_LABEL_FONTSIZE  = 18      # 色带标题字号
CBAR_TICK_FONTSIZE   = 18      # 色带刻度数字字号
CBAR_LABEL_PAD       = 4       # 色带标题距离
CBAR_TICK_PAD        = 2       # 色带刻度数字与色带的距离（pt）
CBAR_OUTLINE_WIDTH   = 0.6     # 色带外框线宽

# ---------- 主图例（全图底部居中） ----------
LEGEND_ENABLE          = True  # 是否显示图例总开关
LEGEND_BBOX            = (0.5, 0.02) # 图例锚点（底部居中，对应 loc='lower center'）
LEGEND_NCOL            = 7     # 每行显示 7 个图标（1个Obs + 6个组合，刚好排一行）
LEGEND_FONTSIZE        = 16    # 编号字号
LEGEND_TITLE           = ""    # 图例标题文字
LEGEND_TITLE_FONTSIZE  = 16    # 图例标题字号
LEGEND_MARKER_SIZE     = 10    # 图例中实验图标大小
LEGEND_OBS_MARKER_SIZE = 10    # 图例中 Obs 图标大小
LEGEND_HANDLETEXTPAD   = 0.2   # 图例中图标与文字之间的距离
LEGEND_COLUMNSPACING   = 0.3   # 图例列与列之间的间距
LEGEND_LABELSPACING    = 0.32  # 图例行与行之间的间距
LEGEND_MARKER_EDGEW    = 0.4   # 图例中实验图标边线粗细

# ---------- 跨年份 MKGE 差值统计（右下角） ----------
SUMMARY_RECT             = [0.6, 0.15, 0.38, 0.25] # 占据右下角2个格子的区域
SUMMARY_COLORS           = ['#4A8195', '#BD7777']  # C12 和 C22 的主色调
SUMMARY_BASELINE_YEAR    = 2005                    # 基准年（ΔMKGE 的参考年份）
SUMMARY_YLABEL_FONTSIZE  = 16    # y 轴变量名字号
SUMMARY_XTICK_FONTSIZE   = 14    # x 轴刻度字号
SUMMARY_TITLE_FONTSIZE   = 18    # 标题字号（仅控制文字，不控制图号）
SUMMARY_TITLE_PAD        = 2     # 标题与图形顶部的距离（pt）
SUMMARY_LEGEND_FONTSIZE  = 13    # 图例字号
SUMMARY_GRID_ALPHA       = 0.15  # y 向网格线透明度
SUMMARY_GRID_WIDTH       = 0.5   # y 向网格线宽度

# ---------- 整图布局 ----------
CELL_SIZE        = 2.8     # 每个子图基准边长（英寸）
MAX_COLS         = 4       # 每行最多几列子图
FIGURE_LEFT      = 0.06    # 整图左边距
FIGURE_RIGHT     = 0.985   # 整图右边距
FIGURE_BOTTOM    = 0.16    # 整图底边距（针对10变量拉高，留出底部色带和图例的空间）
FIGURE_TOP       = 0.985   # 整图顶边距
SUBPLOT_HSPACE   = 0.0     # 子图行间距（0=无缝拼接）
SUBPLOT_WSPACE   = 0.0     # 子图列间距

# ---------- 输出 ----------
DPI                = 600   # 导出图片分辨率
SHOW_ERROR_SUMMARY = True  # 是否显示右下角统计图

# =============================================================================
# 以下为运行逻辑，一般无需修改
# =============================================================================

# ================== 🎨 全局字体与样式 ==================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

# 强制新罗马公式配置（完全对齐成功案例）
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Times New Roman'
plt.rcParams['mathtext.it'] = 'Times New Roman:italic'
plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'

# 其他全局样式参数更新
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

# ==================== 实验组合编号映射 ====================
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
    _CODE_STR_TO_C[f"{_m}-{_c}-{_p}"]        = _cname
    _CODE_STR_TO_C[f"{_m}_{_c}_{_p}"]        = _cname
    _CODE_STR_TO_C[f"{_m}{_c}{_p}"]          = _cname
    _CODE_STR_TO_C[f"{_m}{_c:02d}{_p:02d}"]  = _cname

def exp_to_c(exp):
    s = str(exp).strip()
    if s in _CODE_STR_TO_C: return _CODE_STR_TO_C[s]
    nums = re.findall(r'\d+', s)
    if len(nums) >= 3:
        tup = (int(nums[0]), int(nums[1]), int(nums[2]))
        if tup in _CODE_TUPLE_TO_C: return _CODE_TUPLE_TO_C[tup]
    return s

def _exp_sort_key(s):
    m = re.search(r'\d+', str(s))
    return int(m.group()) if m else 10 ** 9

# ==================== Path 工具 ====================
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

# ==================== 数据/配色参数 ====================
INPUT_CSV  = r"D:\Data\WRF_sens_plots\Taylor_diagrams\add_extension_comparison.csv"
OUTPUT_DIR = r"D:\Data\VScode\PythonCode"
TARGET_DOM  = "d02"
EXPERIMENTS = []
YEARS       = []
TARGET_VARS = []
CORR_COL    = 'corr'

RING_RADII       = [0.2, 0.4, 0.6, 0.8, 1.0]     # 候选同心圆半径（绘制时按 RING_DRAW_COUNT 取前 N 个）
RING_LINE_COLOR  = '#c8c8c8'
RING_LINE_STYLE  = (0, (4, 3))
RING_LINE_WIDTH  = 0.6
RING_LABEL_COLOR = '#9a9a9a'

OBS_COLOR        = 'crimson'
POINT_EDGE_COLOR = '#1a1a1a'

CMAP = LinearSegmentedColormap.from_list(
    "corr_rg",
    ["#a50026", "#d73027", "#f46d43", "#fdae61", "#fee08b",
     "#ffffbf", "#d9ef8b", "#a6d96a", "#66bd63", "#1a9850", "#006837"],
    N=256,
)
CBAR_LABEL = 'Correlation Coefficient (R)'
LEGEND_MARKER_COLOR = '#3a3a3a'

EXP_MARKER_INDICES = {
    'C12': [9, 10, 11, 12, 13, 14, 15, 16],   # 三角形
    'C22': [0, 1, 2, 3, 4, 5, 6, 7, 8, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
}

# ==================== 辅助函数 ====================
def generate_marker_map(exp_year_list, exp_marker_indices):
    marker_map = {}
    exp_years = {}
    for exp, yr in exp_year_list:
        exp_years.setdefault(exp, []).append(yr)
    for exp, years in exp_years.items():
        years_sorted = sorted(years)
        indices = exp_marker_indices.get(exp, list(range(len(MARKER_POOL))))
        for i, yr in enumerate(years_sorted):
            idx = indices[i % len(indices)]
            marker_map[(exp, yr)] = MARKER_POOL[idx]
    return marker_map

def round_down_to_01(x):
    return np.floor(x * 10) / 10

def draw_robustness_summary(ax, agg, variables, exp_list, years, sublabel_str=None):
    """绘制跨年份 MKGE 相对基准年的差值（ΔMKGE）。

    - X 轴：变量名（旋转 45°）
    - Y 轴：各年份 MKGE 相对基准年（SUMMARY_BASELINE_YEAR）的差值
    - 柱体颜色：每个实验一种主色调，不同年份用深浅色区分
    - 柱体排列：按年份分组，同一年份的不同组合紧挨在一起
    - sublabel_str: 若提供，则与标题文字组合显示；图号用 SUBLABEL_FONTSIZE
    """
    baseline_year = SUMMARY_BASELINE_YEAR
    if baseline_year not in years:
        baseline_year = min(years)
        print(f"⚠️ 警告：基准年 {SUMMARY_BASELINE_YEAR} 不在 years 中，改用 {baseline_year} 作为基准")

    other_years = [y for y in years if y != baseline_year]
    if not other_years:
        ax.text(0.5, 0.5, "No comparison years available",
                transform=ax.transAxes, ha='center', va='center',
                fontsize=SUMMARY_TITLE_FONTSIZE)
        return

    # --- 预先计算所有 (exp, var, year) 的 KGE ---
    kge_dict = {}
    for _, row in agg.iterrows():
        term = (1 - row['r_mean']) ** 2 + row['y'] ** 2 + row['x'] ** 2
        kge_dict[(row['exp'], row['var'], row['year'])] = 1 - np.sqrt(max(term, 0))

    x = np.arange(len(variables))
    n_bars = len(exp_list) * len(other_years)
    if n_bars == 0:
        return
    bar_width = 0.8 / n_bars

    # --- 变量范围斑马线：按变量交替绘制浅色竖向背景带，
    #     便于快速分辨每一组柱子属于哪个变量 ---
    for i in range(len(variables)):
        if i % 2 == 0:
            ax.axvspan(i - 0.5, i + 0.5, color='#efefef',
                       linewidth=0, zorder=0)

    # --- 配色：按年份分配主色系（第 1 个对比年份=蓝色系，第 2 个=红色系…），
    #     同一年份内不同实验用同色系深浅色区分 ---
    year_color_families = [
        ['#4A8195', '#7FA9BA', '#A9C8D3'],   # 第 1 个对比年份：蓝色系
        ['#BD7777', '#D4A0A0', '#E4C4C4'],   # 第 2 个对比年份：红色系
        ['#6AA84F', '#92C278', '#B8DCA6'],   # 第 3 个对比年份：绿色系（备用）
        ['#E69138', '#EFB370', '#F6D3A6'],   # 第 4 个对比年份：橙色系（备用）
    ]

    # --- 逐年、逐实验绘制（年份在外层，实现同一年份的柱子相邻成组） ---
    bar_idx = 0
    for year_i, yr in enumerate(other_years):
        family = year_color_families[year_i % len(year_color_families)]
        for exp_i, exp in enumerate(exp_list):
            diffs = []
            for var in variables:
                kge_base = kge_dict.get((exp, var, baseline_year), np.nan)
                kge_yr   = kge_dict.get((exp, var, yr), np.nan)
                if pd.isna(kge_base) or pd.isna(kge_yr):
                    diffs.append(0.0)
                else:
                    diffs.append(kge_yr - kge_base)

            offset = (bar_idx - (n_bars - 1) / 2) * bar_width
            color = family[exp_i % len(family)]
            ax.bar(x + offset, diffs, width=bar_width * 0.85,
                   color=color, edgecolor='none', linewidth=0,
                   label=f'{exp}-{yr}', zorder=2)
            bar_idx += 1

    # --- 零基准线 ---
    ax.axhline(0, color='#333333', lw=0.6, zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels(variables, fontsize=SUMMARY_XTICK_FONTSIZE,
                       rotation=45, ha='right')
    ax.set_ylabel(r'$\Delta$MKGE',
                  fontsize=SUMMARY_YLABEL_FONTSIZE)

    # --- 标题：图号与文字字号解耦 ---
    if sublabel_str is not None:
        sublabel_ta = TextArea(
            sublabel_str,
            textprops=dict(fontsize=SUBLABEL_FONTSIZE,
                           fontweight=SUBLABEL_WEIGHT,
                           color='#222222'))
        title_ta = TextArea(
            'Interannual KGE Change',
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
        ax.set_title('Interannual KGE Change', fontsize=SUMMARY_TITLE_FONTSIZE,
                     loc="left", pad=SUMMARY_TITLE_PAD)

    ax.legend(loc='best', frameon=False, fontsize=SUMMARY_LEGEND_FONTSIZE,
              ncol=2, columnspacing=0.6, handletextpad=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", labelsize=SUMMARY_XTICK_FONTSIZE)
    ax.grid(axis="y", alpha=SUMMARY_GRID_ALPHA, linewidth=SUMMARY_GRID_WIDTH)
    ax.set_axisbelow(True)


def draw_target_on_ax(ax, exp_points, exp_r_map, exp_marker_map,
                      axis_limit, vmin, vmax, cmap,
                      offset_x=0.0, offset_y=0.0):
    """绘制单个子图。"""
    ax.set_aspect('equal', adjustable='box')

    ax.set_xlim(-axis_limit + offset_x, axis_limit + offset_x)
    ax.set_ylim(-axis_limit + offset_y, axis_limit + offset_y)

    ax.axhline(0, color='#888888', lw=0.6, zorder=1)
    ax.axvline(0, color='#888888', lw=0.6, zorder=1)

    # === 同心圆：按 RING_DRAW_COUNT 取前 N 个半径，不限制最大半径 ===
    rings_to_draw = [r for r in RING_RADII[:RING_DRAW_COUNT] if 0 < r]
    for r in rings_to_draw:
        ax.add_patch(Circle((0, 0), r, fill=False, ec=RING_LINE_COLOR,
                            lw=RING_LINE_WIDTH, ls=RING_LINE_STYLE, zorder=1))
        # 半径标注仍受视野范围限制，避免标在图框外面看不见
        if r in RING_LABEL_RADII and r <= axis_limit + max(abs(offset_x), abs(offset_y)):
            ax.text(r, 0.02, f'{r:.1f}', ha='center', va='bottom',
                    fontsize=RING_LABEL_FONTSIZE, color=RING_LABEL_COLOR, zorder=2)

    ax.scatter(0, 0, marker='o', s=OBS_SIZE, facecolor='white', edgecolor=OBS_COLOR,
               linewidths=OBS_EDGE_WIDTH, zorder=10)

    norm = Normalize(vmin=vmin, vmax=vmax)
    sc = None
    for key, (x, y) in exp_points.items():
        r_val = np.clip(exp_r_map.get(key, 0.0), vmin, vmax)
        sc = ax.scatter(x, y, c=[r_val], norm=norm, cmap=cmap,
                        marker=exp_marker_map[key], s=POINT_SIZE,
                        edgecolors=POINT_EDGE_COLOR, linewidths=POINT_EDGE_WIDTH, zorder=5)
    return sc


# ==================== 主程序 ====================
if __name__ == "__main__":
    if not os.path.exists(INPUT_CSV):
        print(f"❌ 找不到文件: {INPUT_CSV}")
        raise SystemExit(1)

    df = pd.read_csv(INPUT_CSV, dtype={'exp': str})
    if CORR_COL not in df.columns:
        print(f"❌ 错误：CSV 中找不到列名 '{CORR_COL}'")
        raise SystemExit(1)

    df['exp'] = df['exp'].map(exp_to_c)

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

    if not YEARS:
        years = sorted(df['year'].unique())
    else:
        years = [y for y in YEARS if y in df['year'].unique()]

    exp_year_list = []
    for exp in exp_list:
        for yr in years:
            sub = df[(df['exp'] == exp) & (df['year'] == yr)]
            if len(sub) > 0:
                exp_year_list.append((exp, yr))

    print(f"✅ 共 {len(exp_list)} 个方案：{exp_list}")
    print(f"✅ 共 {len(years)} 个年份：{years}")

    exp_marker_map = generate_marker_map(exp_year_list, EXP_MARKER_INDICES)

    for dom in domains:
        dom_data = df[df['dom'] == dom]
        variables = sorted(dom_data['var'].unique())
        if not variables: continue

        agg = (dom_data.groupby(['var', 'exp', 'year'])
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

        axis_limit = AXIS_LIMIT
        n_vars = len(variables)
        ncols = min(MAX_COLS, n_vars)
        nrows = int(np.ceil(n_vars / ncols))

        is_special_layout = (n_vars == 10 and ncols == 4)
        current_bottom = 0.16 if is_special_layout else FIGURE_BOTTOM

        fig_w = CELL_SIZE * ncols / (FIGURE_RIGHT - FIGURE_LEFT)
        fig_h = CELL_SIZE * nrows / (FIGURE_TOP   - current_bottom)

        fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h),
                                 sharex=True, sharey=True,
                                 gridspec_kw=dict(hspace=SUBPLOT_HSPACE, wspace=SUBPLOT_WSPACE))
        axes_flat = np.atleast_1d(axes).flatten()

        fig.subplots_adjust(left=FIGURE_LEFT, right=FIGURE_RIGHT,
                            bottom=current_bottom, top=FIGURE_TOP,
                            hspace=SUBPLOT_HSPACE, wspace=SUBPLOT_WSPACE)

        scatters = []
        for i, var in enumerate(variables):
            ax = axes_flat[i]
            var_data = agg[agg['var'] == var]
            exp_points, exp_r_map = {}, {}
            for key in exp_year_list:
                exp, yr = key
                row = var_data[(var_data['exp'] == exp) & (var_data['year'] == yr)]
                if not row.empty:
                    exp_points[key] = (row['x'].values[0], row['y'].values[0])
                    exp_r_map[key] = row['r_mean'].values[0]

            sc = draw_target_on_ax(ax, exp_points, exp_r_map, exp_marker_map,
                                   axis_limit, vmin, vmax, CMAP,
                                   ORIGIN_OFFSET_X, ORIGIN_OFFSET_Y)
            if sc is not None: scatters.append(sc)

            # 子图编号 + 变量名：编号在变量名之前，整体位于左上角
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

        legend_handles = None
        if LEGEND_ENABLE:
            legend_handles = [Line2D([0], [0], marker='o', color='none',
                                     markerfacecolor='white', markeredgecolor=OBS_COLOR,
                                     markeredgewidth=OBS_EDGE_WIDTH, markersize=LEGEND_OBS_MARKER_SIZE,
                                     linestyle='None', label='Obs')]
            for key in exp_year_list:
                exp, yr = key
                legend_handles.append(Line2D([0], [0], marker=exp_marker_map[key],
                                             color='none', markerfacecolor=LEGEND_MARKER_COLOR,
                                             markeredgecolor=LEGEND_MARKER_COLOR,
                                             markeredgewidth=LEGEND_MARKER_EDGEW,
                                             markersize=LEGEND_MARKER_SIZE,
                                             linestyle='None', label=f'{exp} ({yr})'))

        if is_special_layout:
            if SHOW_ERROR_SUMMARY:
                summary_ax = fig.add_axes(SUMMARY_RECT)
                # 生成柱状图的子图编号 (k)
                if SUBLABEL_ENABLE:
                    idx = len(variables)
                    letter = ascii_lowercase[idx] if idx < 26 else f'z{idx - 25}'
                    sublabel_str = SUBLABEL_FMT.format(letter)
                else:
                    sublabel_str = None
                draw_robustness_summary(summary_ax, agg, variables, exp_list, years,
                                        sublabel_str=sublabel_str)

            if scatters:
                cbar_ax = fig.add_axes(CBAR_RECT)
                norm = Normalize(vmin=vmin, vmax=vmax)
                cbar = fig.colorbar(scatters[0], cax=cbar_ax, norm=norm,
                                    orientation='horizontal', ticks=[vmin, (vmin + vmax) / 2, vmax])
                cbar.set_ticklabels([f'{vmin:.2f}', f'{(vmin + vmax) / 2:.2f}', f'{vmax:.2f}'])
                cbar.ax.tick_params(labelsize=CBAR_TICK_FONTSIZE, length=2, width=0.6, pad=CBAR_TICK_PAD)
                cbar.ax.text(1.05, 0.5, CBAR_LABEL, transform=cbar.ax.transAxes,
                             fontsize=CBAR_LABEL_FONTSIZE, va='center', ha='left')
                cbar.outline.set_linewidth(CBAR_OUTLINE_WIDTH)
                cbar.outline.set_edgecolor('#888888')

            if LEGEND_ENABLE and legend_handles is not None:
                leg = fig.legend(handles=legend_handles, loc='lower center',
                           bbox_to_anchor=LEGEND_BBOX, bbox_transform=fig.transFigure,
                           fontsize=LEGEND_FONTSIZE, title=LEGEND_TITLE, title_fontsize=LEGEND_TITLE_FONTSIZE,
                           frameon=True, edgecolor='#666666', facecolor='none',
                           ncol=LEGEND_NCOL, columnspacing=LEGEND_COLUMNSPACING,
                           handletextpad=LEGEND_HANDLETEXTPAD, labelspacing=LEGEND_LABELSPACING)
                leg.get_frame().set_linestyle('--')
                leg.get_frame().set_linewidth(1.5)
        else:
            sm = mpl.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=CMAP)
            cbar = fig.colorbar(sm, ax=axes_flat[:n_vars].tolist(), orientation='horizontal',
                                fraction=0.03, pad=0.08)
            cbar.ax.text(1.05, 0.5, CBAR_LABEL, transform=cbar.ax.transAxes,
                         fontsize=CBAR_LABEL_FONTSIZE, va='center', ha='left')

            if LEGEND_ENABLE and legend_handles is not None:
                leg = fig.legend(handles=legend_handles, loc='upper left',
                           bbox_to_anchor=(0.78, 0.18, 0.20, 0.62), bbox_transform=fig.transFigure,
                           fontsize=LEGEND_FONTSIZE, title=LEGEND_TITLE, title_fontsize=LEGEND_TITLE_FONTSIZE,
                           frameon=True, edgecolor='#666666', facecolor='none',
                           ncol=2, columnspacing=LEGEND_COLUMNSPACING,
                           handletextpad=LEGEND_HANDLETEXTPAD, labelspacing=LEGEND_LABELSPACING)
                leg.get_frame().set_linestyle('--')
                leg.get_frame().set_linewidth(1.5)

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out_path = os.path.join(OUTPUT_DIR, f"Figure_7.png")
        plt.savefig(out_path, dpi=DPI)
        plt.close(fig)
        print(f"✅ 已保存: {out_path}")

    print("\n🎉 完成！")
