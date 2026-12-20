import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import os

# ================== 🎨 全局样式与硬编码配置区 ==================

# ---------- 1. 字体与大小控制 ----------
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

# 【保留】这套在您环境验证成功的强制新罗马公式配置
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Times New Roman'
plt.rcParams['mathtext.it'] = 'Times New Roman:italic'
plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'

FS_TITLE = 50        # 子图标题 (a), (b), (c) 字号
FS_LABEL = 40        # 坐标轴标签字号 (KGE, Spearman)
FS_TICK = 36         # 坐标轴刻度及 Y 轴变量名字号
FS_LEGEND = 30       # 底部图例字号
FS_MATRIX_TEXT = 24  # 矩阵内数值字号
FS_MATRIX_TITLE = 30 # 矩阵上方标题 (变量名) 字号
FS_MATRIX_TICK = 30  # 矩阵 XY 轴数据集名称字号

# ---------- 2. 整体布局控制 ----------
FIGSIZE = (28, 14)                 # 画布总尺寸 (宽, 高)
GRID_H_RATIOS = [3, 2]             # 右侧上下两行的高度比 (b图 vs 矩阵图)
GRID_W_RATIOS = [1.2, 1.0]         # 左右两列的宽度比 (a图 vs b图)
HSPACE = 0.5                       # 右侧上下子图(b和矩阵)的垂直间距
WSPACE = 0.2                       # 左右两列(a和b)的水平间距
MATRIX_WSPACE = 0.3               # 右下角两个矩阵之间的距离

SUB_TOP = 0.92                     # 绘图区顶部留白
SUB_BOTTOM = 0.10                  # 绘图区底部留白 
SUB_LEFT = 0.06                    # 绘图区左侧留白
SUB_RIGHT = 0.97                   # 绘图区右侧留白

# ---------- 3. 图例位置与排列控制 ----------
LEGEND_NCOL = 12                    # 图例分为几列 (12个数据集，排成2行6列)
LEGEND_LOC = "lower left"          # 图例锚点 (left 左对齐, center 居中)
LEGEND_BBOX = (0.00, -0.08)        # 图例具体坐标 (X, Y)。X=0.06 与左侧留白对齐。

# ---------- 4. 图(b)柱状图参数控制 (独立固定) ----------
BAR_COLOR = "#2c7bb6"              # 柱子颜色
BAR_ALPHA = 0.85                   # 柱子透明度
BAR_LINEWIDTH = 1.2                # 柱子边框粗细
ERR_LINEWIDTH = 1.5                # 四分位距(IQR)误差线粗细
BAR_FIXED_HEIGHT = 0.6             # 图(b)柱子绝对固定高度
STRIPE_FIXED_HEIGHT = 1.0          # 图(b)背景斑马线绝对固定高度
REFERENCE_LINE_X = 0.7             # 图(b)的浅蓝色参考虚线位置

# ---------- 5. Y 轴动态排版控制 (仅图a使用) ----------
Y_ROW_HEIGHT = 1.0                 # 图(a)每个数据集固定的占据高度
Y_MARGIN = 0.4                     # 图(a)斑马线框内部的上下边缘留白
Y_VAR_GAP = 0                      # 变量之间完全无缝隙，形成单条分界线
Y_BUFFER = 0.05                    # 蓝色柱子微小的外延，用于完美覆盖边框线防白缝

# ---------- 6. 数据与计算控制 ----------
INPUT_FILE = r"D:\Data\WRF_sens_plots\Taylor_diagrams\all_comparison_china.csv"
OUTPUT_DIR = r"D:\Data\VScode\PythonCode"
TARGET_DOM = "d02"          
N_PERMUTATIONS = 1000
RANDOM_SEED = 42
DPI         = 600

# ---------- 7. 图(a)散点与线宽控制 ----------
SCATTER_SIZE = 36              # 散点大小 (matplotlib s 参数)
SCATTER_ALPHA = 0.7            # 散点透明度
IQR_LINEWIDTH = 8            # 四分位区间(IQR)竖线粗细
IQR_ALPHA = 0.9                # 四分位区间竖线透明度
MEAN_MARKER_SIZE = 10           # 均值圆点大小
MEAN_MARKER_EDGE_WIDTH = 1.2   # 均值圆点黑色描边粗细

# ================== 📊 数据读取与预处理 ==================
os.makedirs(OUTPUT_DIR, exist_ok=True)
df = pd.read_csv(INPUT_FILE)

# 按目标域筛选数据；"all" 时把 domain 拼接到 ds 名称中
if TARGET_DOM.lower() == "all":
    df_sub = df.copy()
    df_sub["ds"] = df_sub["ds"] + "_" + df_sub["dom"]
    dom_label = "all"
else:
    df_sub = df[df["dom"] == TARGET_DOM].copy()
    dom_label = TARGET_DOM

# 数据集名称简写映射
name_map = {'CERES_SYN': 'CERES', 'GLDAS-NOAH': 'GLDAS', 'Chinamet': 'ChinaMet'}
df_sub['ds'] = df_sub['ds'].replace(name_map)
variables = sorted(df_sub["var"].unique())

# ================== 🛠️ 核心计算函数 ==================
def get_kge_arrays(var_data):
    """将某变量的数据整理为 {数据集: KGE 数组} 的形式"""
    exps = sorted(var_data["exp"].unique())
    datasets = sorted(var_data["ds"].unique())
    kge_dict = {}
    for ds in datasets:
        sub = var_data[var_data["ds"] == ds].set_index("exp")
        vals = np.array([sub.loc[e, "kge"] if e in sub.index else np.nan for e in exps])
        kge_dict[ds] = vals
    return exps, datasets, kge_dict

def compute_distribution(var_data):
    """计算每个数据集 KGE 的均值、四分位数及原始值"""
    exps, datasets, kge_dict = get_kge_arrays(var_data)
    dist = {}
    for ds in datasets:
        vals = kge_dict[ds][~np.isnan(kge_dict[ds])]
        if len(vals) > 0:
            dist[ds] = {"mean": np.mean(vals), "q1": np.percentile(vals, 25), "q3": np.percentile(vals, 75), "values": vals}
    return dist

def compute_ranking_exact(var_data):
    """计算各数据集之间实验排名的平均 Spearman 相关及其分布（含四分位距）"""
    exps = var_data["exp"].unique()
    datasets = var_data["ds"].unique()
    if len(datasets) < 2:
        return {"mean_rho": np.nan, "min_rho": np.nan, "max_rho": np.nan, "datasets": datasets, "rho_list": []}

    # 每个数据集内对实验按 KGE 降序排名
    rank_dict = {}
    all_exps = set(exps)
    for ds in datasets:
        sub = var_data[var_data["ds"] == ds]
        sorted_df = sub.sort_values("kge", ascending=False)
        rank = {exp: idx+1 for idx, exp in enumerate(sorted_df["exp"].values)}
        for e in all_exps:
            if e not in rank:
                rank[e] = len(all_exps)
        rank_dict[ds] = rank

    # 计算所有数据集两两之间的 Spearman 相关
    ds_list = list(datasets)
    rho_list = []
    exp_order = sorted(all_exps)
    for i in range(len(ds_list)):
        for j in range(i+1, len(ds_list)):
            r1 = [rank_dict[ds_list[i]][e] for e in exp_order]
            r2 = [rank_dict[ds_list[j]][e] for e in exp_order]
            if len(r1) < 2: continue
            rho, _ = spearmanr(r1, r2)
            if not np.isnan(rho):
                rho_list.append(rho)
                
    mean_rho = np.mean(rho_list) if rho_list else np.nan
    min_rho = np.min(rho_list) if rho_list else np.nan
    max_rho = np.max(rho_list) if rho_list else np.nan

    return {"mean_rho": mean_rho, "min_rho": min_rho, "max_rho": max_rho, "datasets": datasets, "rho_list": rho_list}

def compute_rho_matrix(var_data):
    """计算数据集两两之间 KGE 的 Spearman 相关矩阵"""
    exps, datasets, kge_dict = get_kge_arrays(var_data)
    n = len(datasets)
    mat = np.ones((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = kge_dict[datasets[i]], kge_dict[datasets[j]]
            mask = ~np.isnan(a) & ~np.isnan(b)
            if mask.sum() >= 2: 
                mat[i, j] = mat[j, i] = spearmanr(a[mask], b[mask])[0]
            else: 
                mat[i, j] = mat[j, i] = np.nan
    return datasets, mat

# ================== 🧮 数据计算执行 ==================
dist_results, rank_results, uncertainty_results = {}, {}, {}
for var in variables:
    vd = df_sub[df_sub["var"] == var]
    dist_results[var] = compute_distribution(vd)          # KGE 分布
    rank_results[var] = compute_ranking_exact(vd)         # 排名一致性
    
    # 用各数据集均值之间的标准差衡量该变量的不确定性
    if len(dist_results[var]) > 1:
        means = [dist_results[var][ds]["mean"] for ds in dist_results[var]]
        uncertainty_results[var] = np.std(means, ddof=1)
    else:
        uncertainty_results[var] = np.nan

# 图(b) x 轴下限：所有 rho 的最小值再留一点边距
all_rhos = [rho for var in variables for rho in rank_results[var]["rho_list"]]
x_min_limit = min(all_rhos) - 0.05 if all_rhos else 0.0
x_min_limit = max(-0.05, x_min_limit) 

# ================== 📐 图(a)动态 X 轴计算 (轴调换后，变量沿 X 轴排布) ==================
# 收集所有数据集名称，统一配色
all_ds_union = sorted(set().union(*[set(dist_results[v].keys()) for v in variables]))
cmap = plt.get_cmap("tab20", max(len(all_ds_union), 1))
ds_color = {ds: cmap(i) for i, ds in enumerate(all_ds_union)}

# 逐个变量计算其在 X 轴上的区段与各数据集坐标
x_tops, x_bottoms, x_centers = [], [], []
x_ds_coords = []    
current_x = 0

for var in variables:
    n_ds = len(dist_results[var])
    h = n_ds * Y_ROW_HEIGHT + 2 * Y_MARGIN
    
    x_bottoms.append(current_x)
    x_tops.append(current_x + h)
    x_centers.append(current_x + h / 2)
    
    coords = [current_x + Y_MARGIN + Y_ROW_HEIGHT / 2 + k * Y_ROW_HEIGHT for k in range(n_ds)]
    x_ds_coords.append(coords)
    
    current_x += h + Y_VAR_GAP

total_x_width = current_x - Y_VAR_GAP

# ================== 🖼️ 开始绘图 ==================
fig = plt.figure(figsize=FIGSIZE)
gs_main = gridspec.GridSpec(2, 2, height_ratios=GRID_H_RATIOS, width_ratios=GRID_W_RATIOS, hspace=HSPACE, wspace=WSPACE)
fig.subplots_adjust(top=SUB_TOP, bottom=SUB_BOTTOM, left=SUB_LEFT, right=SUB_RIGHT)

# ---------- (a) 左侧全高：KGE 绝对值分布散点图 (轴已调换) ----------
ax_a = fig.add_subplot(gs_main[:, 0])

# Y 轴范围：所有 KGE 值的整体范围加 5% 边距
all_kges = [val for var in variables for ds in dist_results[var] for val in dist_results[var][ds]["values"]]
kge_min, kge_max = min(all_kges), max(all_kges)
kge_range = kge_max - kge_min
ax_a.set_ylim(kge_min - kge_range * 0.05, kge_max + kge_range * 0.05)

for idx, var in enumerate(variables):
    x_bot, x_top = x_bottoms[idx], x_tops[idx]
    bg_color = '#e5e5e5' if idx % 2 == 0 else '#ffffff'
    
    # 斑马线背景（交替灰白）
    ax_a.axvspan(x_bot, x_top, color=bg_color, alpha=1.0, zorder=0, edgecolor='#b0b0b0', linewidth=1.2)
        
    dist = dist_results[var]
    ds_list = sorted(dist.keys())
    n_ds = len(ds_list)
    if n_ds == 0: continue

    # 蓝色柱体：各数据集 KGE 均值的标准差 sigma_u
    if n_ds > 1:
        means = [dist[ds]["mean"] for ds in ds_list]
        grand_std = np.std(means, ddof=1)
        
        rect = patches.Rectangle(
            (x_bot - Y_BUFFER, 0), 
            (x_top - x_bot) + 2 * Y_BUFFER, 
            grand_std, 
            facecolor='#8bbbe3', alpha=0.4, edgecolor='none', zorder=0.5
        )
        ax_a.add_patch(rect)
        
        # 蓝色柱体顶端的虚线
        ax_a.plot([x_bot, x_top], [grand_std, grand_std], color='#4a7ca5', linewidth=1.5, linestyle='--', zorder=0.6)
    
    # 每个数据集：散点 + IQR 竖线 + 均值点
    for k, ds in enumerate(ds_list):
        d = dist[ds]
        c = ds_color[ds]
        x = x_ds_coords[idx][k] 
        # 使用第 7 组参数控制散点大小与透明度
        ax_a.scatter(np.full_like(d["values"], x), d["values"], s=SCATTER_SIZE, alpha=SCATTER_ALPHA, color=c, edgecolors="none", zorder=1)
        # 使用第 7 组参数控制 IQR 竖线粗细与透明度
        ax_a.vlines(x, d["q1"], d["q3"], color=c, linewidth=IQR_LINEWIDTH, alpha=IQR_ALPHA, zorder=2)
        # 使用第 7 组参数控制均值点大小与描边粗细
        ax_a.plot(x, d["mean"], "o", color=c, markersize=MEAN_MARKER_SIZE, markeredgecolor="black", markeredgewidth=MEAN_MARKER_EDGE_WIDTH, zorder=3)

ax_a.set_xticks(x_centers)
ax_a.set_xticklabels(variables, fontsize=FS_TICK,  rotation=45, ha='right')
ax_a.set_xlim(-0.1, total_x_width + 0.1) 

# Y 轴标签：KGE 与 sigma_u 合并
ax_a.set_ylabel(r"KGE / $\sigma_u$", fontsize=FS_LABEL)
ax_a.set_title("(a)", fontsize=FS_TITLE, loc='left', pad=10, )
ax_a.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
ax_a.tick_params(axis='y', labelsize=FS_TICK)

# ---------- (b) 右侧上部：Spearman 排名一致性柱状图 (轴已调换) ----------
ax_b = fig.add_subplot(gs_main[0, 1])
x_centers_b = np.arange(len(variables))

for idx, var in enumerate(variables):
    x = x_centers_b[idx]
    rk = rank_results[var]
    
    # 斑马线背景
    bg_color = '#e5e5e5' if idx % 2 == 0 else '#ffffff'
    ax_b.axvspan(x - STRIPE_FIXED_HEIGHT/2, x + STRIPE_FIXED_HEIGHT/2, color=bg_color, alpha=1.0, zorder=0, edgecolor='#b0b0b0', linewidth=1)
        
    if len(rk["rho_list"]) > 0:
        cap_w = BAR_FIXED_HEIGHT / 2
        # 平均 rho 柱
        ax_b.bar(x, rk["mean_rho"], width=BAR_FIXED_HEIGHT, color=BAR_COLOR, alpha=BAR_ALPHA, edgecolor='black', linewidth=BAR_LINEWIDTH, zorder=1)
        
        # 误差线：四分位距 IQR（竖直主线 + 上下横帽）
        rho_arr = np.array(rk["rho_list"])
        q1, q3 = np.percentile(rho_arr, 25), np.percentile(rho_arr, 75)
        ax_b.plot([x, x], [q1, q3], color='black', linewidth=ERR_LINEWIDTH, zorder=2)
        ax_b.plot([x-cap_w, x+cap_w], [q1, q1], color='black', linewidth=ERR_LINEWIDTH, zorder=2) 
        ax_b.plot([x-cap_w, x+cap_w], [q3, q3], color='black', linewidth=ERR_LINEWIDTH, zorder=2) 
        
        # 均值白点
        ax_b.scatter(x, rk["mean_rho"], color="white", edgecolor="black", s=30, zorder=3)

# 浅蓝色参考虚线（横线）
ax_b.axhline(REFERENCE_LINE_X, color='#7fb3d5', linestyle='--', linewidth=2.5, alpha=0.8, zorder=0.5)

ax_b.set_xticks(x_centers_b)
ax_b.set_xticklabels(variables, fontsize=FS_TICK, rotation=45, ha='right') 
ax_b.set_xlim(-0.5, len(variables) - 0.5) 

ax_b.set_ylabel(r"Rank robustness ($\bar{\rho}$)", fontsize=FS_LABEL)
ax_b.set_title("(b)", fontsize=FS_TITLE, loc='left', pad=10, )
ax_b.set_ylim(x_min_limit, 1.05)
ax_b.set_yticks([0, 0.5, 0.7, 1.0])   # 仅显示 0、0.5、0.7、1.0 四个刻度
ax_b.grid(axis="y", linestyle=":", alpha=0.5)
ax_b.tick_params(axis='y', labelsize=FS_TICK)
ax_b.tick_params(length=0)

# ---------- 右下角：相关性矩阵（两个热图整体构成图 (c)） ----------
gs_mats = gs_main[1, 1].subgridspec(1, 2, wspace=MATRIX_WSPACE)
ax_m1 = fig.add_subplot(gs_mats[0])
ax_m2 = fig.add_subplot(gs_mats[1])

# 选出不确定性最高与最低的变量分别作矩阵
valid_unc_vars = [v for v in variables if not np.isnan(uncertainty_results[v])]
if len(valid_unc_vars) >= 2:
    high_unc_var = max(valid_unc_vars, key=lambda v: uncertainty_results[v])
    low_unc_var = min(valid_unc_vars, key=lambda v: uncertainty_results[v])
else:
    high_unc_var, low_unc_var = None, None

def plot_matrix(ax, var, title, label):
    """绘制单个数据集间 Spearman 相关矩阵热图
    label: 子图标识，仅左侧热图传 "(c)"，右侧传 "" 不绘制
    """
    if var is None:
        ax.axis("off")
        return
    vd = df_sub[df_sub["var"] == var]
    ds_names, mat = compute_rho_matrix(vd)
    n = len(ds_names)
    
    # 热图主体
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    
    # 坐标刻度与标签
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(ds_names, rotation=45, ha="right", fontsize=FS_MATRIX_TICK)
    ax.set_yticklabels(ds_names, fontsize=FS_MATRIX_TICK)
    ax.set_title(title, fontsize=FS_MATRIX_TITLE, pad=10,)
    
    # 【修改】两个热图共用 (c)：仅左侧热图绘制标识，label 为空则跳过
    if label:
        # 若与 y 轴数据集名称重叠，可微调 x 坐标（如 -0.30、-0.35）
        ax.text(-0.25, 1.08, label, transform=ax.transAxes,
                fontsize=FS_TITLE, ha='left', va='bottom')
    
    # 矩阵数值填充（深色底用白字，浅色底用黑字）
    for i in range(n):
        for j in range(n):
            if not np.isnan(mat[i, j]):
                tc = "white" if mat[i, j] > 0.55 else "black"
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=FS_MATRIX_TEXT, color=tc)
    ax.tick_params(length=0)

# 左侧热图带 (c) 标识，右侧热图不标
plot_matrix(ax_m1, high_unc_var, f"{high_unc_var}", "(c)")
plot_matrix(ax_m2, low_unc_var, f"{low_unc_var}", "")

# ---------- 底部图例 ----------
handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=ds_color[ds], markeredgecolor="black", markersize=14, label=ds) for ds in all_ds_union]

fig.legend(handles=handles, 
           loc=LEGEND_LOC,                   
           bbox_to_anchor=LEGEND_BBOX,       
           ncol=LEGEND_NCOL, 
           fontsize=FS_LEGEND, 
           frameon=False,
           handletextpad=0.1,                
           handlelength=1.0,                 
           columnspacing=1.2)                

# ================== 💾 输出保存 ==================
output_path = os.path.join(OUTPUT_DIR, f"Figure_3.png")

plt.savefig(output_path, dpi=DPI, bbox_inches="tight")
plt.close(fig)

print(f"✅ 已保存至: {output_path}")
