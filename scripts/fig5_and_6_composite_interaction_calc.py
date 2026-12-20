import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import os
from matplotlib.patches import Patch

# =============================================================================
# ⚙️ 全局字体与格式设置 (对整张画布所有文本生效)
# =============================================================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman'] # 强制默认字体为新罗马
plt.rcParams['axes.unicode_minus'] = False       # 正常显示负号，而不是方块

# 强制公式字体为 Times New Roman (确保下标、数学符号等不突兀)
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Times New Roman'
plt.rcParams['mathtext.it'] = 'Times New Roman:italic'
plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'

# =============================================================================
# 📊 控制面板：图1 (综合评价图) 专属参数
# =============================================================================
# 画布整体尺寸：(宽度, 高度)，单位英寸
FIG1_SIZE = (12, 10)
# 网格宽高比例：[左图宽度, 右图宽度] 和 [上图高度, 下图高度]
FIG1_WIDTH_RATIOS = [1, 1]
FIG1_HEIGHT_RATIOS = [1, 1]
# 子图间的留白间距：wspace 左右间距，hspace 上下间距
FIG1_WSPACE = 0.05
FIG1_HSPACE = 0.2
# 画布边缘留白：[左, 右] 和 [上, 下]，数值代表占画布的比例
FIG1_LEFT, FIG1_RIGHT = 0.08, 0.96
FIG1_TOP, FIG1_BOTTOM = 0.95, 0.08

# 字号控制 (图1)
FIG1_FS_TITLE = 20      # 子图标题字号 (如有)
FIG1_FS_LABEL = 18      # 坐标轴标题 (如 CRITIC Weight) 字号
FIG1_FS_TICK = 16       # 坐标轴刻度数字 (如 0.1, 0.2) 字号
FIG1_FS_LEGEND = 16     # 图例文本字号
FIG1_FS_PANEL = 26      # 子图左上角字母 (a), (b), (c) 字号
FIG1_FS_RADAR_TICK = 16 # ⭐️ 雷达图 (b) 中 H 分支数字标签的字号控制
FIG1_RADAR_TOP_N = 1    # ⭐️ 雷达图 (b) 控制参数：1为最好和最差，2为前二和倒数第二的均值，以此类推

# =============================================================================
# 📊 控制面板：图2 (交互验证图) 专属参数
# =============================================================================
# 画布整体尺寸：(宽度, 高度)，单位英寸
FIG2_SIZE = (16, 10)

# ⭐️ 核心控制区：三个子图的绝对坐标 [左边缘, 底边缘, 宽度, 高度]
# 坐标原点 (0,0) 在画布左下角，(1,1) 在右上角。
# 按照要求：第一行放两个柱状图（7:3比例），第二行放三个热力图。
FIG2_POS_A = [0.06, 0.55, 0.56, 0.38]  # 左上：细分7类贡献 (a) 宽度占 60%
FIG2_POS_B = [0.72, 0.55, 0.26, 0.38]  # 右上：大类3类贡献 (b) 宽度占 24%
FIG2_POS_D = [0.08, 0.05, 0.90, 0.35]  # 下方：热力图与色带区 (d) 的总外框，占满整行

# 字号控制 (图2)
FIG2_FS_TITLE = 18      # 热图标题 (MP×CU 等) 字号
FIG2_FS_LABEL = 26      # 坐标轴标签字号
FIG2_FS_TICK = 20       # 坐标轴刻度数字字号
FIG2_FS_ANNOT = 18      # 热图内部数值 (如 0.41) 字号
FIG2_FS_PANEL = 26      # 子图字母 (a), (b)... 字号

# ⭐️ 图2柱状图 Y 轴范围控制 [下限, 上限]
FIG2_A_YLIM = [0, 0.62] # 左上图 (a) 细分7类的 Y 轴范围
FIG2_B_YLIM = [0, 0.9]  # 右上图 (b) 大类3类的 Y 轴范围

# --- 图2 右下角 (d) 区内部的嵌套布局参数 ---
FIG2_HEAT_WSPACE = 0.2                 # ⭐️ 三个热图彼此之间的水平间距 (调大防止标签打架)

# ⭐️ 色带专属绝对参数
# 控制色带与图(d)底部基准线的垂直距离。由于图(d)的底边(d_bottom)抬高，此偏移量用于将其放置在热图下方。
FIG2_CBAR_Y_OFFSET = 0.06              
FIG2_CBAR_WIDTH_RATIO = 0.6            # 色带宽度占 (d) 区域总宽度的比例
FIG2_CBAR_HEIGHT = 0.015               # 色带的厚度

# =============================================================================
# 📂 数据与结果路径设置
# =============================================================================
DATA_DIR = r"D:\Data\VScode\PythonCode"  
SAVE_DIR = r"D:\Data\VScode\PythonCode"
os.makedirs(SAVE_DIR, exist_ok=True)
DPI = 600

# =============================================================================
# 🛠️ 辅助函数：添加子图字母标签 (a), (b) 等
# =============================================================================
def add_panel_label(ax, letter, fs, loc='upper left'):
    # 决定标签的锚点位置
    pos = {'upper left': (0.02, 0.98, 'left', 'top'), 
           'upper right': (0.98, 0.98, 'right', 'top')}[loc]
    x, y, ha, va = pos
    # 在指定的相对坐标位置绘制文本，并添加带透明度的白底背景框，防止遮挡数据
    ax.text(x, y, f'({letter})', transform=ax.transAxes, ha=ha, va=va, fontsize=fs,
            fontweight='bold', color='#1a1a1a', zorder=20,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.78))


# =============================================================================
# 📊 绘图逻辑：图1 (综合评价图)
# =============================================================================
def plot_figure_1():
    # 1. 读取计算好的绘图数据
    df_w = pd.read_csv(os.path.join(DATA_DIR, "1_critic_weights.csv"))
    df_c = pd.read_csv(os.path.join(DATA_DIR, "1_topsis_scores.csv"))
    df_r = pd.read_csv(os.path.join(DATA_DIR, "1_radar_data.csv"))

    # 2. 初始化画布与网格
    fig = plt.figure(figsize=FIG1_SIZE)
    gs = fig.add_gridspec(2, 2, width_ratios=FIG1_WIDTH_RATIOS, height_ratios=FIG1_HEIGHT_RATIOS,
                          wspace=FIG1_WSPACE, hspace=FIG1_HSPACE, left=FIG1_LEFT, right=FIG1_RIGHT,
                          top=FIG1_TOP, bottom=FIG1_BOTTOM)

    # --------------------------------------------------------
    # (a) 左上：CRITIC 权重条图
    # --------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0]) 
    df_w = df_w.sort_values('Weight', ascending=True) # 按权重升序排，最大的在最上面
    sns.barplot(data=df_w, x='Weight', y='Variable', palette='viridis', ax=ax_a, hue='Variable', legend=False)
    ax_a.set_xlabel('CRITIC Weight', fontsize=FIG1_FS_LABEL)
    ax_a.set_ylabel('') # 去掉默认的 y 轴标题，因为变量名已经很清晰
    ax_a.set_xlim(0, df_w['Weight'].max() * 1.15) # X 轴上限留出 15% 的空间，显得不拥挤
    ax_a.tick_params(axis='both', labelsize=FIG1_FS_TICK) 
    add_panel_label(ax_a, 'a', fs=FIG1_FS_PANEL, loc='upper right')

    # --------------------------------------------------------
    # (b) 右上：最好与最差组合的雷达图
    # --------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1], projection='polar') # 极坐标系
    target_vars = df_r['Var'].unique().tolist()
    
    # ⭐️ 根据 TOPSIS 得分排序，提取前 N 名和倒数 N 名的实验名称，并求其在各变量上的均值
    df_c_ranked = df_c.sort_values('Score', ascending=False).reset_index(drop=True)
    
    # ⭐️ 数据完整性安全检查：防止因为旧版 CSV 数据不全导致 KeyError
    available_exps = df_r['Exp'].unique()
    missing_exps = [exp for exp in df_c_ranked['Exp'] if exp not in available_exps]
    
    actual_top_n = FIG1_RADAR_TOP_N
    if missing_exps:
        print("⚠️ 警告：1_radar_data.csv 数据不全（似乎还是旧版只包含Best和Worst的数据）。")
        print("👉 目前将自动回退到只画最好和最差的单一实验。建议重新运行计算脚本导出全量数据。")
        top_n_names = [df_c_ranked['Exp'].iloc[0]]
        bottom_n_names = [df_c_ranked['Exp'].iloc[-1]]
        actual_top_n = 1
    else:
        top_n_names = df_c_ranked['Exp'].iloc[:FIG1_RADAR_TOP_N].tolist()
        bottom_n_names = df_c_ranked['Exp'].iloc[-FIG1_RADAR_TOP_N:].tolist()

    # 将长表数据透视为变量为行、实验为列的宽表，以确保数据对齐
    pivot_r = df_r.pivot_table(index='Var', columns='Exp', values='KGE').reindex(target_vars)
    best_vals_raw = pivot_r[top_n_names].mean(axis=1).values
    worst_vals_raw = pivot_r[bottom_n_names].mean(axis=1).values

    # 数据归一化：由于原始 KGE 可能出现负数，为了雷达图视觉上的美观，将其映射到 0.1 ~ 1.0 之间
    kge_min, kge_max = df_r['KGE'].min(), df_r['KGE'].max()
    best_vals = ((best_vals_raw - kge_min) / (kge_max - kge_min) * 0.9 + 0.1).tolist()
    worst_vals = ((worst_vals_raw - kge_min) / (kge_max - kge_min) * 0.9 + 0.1).tolist()

    # 计算雷达图多边形闭合的角度
    angles = np.linspace(0, 2 * np.pi, len(target_vars), endpoint=False).tolist()
    best_vals += best_vals[:1]; worst_vals += worst_vals[:1]; angles += angles[:1]

    # 根据生效的控制参数生成图例标签
    if actual_top_n == 1:
        label_best = f'{top_n_names[0]}'
        label_worst = f'{bottom_n_names[0]}'
    else:
        label_best = f'Top {actual_top_n} Mean'
        label_worst = f'Bot {actual_top_n} Mean'

    # 绘制最佳与最差方案的折线和填充区
    ax_b.plot(angles, best_vals, color='#1f77b4', linewidth=2, label=label_best)
    ax_b.fill(angles, best_vals, color='#1f77b4', alpha=0.2)
    ax_b.plot(angles, worst_vals, color='#d62728', linewidth=2, label=label_worst)
    ax_b.fill(angles, worst_vals, color='#d62728', alpha=0.2)
    
    ax_b.set_xticks(angles[:-1])
    ax_b.set_xticklabels(target_vars, fontsize=FIG1_FS_TICK)
    # ⭐️ 修改：将外围标签向外推，防止与圆环重叠
    ax_b.tick_params(axis='x', pad=15) 
    
    # ⭐️ 修改：开启径向刻度，并将其放置在合适角度避免与外围变量名打架
    ax_b.set_rlabel_position(np.pi/10) # 设置在大概 18 度的位置
    ax_b.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    
    # ⭐️ 关键修改：清空默认的所有径向刻度文字，防止在 E 等分支上出现数字
    ax_b.set_yticklabels([]) 

    # ⭐️ 新增：仅在 H 分支方向的指定同心圆 (0.6 与 0.8) 上标注刻度
    # 1) 在 target_vars 中动态定位 H 分支的索引
    h_idx = next((i for i, v in enumerate(target_vars) if str(v).upper().startswith('H')), None)
    if h_idx is not None:
        # 2) 用原始角度数组（未做闭合扩展）计算 H 分支对应的极坐标角度
        h_angle = np.linspace(0, 2 * np.pi, len(target_vars), endpoint=False)[h_idx]
        # 3) 对指定的两个同心圆 (r = 0.6 与 r = 0.8) 分别在 H 分支方向上标注刻度
        for r_val in [0.6, 0.8]:
            ax_b.text(h_angle, r_val, f'{r_val:.1f}',
                      ha='center', va='center',
                      fontsize=FIG1_FS_RADAR_TICK, color='gray', zorder=15,
                      bbox=dict(boxstyle='circle,pad=0.15', fc='white', ec='none', alpha=0.85))

    ax_b.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=FIG1_FS_LEGEND) # 图例移到图外
    add_panel_label(ax_b, 'c', fs=FIG1_FS_PANEL, loc='upper left')

    # --------------------------------------------------------
    # (c) 下方全宽：27组 TOPSIS 得分排序柱状图
    # --------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, :]) # 占用第二行整行
    df_c = df_c.sort_values('Score', ascending=False).reset_index(drop=True) # 按得分降序排列
    
    # 使用 red-blue 渐变色，并用 Normalize 映射数值
    cmap = plt.colormaps['coolwarm_r']
    norm = mpl.colors.Normalize(vmin=df_c['Score'].min(), vmax=df_c['Score'].max())
    colors = [cmap(norm(v)) for v in df_c['Score']]
    # 强制将最高分设为深蓝色，最低分设为深红色，其余用渐变，极具视觉冲击力
    colors[0] = '#1f77b4'  
    colors[-1] = '#d62728' 
    
    ax_c.bar(range(len(df_c)), df_c['Score'], color=colors, edgecolor='black', linewidth=0.5)
    ax_c.set_xticks(range(len(df_c)))
    ax_c.set_xticklabels(df_c['Exp'], rotation=45, ha='right', fontsize=FIG1_FS_TICK)
    ax_c.set_ylabel('TOPSIS Score', fontsize=FIG1_FS_LABEL)
    ax_c.set_ylim(0, df_c['Score'].max() * 1.15)
    ax_c.grid(axis='y', linestyle='--', alpha=0.5)
    ax_c.tick_params(axis='both', labelsize=FIG1_FS_TICK)
    
    # ⭐️ 修改：自定义图例，去掉 Other Combinations，只保留最好和最差
    legend_elements = [Patch(facecolor='#1f77b4', label='Best Combination'),
                       Patch(facecolor='#d62728', label='Worst Combination')]
    ax_c.legend(handles=legend_elements, loc='upper right', fontsize=FIG1_FS_LEGEND)
    add_panel_label(ax_c, 'b', fs=FIG1_FS_PANEL, loc='upper left')

    # 保存并清理内存
    plt.savefig(os.path.join(SAVE_DIR, "Figure_5.png"), dpi=DPI, bbox_inches='tight')
    plt.close()


# =============================================================================
# 📊 绘图逻辑：图2 (交互验证图 - 独立布局)
# =============================================================================
def plot_figure_2():
    # 1. 读取数据
    df_contrib = pd.read_csv(os.path.join(DATA_DIR, "2_contributions.csv"))
    df_heat = pd.read_csv(os.path.join(DATA_DIR, "2_heatmaps.csv"))

    fig = plt.figure(figsize=FIG2_SIZE)

    # --------------------------------------------------------
    # (a) 左上：细分 7 类贡献 (使用绝对坐标)
    # --------------------------------------------------------
    ax1 = fig.add_axes(FIG2_POS_A)
    sub_df = df_contrib[df_contrib['Type'] == 'Sub']
    ax1.bar(sub_df['Name'], sub_df['Median'], 
            yerr=[sub_df['Median']-sub_df['Lo'], sub_df['Hi']-sub_df['Median']],
            capsize=4, color=sns.color_palette("muted", len(sub_df)), edgecolor='black')
    ax1.set_ylabel('Contribution', fontsize=FIG2_FS_LABEL)
    
    # 应用顶部配置的 Y 轴范围参数
    ax1.set_ylim(FIG2_A_YLIM[0], FIG2_A_YLIM[1]) 
    
    ax1.tick_params(axis='both', labelsize=FIG2_FS_TICK)
    ax1.tick_params(axis='x', rotation=30) # x轴标签旋转30度防止重叠
    add_panel_label(ax1, 'a', fs=FIG2_FS_PANEL)

    # --------------------------------------------------------
    # (b) 右上：大类 3 类贡献 (使用绝对坐标)
    # --------------------------------------------------------
    ax2 = fig.add_axes(FIG2_POS_B)
    main_df = df_contrib[df_contrib['Type'] == 'Main']
    ax2.bar(main_df['Name'], main_df['Median'],
            yerr=[main_df['Median']-main_df['Lo'], main_df['Hi']-main_df['Median']],
            capsize=4, color=['#4c72b0', '#dd8452', '#55a868'], edgecolor='black', width=0.5)
    ax2.set_ylabel('Contribution', fontsize=FIG2_FS_LABEL)
    
    # 应用顶部配置的 Y 轴范围参数
    ax2.set_ylim(FIG2_B_YLIM[0], FIG2_B_YLIM[1]) 
    
    ax2.tick_params(axis='both', labelsize=FIG2_FS_TICK)
    add_panel_label(ax2, 'b', fs=FIG2_FS_PANEL)

    # --------------------------------------------------------
    # (d) 下方整行：三个热力图 + 独立色带
    # --------------------------------------------------------
    # 提取 (d) 区域的绝对坐标
    d_left, d_bottom, d_width, d_height = FIG2_POS_D
    
    # 在 (d) 的矩形框内生成一个 1行3列 的子网格来放置三个热图
    gs_d_inner = fig.add_gridspec(1, 3, 
                                  left=d_left, right=d_left+d_width, 
                                  bottom=d_bottom, top=d_bottom+d_height,
                                  wspace=FIG2_HEAT_WSPACE) # 控制三个热图的横向间距
    
    matrix_names = ['MP×CU', 'MP×PBL', 'CU×PBL']
    # 强制规定行列顺序，确保和图(a)(b)的物理意义一致
    orders = {
        'MP×CU': (['WSM6', 'Thompson', 'Morrison'], ['GF', 'MSKF', 'KSAS']),
        'MP×PBL': (['WSM6', 'Thompson', 'Morrison'], ['YSU', 'MYNN', 'ACM2']),
        'CU×PBL': (['GF', 'MSKF', 'KSAS'], ['YSU', 'MYNN', 'ACM2'])
    }

    # 获取热图数据的全局最大绝对值，确保三个图的色标 (Colorbar) 统一
    vmax_abs = df_heat['Value'].abs().max()
    vmin, vmax = -vmax_abs, vmax_abs

    for k, name in enumerate(matrix_names):
        ax_sub = fig.add_subplot(gs_d_inner[0, k])
        row_order, col_order = orders[name]
        df_m = df_heat[df_heat['Matrix'] == name]
        # 将长表数据透视成 3x3 矩阵
        M = df_m.pivot(index='Row', columns='Col', values='Value').reindex(index=row_order, columns=col_order).values
        
        sns.heatmap(M, annot=True, fmt='.2f', cmap='RdBu_r', vmin=vmin, vmax=vmax,
                    xticklabels=col_order, yticklabels=row_order,
                    ax=ax_sub, cbar=False, center=0, annot_kws={'size': FIG2_FS_ANNOT},
                    square=True, linewidths=1, linecolor='white')
        ax_sub.set_title(name, fontsize=FIG2_FS_TITLE, fontweight='bold')
        ax_sub.tick_params(axis='both', labelsize=FIG2_FS_TICK-1)
        
        # 将 Y 轴标签斜着放，解决拥挤重叠问题
        plt.setp(ax_sub.get_yticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        plt.setp(ax_sub.get_xticklabels(), rotation=0, ha="center")
        
        ax_sub.set_anchor('N') # 强制顶部对齐，防止正方形格子留白分布不均
        
        # 仅在第一个热图左上角外侧标注 (d)
        if k == 0:
            ax_sub.text(-0.15, 1.05, '(c)', transform=ax_sub.transAxes, 
                        ha='center', va='center', fontsize=FIG2_FS_PANEL,
                        fontweight='bold', color='#1a1a1a', zorder=20)

    # 使用纯粹的绝对坐标来定位色带
    cbar_width = d_width * FIG2_CBAR_WIDTH_RATIO         # 色带宽度
    cbar_left = d_left + (d_width - cbar_width) / 2      # 居中对齐 (d) 区域
    cbar_bottom = d_bottom - FIG2_CBAR_Y_OFFSET          # 结合外置偏移量控制纵向位置
    
    # 生成色带画板
    ax_colorbar = fig.add_axes([cbar_left, cbar_bottom, cbar_width, FIG2_CBAR_HEIGHT])
    sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax_colorbar, orientation='horizontal')
    cbar.set_label('Posterior Predicted TOPSIS Score', fontsize=FIG2_FS_LABEL)
    cbar.ax.tick_params(labelsize=FIG2_FS_TICK-1)

    # 保存并清理内存
    plt.savefig(os.path.join(SAVE_DIR, "Figure_6.png"), dpi=DPI, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    print("读取数据，正在绘制图 1...")
    plot_figure_1()
    print("读取数据，正在绘制图 2...")
    plot_figure_2()
    print(f"✅ 绘图完成！图片已保存至: {SAVE_DIR}")
