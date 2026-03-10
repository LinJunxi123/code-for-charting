import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import numpy as np
from matplotlib.patches import Rectangle
import matplotlib.colors as mcolors

# 设置新罗马字体
plt.rcParams['font.family'] = 'Times New Roman'

# 读取NetCDF文件
file_path = r"D:\olr\olr_monthly_202205-202504.nc"
ds = xr.open_dataset(file_path)

# 提取OLR数据
olr_data = ds['olr']

# 选择扩大后的中国区域范围
lat_range = [60, 0]  # 0-60°N
lon_range = [70, 150]  # 70-150°E

# 要添加方框的区域范围
box_lat_range = [40, 34]  # 34-40°N
box_lon_range = [115, 121]  # 115-121°E

# 选择区域数据
olr_region = olr_data.sel(lat=slice(lat_range[0], lat_range[1]),
                          lon=slice(lon_range[0], lon_range[1]))

print(f"选择区域后的数据形状: {olr_region.shape}")

# 创建图形和子图
fig = plt.figure(figsize=(12, 25))
nrows = 9
ncols = 4

# 设置子图之间的间距
plt.subplots_adjust(wspace=0.05, hspace=-0.5,
                    left=0.06, right=0.92, bottom=0.04, top=0.96)

# 找到所有数据的最大最小值用于创建颜色分层
try:
    vmin = float(olr_region.min())
    vmax = float(olr_region.max())
    print(f"数据范围: {vmin} 到 {vmax}")

    # 创建10W/m²间隔的级别
    # 将vmin向下取整到最近的10的倍数
    vmin_adj = np.floor(vmin / 10) * 10
    # 将vmax向上取整到最近的10的倍数
    vmax_adj = np.ceil(vmax / 10) * 10

    # 创建级别数组，每10W/m²一个级别
    levels = np.arange(vmin_adj, vmax_adj + 10, 10)
    print(f"颜色分级级别: {levels}")

    # 确保levels至少包含vmin和vmax
    if vmin < levels[0]:
        levels = np.insert(levels, 0, vmin)
    if vmax > levels[-1]:
        levels = np.append(levels, vmax)

except Exception as e:
    print(f"计算数据范围错误: {e}")
    # 使用估计范围
    vmin_adj = 100
    vmax_adj = 300
    levels = np.arange(100, 310, 10)
    print(f"使用估计范围: {vmin_adj} 到 {vmax_adj}")

# 创建更美观的颜色映射：深蓝色 -> 蓝色 -> 青绿色 -> 淡黄色 -> 橙色 -> 红色
# 方案1：海洋到陆地的渐变配色（更自然）
colors = [
    '#00429d',  # 深蓝色 - 代表最低值
    '#2a57a4',  # 中深蓝
    '#4771b2',  # 蓝色
    '#6693c1',  # 淡蓝色
    '#8ab6d1',  # 青蓝色
    '#b1d9e2',  # 浅青色
    '#d9f0f3',  # 淡青色
    '#ffffe0',  # 淡黄色
    '#ffe0a3',  # 浅橙色
    '#ffc285',  # 橙色
    '#ffa367',  # 橙红色
    '#ff824a',  # 红橙色
    '#ff5c2e',  # 红色
    '#e32f13',  # 深红色
    '#c40000',  # 暗红色 - 代表最高值
]

# 方案2：更鲜艳的配色方案
# colors = [
#     '#001f7e',  # 深蓝
#     '#0038a8',  # 蓝色
#     '#2a52be',  # 中蓝
#     '#4d7fd3',  # 淡蓝
#     '#74a9e9',  # 浅蓝
#     '#9bc8f4',  # 天蓝
#     '#c2e3ff',  # 冰蓝
#     '#ffffcc',  # 淡黄
#     '#ffe699',  # 浅黄
#     '#ffcc66',  # 黄色
#     '#ffb133',  # 橙黄
#     '#ff9500',  # 橙色
#     '#ff6f00',  # 橙红
#     '#ff4500',  # 红色
#     '#d73027',  # 深红
# ]

# 方案3：经典的红蓝对比配色（更常见于科学绘图）
# colors = [
#     '#2166ac',  # 深蓝色
#     '#4393c3',  # 蓝色
#     '#92c5de',  # 浅蓝色
#     '#d1e5f0',  # 淡蓝色
#     '#f7f7f7',  # 淡灰色（接近白色）
#     '#fddbc7',  # 淡橙色
#     '#f4a582',  # 浅橙色
#     '#d6604d',  # 橙色
#     '#b2182b',  # 红色
# ]

# 根据级别数量调整颜色映射
if len(levels) <= len(colors):
    # 如果级别数小于等于颜色数，直接截取需要的颜色
    cmap = mcolors.ListedColormap(colors[:len(levels) - 1])
else:
    # 如果级别数更多，使用线性插值
    cmap = mcolors.LinearSegmentedColormap.from_list('custom_cmap', colors, N=len(levels) - 1)

# 循环绘制每个月的子图
for i in range(min(nrows * ncols, len(olr_region.time))):
    ax = fig.add_subplot(nrows, ncols, i + 1, projection=ccrs.PlateCarree())

    # 提取单月数据
    monthly_data = olr_region.isel(time=i)

    # 使用contourf绘制OLR数据，每10W/m²一个颜色
    im = ax.contourf(monthly_data.lon, monthly_data.lat, monthly_data,
                     levels=levels, cmap=cmap, extend='both',
                     transform=ccrs.PlateCarree())
    # 在OLR值为240的地方添加等值线
    contour_line = ax.contour(monthly_data.lon, monthly_data.lat, monthly_data,
                              levels=[240], colors='#e32f13', linewidths=0.5,
                              transform=ccrs.PlateCarree())

    # 添加地理特征 - 只保留海岸线
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)

    # 添加陆地特征，使地图更清晰
    ax.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.1)
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.1)

    # 设置地图范围到扩大后的区域
    ax.set_extent([lon_range[0], lon_range[1], lat_range[1], lat_range[0]],
                  crs=ccrs.PlateCarree())

    # 添加34-40°N, 115-121°E区域的黑色方框
    rect = Rectangle((box_lon_range[0], box_lat_range[1]),
                     box_lon_range[1] - box_lon_range[0],  # 宽度
                     box_lat_range[0] - box_lat_range[1],  # 高度
                     linewidth=1, edgecolor='black', facecolor='none',
                     transform=ccrs.PlateCarree())
    ax.add_patch(rect)

    # 调整坐标刻度显示
    # 只在最左侧和最下方的子图显示坐标刻度
    if i % ncols == 0:  # 最左侧列
        ax.set_yticks(np.arange(0, 61, 15), crs=ccrs.PlateCarree())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.yaxis.set_tick_params(pad=2)
        ax.yaxis.set_tick_params(labelsize=18)
    else:
        ax.set_yticks([])

    if i >= (nrows - 1) * ncols:  # 最下方行
        # 横坐标每30°显示一次：70°E, 100°E, 130°E
        ax.set_xticks([80, 110, 140], crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.xaxis.set_tick_params(pad=2)
        ax.xaxis.set_tick_params(labelsize=18)
    else:
        ax.set_xticks([])

    # 获取时间信息
    year = monthly_data.time.dt.year.item()
    month = monthly_data.time.dt.month.item()

    # 月份名称映射
    month_names = {
        1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
        7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'
    }

    # 添加标题（年份和月份） - 使用缩写节省空间
    ax.set_title(f'{month_names[month]} {year}', fontsize=20, fontfamily='Times New Roman', pad=1)

# 添加统一的垂直颜色条到右侧
cbar_ax = fig.add_axes([1, 0.15, 0.03, 0.7])  # 右侧垂直颜色条

# 创建颜色条，显示每个级别的边界
cbar = plt.colorbar(im, cax=cbar_ax, orientation='vertical',
                    ticks=levels, boundaries=levels)

# 设置颜色条标签和刻度
cbar.set_label('OLR (W/m$^{2}$)', fontsize=20, fontfamily='Times New Roman', labelpad=10)
cbar.ax.tick_params(labelsize=18)

# 优化颜色条标签显示：每2-3个级别显示一个标签，避免过于拥挤
if len(levels) > 15:
    # 如果级别很多，每3个显示一个
    tick_indices = range(0, len(levels), 3)
elif len(levels) > 10:
    # 如果级别较多，每2个显示一个
    tick_indices = range(0, len(levels), 2)
else:
    # 如果级别少，全部显示
    tick_indices = range(len(levels))

tick_labels = [f'{int(levels[i])}' for i in tick_indices]
cbar.set_ticks([levels[i] for i in tick_indices])
cbar.set_ticklabels(tick_labels)

# ... 前面的代码保持不变 ...

# 添加统一的垂直颜色条到右侧
cbar_ax = fig.add_axes([1, 0.15, 0.03, 0.7])  # 右侧垂直颜色条

# 创建颜色条，显示每个级别的边界
cbar = plt.colorbar(im, cax=cbar_ax, orientation='vertical',
                    ticks=levels, boundaries=levels)

# 设置颜色条标签和刻度
cbar.set_label('OLR (W/m$^{2}$)', fontsize=20, fontfamily='Times New Roman', labelpad=10)
cbar.ax.tick_params(labelsize=18)

# 优化颜色条标签显示：每2-3个级别显示一个标签，避免过于拥挤
if len(levels) > 15:
    # 如果级别很多，每3个显示一个
    tick_indices = range(0, len(levels), 3)
elif len(levels) > 10:
    # 如果级别较多，每2个显示一个
    tick_indices = range(0, len(levels), 2)
else:
    # 如果级别少，全部显示
    tick_indices = range(len(levels))

tick_labels = [f'{int(levels[i])}' for i in tick_indices]
cbar.set_ticks([levels[i] for i in tick_indices])
cbar.set_ticklabels(tick_labels)

# ============ 修改保存部分 ============

# 在显示之前保存图像
save_path = r"D:\olr\olr_monthly_plot.png"
plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=1)
print(f"图像已保存到: {save_path}")

# 显示图形（可选）
plt.show()

# 关闭数据集
ds.close()

# 关闭数据集
ds.close()