import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib as mpl
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# 设置字体为新罗马（Times New Roman），字号可调
plt.rcParams['font.family'] = 'Times New Roman'
# 设置字体大小变量，方便统一修改
title_fontsize = 20
label_fontsize = 20
tick_fontsize = 20
point_size = 50  # 显著性标记点大小，可调整

# 读取δ18O数据
print("读取δ18O数据...")
d18o_path = r"C:\Users\Yoghurt\Desktop\paper\水文年\monsoon2025dongying.xlsx" #change to non-monsoon2025dongying.xlsx
d18o_df = pd.read_excel(d18o_path)

# 确保日期列是datetime类型
d18o_df['日期'] = pd.to_datetime(d18o_df['日期'])
# 确保δ18O数据是数值类型
d18o_df['δ18O'] = pd.to_numeric(d18o_df['δ18O'], errors='coerce')

# 去除缺失值
d18o_df = d18o_df.dropna(subset=['日期', 'δ18O'])

print(f"δ18O数据时间范围: {d18o_df['日期'].min()} 到 {d18o_df['日期'].max()}")
print(f"δ18O数据点数: {len(d18o_df)}")

# 读取OLR数据
print("读取OLR数据...")
olr_path = r"D:\olr\olr.cbo-1deg.day.mean.nc"
olr_ds = xr.open_dataset(olr_path)
print(f"OLR数据变量: {list(olr_ds.variables.keys())}")

# 提取OLR变量
olr_var_name = 'olr'
print(f"使用OLR变量名: {olr_var_name}")

# 提取OLR数据
olr_data = olr_ds[olr_var_name]

# 确保时间维度正确
time_dim = 'time'
print(f"时间维度名: {time_dim}")

# 裁剪OLR数据到所需范围 (20°S-70°N, 40°E-150°E)
olr_lon = olr_data.coords.get('lon', olr_data.coords.get('longitude', None))
if olr_lon is not None:
    # 检查经度范围
    lon_min, lon_max = float(olr_lon.min()), float(olr_lon.max())
    if lon_max > 180:  # 如果经度是0-360
        # 对于40°E-150°E，在0-360系统中是40-150
        olr_data = olr_data.where((olr_lon >= 40) & (olr_lon <= 150), drop=True)
    else:  # 如果经度是-180-180
        # 40°E-150°E在-180-180系统中是40-150
        olr_data = olr_data.where((olr_lon >= 40) & (olr_lon <= 150), drop=True)

olr_lat = olr_data.coords.get('lat', olr_data.coords.get('latitude', None))
if olr_lat is not None:
    olr_data = olr_data.where((olr_lat >= -20) & (olr_lat <= 70), drop=True)

print(f"裁剪后OLR数据形状: {olr_data.shape}")

# 准备存储相关性和显著性结果
print("计算相关性...")

# 获取OLR数据的经纬度网格
lats = olr_data.coords['lat'].values if 'lat' in olr_data.coords else olr_data.coords['latitude'].values
lons = olr_data.coords['lon'].values if 'lon' in olr_data.coords else olr_data.coords['longitude'].values

# 初始化结果数组
correlation_map = np.full((len(lats), len(lons)), np.nan)
pvalue_map = np.full((len(lats), len(lons)), np.nan)

# 对于每个δ18O日期，计算过去7天平均OLR
valid_dates = []

for idx, row in d18o_df.iterrows():
    date = row['日期']
    d18o_value = row['δ18O']

    # 找到OLR数据中对应的日期
    time_diff = np.abs(olr_data[time_dim].values - pd.Timestamp(date).to_datetime64())
    closest_time_idx = np.argmin(time_diff)
    closest_time = olr_data[time_dim].isel({time_dim: closest_time_idx}).values

    # 检查时间差是否在可接受范围内（例如2天内）
    time_delta = np.abs(pd.Timestamp(closest_time) - date).days
    if time_delta > 2:
        print(f"警告: δ18O日期{date}在OLR数据中没有找到接近的日期，时间差{time_delta}天")
        continue

    # 获取过去7天的OLR数据
    target_time = pd.Timestamp(closest_time)

    # 创建时间范围：过去7天（包括当天）
    start_date = target_time - pd.Timedelta(days=6)  # 过去6天+当天=7天
    end_date = target_time

    # 选择时间范围内的OLR数据
    try:
        # 尝试不同可能的时间选择方法
        time_selector = {time_dim: slice(start_date, end_date)}
        olr_subset = olr_data.sel(**time_selector)

        # 如果时间选择失败，尝试基于索引选择
        if olr_subset[time_dim].size == 0:
            time_idx = np.where(olr_data[time_dim].values == closest_time)[0][0]
            start_idx = max(0, time_idx - 6)
            olr_subset = olr_data.isel({time_dim: slice(start_idx, time_idx + 1)})

        # 计算7天平均
        if olr_subset[time_dim].size >= 4:  # 至少需要4天数据以进行合理平均
            olr_7day_mean = olr_subset.mean(dim=time_dim)
            valid_dates.append((date, d18o_value, olr_7day_mean))

    except Exception as e:
        print(f"处理日期{date}时出错: {e}")
        continue

print(f"成功处理{len(valid_dates)}个有效日期")

if len(valid_dates) < 10:
    print("警告: 有效日期太少，相关性分析可能不可靠")

# 为每个网格点计算相关性
d18o_series = np.array([item[1] for item in valid_dates])

for i, lat in enumerate(lats):
    for j, lon in enumerate(lons):
        # 提取该网格点的时间序列
        olr_series = []
        for date, d18o_value, olr_mean in valid_dates:
            # 获取该网格点的OLR值
            try:
                # 尝试不同的索引方法
                olr_val = olr_mean.sel(lat=lat, lon=lon).values
                if np.isnan(olr_val):
                    # 如果直接选择失败，尝试最近邻
                    olr_val = olr_mean.interp(lat=lat, lon=lon, method='nearest').values
            except:
                try:
                    olr_val = olr_mean.sel(latitude=lat, longitude=lon).values
                    if np.isnan(olr_val):
                        olr_val = olr_mean.interp(latitude=lat, longitude=lon, method='nearest').values
                except:
                    olr_val = np.nan

            olr_series.append(olr_val)

        olr_series = np.array(olr_series)

        # 移除缺失值
        mask = ~np.isnan(olr_series) & ~np.isnan(d18o_series)
        if np.sum(mask) >= 10:  # 至少需要10个有效点
            valid_d18o = d18o_series[mask]
            valid_olr = olr_series[mask]

            # 计算Pearson相关系数
            r, p = stats.pearsonr(valid_d18o, valid_olr)
            correlation_map[i, j] = r
            pvalue_map[i, j] = p
        else:
            correlation_map[i, j] = np.nan
            pvalue_map[i, j] = np.nan

print("相关性计算完成")

# 打印相关性范围
min_r = np.nanmin(correlation_map)
max_r = np.nanmax(correlation_map)
print(f"相关性范围: [{min_r:.3f}, {max_r:.3f}]")

# 创建绘图
print("创建绘图...")

# 设置颜色映射：从深蓝到深红，优化过的颜色
# 根据您的数据范围，我们使用-0.8到0.8，每0.2一个区间，共8个区间
# 定义8个颜色，从深蓝到深红
colors = [
    '#2166ac',  # 深蓝
    '#4393c3',  # 蓝
    '#92c5de',  # 浅蓝
    '#d1e5f0',  # 非常浅的蓝
    '#f7f7f7',  # 接近白色
    '#fddbc7',  # 非常浅的红
    '#f4a582',  # 浅红
    '#d6604d',  # 红
    # 注意：这里应该是8个颜色，但为了9个边界，实际上需要8个区间，9个边界
]

# 根据数据范围设置边界
# 使用固定范围: -0.8 到 0.8
vmin, vmax = -0.8, 0.8
print(f"使用固定范围: {vmin} 到 {vmax}")

# 每0.2一个边界
step = 0.2
bounds = np.arange(vmin, vmax + step / 2, step)  # 创建边界数组
print(f"边界: {bounds}")
print(f"边界数量: {len(bounds)}, 区间数量: {len(bounds) - 1}")

# 创建颜色映射 - 使用RdBu_r（红色到蓝色，反转）颜色映射
# 创建9个颜色（对应8个区间+1个扩展）
cmap = plt.cm.get_cmap('RdBu_r', len(bounds) - 1)

# 创建标准化 - 使用BoundaryNorm
norm = mpl.colors.BoundaryNorm(bounds, cmap.N)

# 创建图形和地图投影
fig = plt.figure(figsize=(12, 8))
ax = plt.axes(projection=ccrs.PlateCarree())

# 设置地图范围 (20°S-70°N, 40°E-150°E)
ax.set_extent([40, 150, -20, 70], crs=ccrs.PlateCarree())

# 添加海岸线
ax.add_feature(cfeature.COASTLINE, linewidth=1.0, edgecolor='black')

# 绘制相关性 - 注意：不再指定vmin和vmax，因为已经在norm中定义了
im = ax.pcolormesh(lons, lats, correlation_map,
                   cmap=cmap, norm=norm,
                   transform=ccrs.PlateCarree(),
                   shading='auto')

# 添加显著性标记点 (p < 0.05)
sig_lons, sig_lats = [], []
for i in range(len(lats)):
    for j in range(len(lons)):
        if not np.isnan(pvalue_map[i, j]) and pvalue_map[i, j] < 0.05:
            sig_lats.append(lats[i])
            sig_lons.append(lons[j])

if len(sig_lons) > 0:
    ax.scatter(sig_lons, sig_lats, color='black', s=point_size,  # s控制点大小
               transform=ccrs.PlateCarree(), marker='.',
               edgecolors='none', alpha=0.7)

# 添加研究区域黑色方框 (34°N-40°N, 115°E-121°E)
study_box_lon = [115, 121, 121, 115, 115]
study_box_lat = [34, 34, 40, 40, 34]
ax.plot(study_box_lon, study_box_lat, color='black', linewidth=2,
        transform=ccrs.PlateCarree())

# 添加经纬度网格线
gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
gl.top_labels = False
gl.right_labels = False
gl.xformatter = LongitudeFormatter()
gl.yformatter = LatitudeFormatter()
gl.xlabel_style = {'size': tick_fontsize}
gl.ylabel_style = {'size': tick_fontsize}

# 添加颜色条
cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.05, aspect=30)
cbar.set_label('Correlation Coefficient (r)', fontsize=label_fontsize)
cbar.ax.tick_params(labelsize=tick_fontsize)

# 设置标题
plt.title('Correlation between δ¹⁸O and 7-day Mean OLR',
          fontsize=title_fontsize, pad=20)



# 调整布局
plt.tight_layout()

# 显示图形
plt.show()

# 保存图形
output_path = 'correlation_with_2022_06.png'
fig.savefig(output_path, dpi=600, bbox_inches='tight')
print(f"图形已保存到: {output_path}")

# 打印一些统计信息
print(f"\n统计信息:")
print(f"相关性范围: [{min_r:.3f}, {max_r:.3f}]")
print(f"有效网格点比例: {np.sum(~np.isnan(correlation_map)) / correlation_map.size * 100:.1f}%")
print(f"显著网格点比例: {len(sig_lons) / np.sum(~np.isnan(correlation_map)) * 100:.1f}%")

# 关闭数据文件
olr_ds.close()