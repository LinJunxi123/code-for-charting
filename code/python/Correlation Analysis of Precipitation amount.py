import pandas as pd
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.stats import pearsonr
import matplotlib.patches as mpatches
import os
import warnings
from glob import glob

warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = 'Times New Roman'

# ===================== 核心参数配置 =====================
precip_dir = r"D:\precipitation"
d18o_path = r"C:\Users\Yoghurt\Desktop\paper\水文年\monsoon2025dongying.xlsx" #change to non-monsoon2025dongying.xlsx
window_days = 7
sig_level = 0.05
output_dir = r"C:\Users\Yoghurt\Desktop\paper\水文年"

title_fontsize = 14
label_fontsize = 16
tick_fontsize = 16
cbar_fontsize = 16
legend_fontsize = 10
dot_size = 7
site_marker_size = 15

chunk_size = {'time': 30, 'lat': 90, 'lon': 180}

# ===================== 读取δ18O数据 =====================
print("检查文件...")
if not os.path.exists(d18o_path):
    print(f"错误: δ18O Excel文件不存在 - {d18o_path}")
    exit(1)
if not os.path.exists(precip_dir):
    print(f"错误: 降雨量目录不存在 - {precip_dir}")
    exit(1)

precip_files = sorted(glob(os.path.join(precip_dir, "precip.*.nc")))
if not precip_files:
    print(f"错误: 在{precip_dir}未找到precip.年份.nc格式的文件")
    exit(1)
print(f"找到{len(precip_files)}个降雨量文件")

# 读取同位素数据
try:
    d18o_df = pd.read_excel(d18o_path)
    print(f"Excel列名: {list(d18o_df.columns)}")

    # 自动识别日期列和δ18O列
    date_col = next((c for c in ['日期', 'Date', 'date', 'TIME', 'Time', 'time'] if c in d18o_df.columns), None)
    d18o_col = next((c for c in ['δ18O', 'd18O', 'd18o', 'delta18O', 'Delta18O', 'isotope'] if c in d18o_df.columns), None)
    if date_col is None or d18o_col is None:
        print("错误: 未找到日期列或δ18O列")
        exit(1)

    print(f"日期列: {date_col}, δ18O列: {d18o_col}")
    d18o_df[date_col] = pd.to_datetime(d18o_df[date_col], errors='coerce')
    d18o_df = d18o_df.dropna(subset=[date_col, d18o_col])
    print(f"δ18O数据点数: {len(d18o_df)}")
    d18o_min = d18o_df[date_col].min()
    d18o_max = d18o_df[date_col].max()
    print(f"δ18O时间范围: {d18o_min} 到 {d18o_max}")

    # 需要降雨量的完整时间范围（包含前window_days-1天）
    precip_needed_start = d18o_min - pd.Timedelta(days=window_days - 1)
    precip_needed_end   = d18o_max
    print(f"所需降雨量时间范围: {precip_needed_start.date()} 到 {precip_needed_end.date()}")

except Exception as e:
    print(f"读取Excel出错: {e}")
    exit(1)

# ===================== 合并所有相关年份的降水数据 =====================
print("\n合并降水文件并计算7天滚动累积...")

# 1. 筛选出与所需时间范围有重叠的文件
selected_files = []
for f in precip_files:
    # 简单通过文件名猜测年份（更严谨应打开文件检查）
    # 也可直接全部合并，open_mfdataset会自动处理不重叠的时间
    selected_files.append(f)  # 全部加入，由后续时间切片控制

# 2. 使用open_mfdataset一次性合并所有文件，自动按时间排序
#    chunks参数进行分块，parallel开启并行读取
ds_all = xr.open_mfdataset(
    selected_files,
    combine='by_coords',       # 根据坐标自动合并
    parallel=True,
    chunks=chunk_size,         # 分块读取，降低内存
    data_vars='minimal',
    coords='minimal',
    compat='override'
)

# 3. 确保时间坐标为datetime类型
if 'time' in ds_all.dims:
    ds_all['time'] = pd.to_datetime(ds_all.time.values)

# 4. 自动识别降水变量名
precip_var = None
for name in ['precip', 'precipitation', 'PRECIP', 'prec', 'rain', 'RAIN']:
    if name in ds_all.variables:
        precip_var = name
        break
if precip_var is None:
    for var, da in ds_all.data_vars.items():
        if len(da.dims) >= 3:
            precip_var = var
            break
if precip_var is None:
    print("错误: 未找到降水变量")
    exit(1)
print(f"降水变量名: {precip_var}")

# 5. 仅保留所需时间范围的数据，减少后续计算量
ds = ds_all[[precip_var]].sel(time=slice(precip_needed_start, precip_needed_end))
print(f"合并后时间范围: {ds.time.min().values} 到 {ds.time.max().values}")
print(f"数据形状: {ds[precip_var].shape}")

# 6. 计算7天滚动累积降水（延迟计算）
precip_7d_rolling = ds[precip_var].rolling(
    time=window_days,
    min_periods=window_days   # 要求窗口内全部非NaN才输出有效值
).sum()

# 7. 提取经纬度网格
lon_grid = ds.lon.values
lat_grid = ds.lat.values

# ===================== 提取每个δ18O日期的7天累积降水 =====================
d18o_dates = d18o_df[date_col].values
d18o_values = d18o_df[d18o_col].values

# 初始化存储数组
precip_7d_accum = np.full((len(d18o_dates), len(lat_grid), len(lon_grid)), np.nan)

print("\n提取对应日期的7天累积降水...")
for idx, target_date in enumerate(d18o_dates):
    try:
        # 精确时间索引（不使用method='nearest'）
        accum = precip_7d_rolling.sel(time=target_date)
        precip_7d_accum[idx, :, :] = accum.values
    except KeyError:
        # 如果目标日期不在降水数据时间范围内，保留NaN
        continue

# ===================== 数据过滤与相关性计算 =====================
print("\n=== 数据统计 ===")
valid_samples = ~np.all(np.isnan(precip_7d_accum), axis=(1,2))
lost_indices = np.where(~valid_samples)[0]
print(f"原始δ18O点数: {len(d18o_dates)}")
print(f"有效累积降水点数: {np.sum(valid_samples)}")
if len(lost_indices) > 0:
    lost_dates = [d18o_dates[i] for i in lost_indices]
    print(f"缺失7天累积降水的日期: {[d.strftime('%Y-%m-%d') for d in lost_dates]}")
    # 这些日期将不会被纳入相关性分析（降水数据确实缺失）
else:
    print("所有δ18O日期均有对应的7天累积降水数据！")

# 仅保留有效样本
precip_7d_accum = precip_7d_accum[valid_samples]
d18o_values = d18o_values[valid_samples]
d18o_dates = d18o_dates[valid_samples]

if len(d18o_values) < 10:
    print(f"错误: 有效样本不足 (n={len(d18o_values)})")
    exit(1)

print(f"最终用于相关分析的样本量: {len(d18o_values)}")

# ===================== 逐格点相关性计算 =====================
print("\n计算空间相关系数...")
corr_matrix = np.full((len(lat_grid), len(lon_grid)), np.nan)
p_matrix    = np.full((len(lat_grid), len(lon_grid)), np.nan)

total_points = len(lat_grid) * len(lon_grid)
processed = 0
for i in range(len(lat_grid)):
    for j in range(len(lon_grid)):
        processed += 1
        if processed % max(1, int(total_points * 0.1)) == 0:
            print(f"  进度: {processed / total_points * 100:.1f}%")

        series = precip_7d_accum[:, i, j]
        mask = ~np.isnan(series) & ~np.isnan(d18o_values)
        if mask.sum() >= 10:
            try:
                r, p = pearsonr(d18o_values[mask], series[mask])
                corr_matrix[i, j] = r
                p_matrix[i, j] = p
            except:
                pass

print(f"有效格点数: {np.sum(~np.isnan(corr_matrix))}")

# ===================== 绘图 =====================
print("\n绘图...")
fig = plt.figure(figsize=(12, 8))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_extent([40, 150, -15, 75], crs=ccrs.PlateCarree())

ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
ax.add_feature(cfeature.LAND, color='lightgray', alpha=0.3)
ax.add_feature(cfeature.OCEAN, color='white', alpha=0.3)

gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {'size': tick_fontsize}
gl.ylabel_style = {'size': tick_fontsize}

bounds = np.arange(-1.0, 1.01, 0.2)
cmap = plt.cm.RdBu_r
im = ax.contourf(lon_grid, lat_grid, corr_matrix, levels=bounds, cmap=cmap,
                 extend='neither', transform=ccrs.PlateCarree())

# 显著性打点
sig_lons, sig_lats = [], []
for i in range(len(lat_grid)):
    for j in range(len(lon_grid)):
        if not np.isnan(p_matrix[i, j]) and p_matrix[i, j] < sig_level:
            sig_lons.append(lon_grid[j])
            sig_lats.append(lat_grid[i])
if sig_lons:
    ax.scatter(sig_lons, sig_lats, color='black', s=dot_size, marker='.',
               transform=ccrs.PlateCarree(), zorder=5)

# 示例区域框
rect = mpatches.Rectangle((115, 34), 6, 6, linewidth=2, edgecolor='black',
                          facecolor='none', transform=ccrs.PlateCarree())
ax.add_patch(rect)

cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.05, shrink=0.8)
cbar.set_label('Correlation Coefficient (r)', fontsize=cbar_fontsize)
cbar.ax.tick_params(labelsize=tick_fontsize)

start = pd.to_datetime(d18o_dates).min().date()
end   = pd.to_datetime(d18o_dates).max().date()
ax.set_title(f'Correlation between δ¹⁸O and {window_days}-Day Precip Sum\n{start} to {end} (n={len(d18o_dates)})',
             fontsize=title_fontsize, pad=20)
ax.set_xlabel('Longitude (°E)', fontsize=label_fontsize, labelpad=10)
ax.set_ylabel('Latitude (°N)', fontsize=label_fontsize, labelpad=10)

plt.tight_layout()
os.makedirs(output_dir, exist_ok=True)
out_path = os.path.join(output_dir, "d18o_precip_7d_correlation_fixed.png")
plt.savefig(out_path, dpi=300, bbox_inches='tight')
print(f"图像保存至: {out_path}")

# ===================== 统计输出 =====================
print("\n=== 统计汇总 ===")
print(f"δ18O样本数: {len(d18o_values)}")
print(f"有效格点数: {np.sum(~np.isnan(corr_matrix))}")
print(f"显著格点数 (p<{sig_level}): {len(sig_lons)}")
if np.sum(~np.isnan(corr_matrix)) > 0:
    print(f"平均r: {np.nanmean(corr_matrix):.4f}")
    print(f"最大r: {np.nanmax(corr_matrix):.4f}")
    print(f"最小r: {np.nanmin(corr_matrix):.4f}")

plt.show()
print("分析完成！")