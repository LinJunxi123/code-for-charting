import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle  # 矩形框模块
import os
from glob import glob
import warnings
import gc
import pandas as pd

warnings.filterwarnings('ignore')

# ====================== 核心参数配置 ======================
root_path = r"D:\feijifengqishijianERA5"
excel_path = r"C:\Users\Yoghurt\Desktop\paper\水文年\non-monsoon2025dongying.xlsx"
pressure_levels = [300, 400, 500, 600, 700, 850, 925, 1000]
g = 9.8
lon_min, lon_max = 40, 180
lat_min, lat_max = -20, 70
lon_step = 10
lat_step = 8
arrow_scale = 1e4
arrow_width = 0.0015
arrow_head_width = 4
arrow_head_length = 6
ref_arrow_value = 200
ref_arrow_x = 0.92
ref_arrow_y = -0.1
target_events = 31
fig_size = (20, 40)
dpi = 450
save_name = "水汽通量积分31事件图_带降雨量δ18O标注.png"
save_path = os.path.join(root_path, save_name)

# ====================== 自定义颜色映射 ======================
colors = [(1, 0.85, 0.85), (0.9, 0.3, 0.3), (0.7, 0.1, 0.1), (0.5, 0.0, 0.0)]
custom_cmap = LinearSegmentedColormap.from_list('red_gradient', colors, N=100)

# ====================== 读取Excel数据+计算加权δ18O（原功能不变） ======================
def load_excel_data(excel_path):
    df = pd.read_excel(excel_path)
    df['日期'] = pd.to_datetime(df['日期'], errors='coerce').dt.strftime('%Y-%m-%d')
    df = df.dropna(subset=['日期'])
    df.rename(columns={'P': '降雨量', 'δ18O': 'delta18O'}, inplace=True)
    df['降雨量'] = df['降雨量'].fillna(0)
    df['delta18O'] = df['delta18O'].fillna(0)

    date_dict = {}
    for date, group in df.groupby('日期'):
        total_P = group['降雨量'].sum()
        if total_P == 0:
            weighted_delta18O = 0
            avg_P = 0
            avg_delta18O = 0
        else:
            weighted_delta18O = (group['降雨量'] * group['delta18O']).sum() / total_P
            avg_P = total_P
            avg_delta18O = group['delta18O'].mean()

        date_dict[date] = {
            '降雨量': round(avg_P, 2),
            'delta18O': round(avg_delta18O, 2),
            '加权delta18O': round(weighted_delta18O, 2)
        }
    print(f"Excel数据读取完成，共匹配{len(date_dict)}个日期")
    return date_dict

# ====================== 收集时间点信息（原功能不变） ======================
def collect_all_timepoints_info(root_path):
    all_folders = [f for f in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, f))]
    all_folders.sort()
    if not all_folders:
        raise ValueError("根路径下无有效子文件夹！")

    timepoints_info = []
    for folder in all_folders:
        folder_path = os.path.join(root_path, folder)
        q_files = glob(os.path.join(folder_path, r"*\(q\)*.nc")) or glob(os.path.join(folder_path, "*q*.nc"))
        u_files = glob(os.path.join(folder_path, r"*\(u\)*.nc")) or glob(os.path.join(folder_path, "*u*.nc"))
        v_files = glob(os.path.join(folder_path, r"*\(v\)*.nc")) or glob(os.path.join(folder_path, "*v*.nc"))

        if not q_files or not u_files or not v_files:
            print(f"警告：文件夹[{folder}]缺少文件，跳过")
            continue

        q_ds = xr.open_dataset(q_files[0], chunks={'valid_time': 1})
        time_points = q_ds.valid_time.values
        q_ds.close()

        for t in time_points:
            date_str = np.datetime64(t).astype('datetime64[D]').astype(str)
            timepoints_info.append({
                'q_path': q_files[0],
                'u_path': u_files[0],
                'v_path': v_files[0],
                'time': t,
                'date_str': date_str,
                'label': f"{date_str}"
            })

    timepoints_info.sort(key=lambda x: x['time'])
    if len(timepoints_info) < target_events:
        raise ValueError(f"仅收集到{len(timepoints_info)}个时间点，不足{target_events}个！")
    selected_info = timepoints_info[:target_events]
    print(f"已收集并排序{len(selected_info)}个时间点")
    return selected_info

# ====================== 计算水汽通量积分（原功能不变） ======================
def calculate_single_timepoint_flux(info, pressure_levels, lon_step, lat_step):
    q_ds = xr.open_dataset(info['q_path'], chunks={'valid_time': 1})
    u_ds = xr.open_dataset(info['u_path'], chunks={'valid_time': 1})
    v_ds = xr.open_dataset(info['v_path'], chunks={'valid_time': 1})

    q = q_ds['q'].sel(
        pressure_level=pressure_levels,
        valid_time=info['time'],
        longitude=slice(None, None, lon_step),
        latitude=slice(None, None, lat_step)
    ).astype(np.float32)
    u = u_ds['u'].sel(
        pressure_level=pressure_levels,
        valid_time=info['time'],
        longitude=slice(None, None, lon_step),
        latitude=slice(None, None, lat_step)
    ).astype(np.float32)
    v = v_ds['v'].sel(
        pressure_level=pressure_levels,
        valid_time=info['time'],
        longitude=slice(None, None, lon_step),
        latitude=slice(None, None, lat_step)
    ).astype(np.float32)

    q_ds.close()
    u_ds.close()
    v_ds.close()

    dp = np.diff(np.array(pressure_levels)*100).astype(np.float32)
    dp = np.append(dp, dp[-1])
    dp = xr.DataArray(dp, dims=['pressure_level'], coords={'pressure_level': pressure_levels})

    flux_u = q * u
    flux_v = q * v
    integral_u = (1 / g)*(flux_u * dp).sum(dim='pressure_level')
    integral_v = (1 / g)*(flux_v * dp).sum(dim='pressure_level')
    flux_magnitude = np.sqrt(integral_u ** 2 + integral_v ** 2)

    lon = integral_u.longitude.values
    lat = integral_u.latitude.values

    del q, u, v, flux_u, flux_v, dp
    gc.collect()

    return integral_u.values, integral_v.values, flux_magnitude.values, lon, lat

# ====================== 绘图函数（核心修复部分） ======================
def plot_31events_flux(selected_info, date_dict):
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 9
    plt.rcParams['axes.unicode_minus'] = False

    fig = plt.figure(figsize=fig_size)
    gs = fig.add_gridspec(8, 4, hspace=0.5, wspace=0.25)
    cbar_ax = fig.add_axes([0.92, 0.1, 0.02, 0.8])
    contourf = None

    # 矩形框参数（独立定义，便于修改）
    rect_lon_min, rect_lon_max = 115, 121  # 115°E~121°E
    rect_lat_min, rect_lat_max = 34, 40    # 34°N~40°N
    rect_width = rect_lon_max - rect_lon_min  # 6°
    rect_height = rect_lat_max - rect_lat_min # 6°

    for i in range(target_events):
        info = selected_info[i]
        date_str = info['date_str']
        print(f"绘制第{i + 1}个事件：{info['label']}")

        # 匹配Excel数据
        rain_data = date_dict.get(date_str, {'降雨量': 0, 'delta18O': 0, '加权delta18O': 0})
        P, delta18O = rain_data['降雨量'], rain_data['delta18O']

        # 计算积分
        u_integral, v_integral, flux_mag, lon, lat = calculate_single_timepoint_flux(
            info, pressure_levels, lon_step, lat_step
        )

        # 创建子图
        row, col = i // 4, i % 4
        ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())  # 先设置地图范围

        # 1. 绘制经纬度刻度（原功能，保留）
        ax.set_xticks(np.arange(40, 181, 20), crs=ccrs.PlateCarree())
        ax.set_yticks(np.arange(-20, 71, 15), crs=ccrs.PlateCarree())
        ax.set_xticklabels([f'{x}°E' for x in np.arange(40, 181, 20)], fontsize=8)
        ax.set_yticklabels([f'{abs(y)}°S' if y < 0 else f'{y}°N' for y in np.arange(-20, 71, 15)], fontsize=8)
        ax.set_xlabel(''), ax.set_ylabel('')
        ax.tick_params(axis='both', which='major', length=3, width=0.5, labelsize=8)

        # 2. 添加海岸线（原功能，保留）
        ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.8, color='black', zorder=4)

        # 3. 绘制填色图（原功能，保留）
        if i == 0:
            contourf = ax.contourf(lon, lat, flux_mag, cmap=custom_cmap, levels=100, extend='both',
                                   transform=ccrs.PlateCarree(), zorder=2)  # zorder=2：低于矩形框
        else:
            ax.contourf(lon, lat, flux_mag, cmap=custom_cmap, levels=100, extend='both',
                        transform=ccrs.PlateCarree(), zorder=2)  # zorder=2：低于矩形框

        # 4. 绘制箭头（原功能，保留）
        quiver_plot = ax.quiver(lon, lat, u_integral, v_integral, color='black', scale=arrow_scale,
                                width=arrow_width, headwidth=arrow_head_width, headlength=arrow_head_length,
                                transform=ccrs.PlateCarree(), zorder=3)  # zorder=3：低于矩形框

        # ========== 核心修复1：调整矩形框参数+提升图层顺序（zorder=5） ==========
        rect = Rectangle(
            xy=(rect_lon_min, rect_lat_min),  # 左下角坐标（115°E, 34°N）
            width=rect_width,                 # 经度范围6°
            height=rect_height,               # 纬度范围6°
            facecolor='none',                 # 透明填充，仅显示边框
            edgecolor='blue',                 # 蓝色边框（高对比度）
            linewidth=1.5,                      # 线宽3（加粗，避免过细）
            linestyle='solid',                # 实线
            transform=ccrs.PlateCarree(),     # 与地图投影一致
            zorder=5                          # 图层顺序：高于填色图和箭头
        )
        ax.add_patch(rect)  # 添加矩形框到子图

        # 5. 子图标题（原功能，保留）
        title_text = f"{info['label']}\nP: {P} mm, δ¹⁸O: {delta18O}‰"
        ax.set_title(title_text, fontsize=9, fontweight='bold')

        # 6. 参考箭头（原功能，保留）
        if i == 0:
            qk = ax.quiverkey(quiver_plot, ref_arrow_x, ref_arrow_y, ref_arrow_value,
                              f'{ref_arrow_value} kg·m⁻¹·s⁻¹', labelpos='S', coordinates='axes',
                              fontproperties={'size': 10, 'family': 'Times New Roman', 'weight': 'bold'},
                              color='black')

        # 内存释放
        del u_integral, v_integral, flux_mag, lon, lat, quiver_plot
        gc.collect()

    # 隐藏第32个子图
    empty_ax = fig.add_subplot(gs[7, 3])
    empty_ax.axis('off')

    # 添加颜色条
    cbar = fig.colorbar(contourf, cax=cbar_ax)
    cbar.set_label('kg·m$^{-1}$·s$^{-1}$', fontsize=12, fontweight='bold')
    cbar.ax.tick_params(labelsize=10)

    # 保存图片
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')  # 显式设置背景色
    plt.close()
    print(f"\n图片已保存至：{save_path}")

# ====================== 主程序执行 ======================
if __name__ == "__main__":
    try:
        date_dict = load_excel_data(excel_path)
        selected_info = collect_all_timepoints_info(root_path)
        plot_31events_flux(selected_info, date_dict)
        print("\n===== 所有步骤执行完成！ =====")
    except Exception as e:
        print(f"\n程序执行出错：{type(e).__name__} - {e}")
        import psutil
        process = psutil.Process(os.getpid())
        print(f"当前内存占用：{process.memory_info().rss / 1024 / 1024:.2f} MB")