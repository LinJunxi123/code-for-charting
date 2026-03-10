import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import LinearSegmentedColormap
import os
from glob import glob
import warnings
import gc  # 垃圾回收模块
import pandas as pd  # 读取Excel
from datetime import datetime
import re  # 解析文件名中的年月
import matplotlib.patches as mpatches  # 绘制矩形框
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter  # 经纬度单位格式化

warnings.filterwarnings('ignore')

# ====================== 核心参数配置（适配你的需求） ======================
root_path = r"D:\ERA5\7yue"  # 水汽通量数据根路径
excel_path = r"C:\Users\Yoghurt\Desktop\paper\水文年\monsoon2025dongying.xlsx"  # 同位素+气象数据路径
pressure_levels = [300, 400, 500, 600, 700, 850, 925, 1000]
g = 9.8
# 地图范围
lon_min, lon_max = 40, 180
lat_min, lat_max = -20, 70
# 内存优化：经纬度降采样（可根据需求调整）
lon_step = 10
lat_step = 8
# 箭头参数
arrow_scale = 1e4
arrow_width = 0.0015
arrow_head_width = 4
arrow_head_length = 6
ref_arrow_value = 200  # 参考箭头代表的数值
# 参考箭头位置（axes坐标系：0-1）
ref_arrow_x = 0.92
ref_arrow_y = -0.1
# 绘图配置（核心修改：适配6列11行布局）
target_events = 61  # 61个降水事件
fig_size = (30, 40)  # 6列11行适配尺寸（宽度加大，高度减小）
dpi = 450
save_name = "水汽通量积分61事件图_6列11行_带降雨量δ18O标注.png"
save_path = os.path.join(root_path, save_name)

# ====================== 矩形框参数 ======================
box_lon1, box_lon2 = 115, 121  # 目标区域经度范围
box_lat1, box_lat2 = 34, 40    # 目标区域纬度范围
box_color = 'blue'             # 矩形框颜色
box_linewidth = 1.5            # 矩形框线宽
box_linestyle = '-'            # 矩形框线型（实线）

# ====================== 自定义颜色映射 ======================
colors = [(1, 0.85, 0.85), (0.9, 0.3, 0.3), (0.7, 0.1, 0.1), (0.5, 0.0, 0.0)]
custom_cmap = LinearSegmentedColormap.from_list('red_gradient', colors, N=100)


# ====================== 调试工具：打印目录文件清单 ======================
def print_directory_files(path):
    """打印指定目录下的所有文件，方便排查命名问题"""
    print(f"\n===== 目录 [{path}] 下的所有文件清单 =====")
    if not os.path.exists(path):
        print(f"错误：目录 {path} 不存在！")
        return []
    files = os.listdir(path)
    if not files:
        print("警告：目录为空！")
        return []
    for idx, file in enumerate(files):
        print(f"  {idx + 1}. {file}")
    print("===========================================\n")
    return files


# ====================== 读取Excel数据（提取61个降水事件） ======================
def load_excel_data(excel_path):
    """
    读取Excel数据，提取日期、降雨量(P)、δ18O，按时间排序返回
    关键优化：处理年月字符串，去除月份前导0（2022.06→2022.6）
    """
    # 读取Excel
    df = pd.read_excel(excel_path)

    # 处理日期列（转为YYYY-MM-DD格式，提取年月用于匹配数据文件）
    df['日期'] = pd.to_datetime(df['日期'], errors='coerce')
    df = df.dropna(subset=['日期'])  # 去除日期为空的行
    df['日期_str'] = df['日期'].dt.strftime('%Y-%m-%d')

    # 关键修改：提取年月并去除月份前导0（2022.06→2022.6）
    df['年'] = df['日期'].dt.year
    df['月'] = df['日期'].dt.month  # 直接取数字（6而不是06）
    df['年月_str'] = df.apply(lambda x: f"{x['年']}.{x['月']}", axis=1)  # 生成2022.6格式

    # 重命名列确保匹配
    df.rename(columns={'P': '降雨量', 'δ18O': 'delta18O'}, inplace=True)

    # 填充缺失值
    df['降雨量'] = df['降雨量'].fillna(0).round(2)
    df['delta18O'] = df['delta18O'].fillna(0).round(2)

    # 按日期排序，取前61个事件（确保是61个降水事件）
    df = df.sort_values('日期').head(target_events)

    # 转为字典列表，方便后续遍历
    event_list = df[['日期_str', '年月_str', '降雨量', 'delta18O']].to_dict('records')

    print(f"Excel数据读取完成，共提取{len(event_list)}个降水事件（按时间排序）")
    for idx, event in enumerate(event_list[:5]):  # 打印前5个验证
        print(
            f"  第{idx + 1}个事件：{event['日期_str']} | 年月：{event['年月_str']} | 降雨量：{event['降雨量']} | δ18O：{event['delta18O']}")

    return event_list


# ====================== 修复：精准匹配水汽通量数据文件 ======================
def match_flux_files(root_path, year_month_str):
    """
    精准匹配q/u/v文件：
    1. 为q/u/v分别生成独立的匹配模式，避免交叉匹配
    2. 优先精准匹配 "年.月 (要素).nc" 格式
    3. 验证文件存在性，确保每个要素对应正确文件
    """
    # 为每个要素生成精准匹配模式
    file_patterns = {
        'q': [
            os.path.join(root_path, f"{year_month_str} (q).nc"),
            os.path.join(root_path, f"{year_month_str} (q)")
        ],
        'u': [
            os.path.join(root_path, f"{year_month_str} (u).nc"),
            os.path.join(root_path, f"{year_month_str} (u)")
        ],
        'v': [
            os.path.join(root_path, f"{year_month_str} (v).nc"),
            os.path.join(root_path, f"{year_month_str} (v)")
        ]
    }

    flux_files = {}
    # 逐个要素匹配
    for var_name, patterns in file_patterns.items():
        found = False
        for pattern in patterns:
            files = glob(pattern)
            if files:
                flux_files[f"{var_name}_path"] = files[0]
                found = True
                break
        if not found:
            raise FileNotFoundError(f"未找到{year_month_str}对应的{var_name}要素文件！")

    # 打印匹配结果（调试）
    print(f"  匹配[{year_month_str}]的文件：")
    print(f"    q文件找到：[{flux_files['q_path']}]")
    print(f"    u文件找到：[{flux_files['u_path']}]")
    print(f"    v文件找到：[{flux_files['v_path']}]")

    return {
        'q_path': flux_files['q_path'],
        'u_path': flux_files['u_path'],
        'v_path': flux_files['v_path'],
        'year_month': year_month_str
    }


# ====================== 新增：验证文件变量并读取 ======================
def read_flux_variable(file_path, var_name):
    """
    读取NetCDF文件中的指定变量，验证变量存在性
    """
    try:
        ds = xr.open_dataset(file_path, chunks={'time': 1})
        # 检查变量是否存在
        if var_name not in ds.variables:
            raise KeyError(f"文件[{file_path}]中未找到变量[{var_name}]")
        return ds
    except Exception as e:
        raise RuntimeError(f"读取文件[{file_path}]的{var_name}变量失败：{e}")


# ====================== 计算单个时间点的水汽通量积分 ======================
def calculate_single_timepoint_flux(flux_files, pressure_levels, lon_step, lat_step, target_date):
    """
    计算指定日期的水汽通量积分（修复变量读取逻辑）
    """
    # 读取各要素文件（验证变量）
    q_ds = read_flux_variable(flux_files['q_path'], 'q')
    u_ds = read_flux_variable(flux_files['u_path'], 'u')
    v_ds = read_flux_variable(flux_files['v_path'], 'v')

    # 统一时间维度名称（ERA5数据可能是time/valid_time）
    time_dim = 'time' if 'time' in q_ds.dims else 'valid_time'

    # 筛选目标日期、压力层、降采样经纬度
    q = q_ds['q'].sel(
        pressure_level=pressure_levels,
        **{time_dim: target_date},
        longitude=slice(None, None, lon_step),
        latitude=slice(None, None, lat_step)
    ).astype(np.float32)

    u = u_ds['u'].sel(
        pressure_level=pressure_levels,
        **{time_dim: target_date},
        longitude=slice(None, None, lon_step),
        latitude=slice(None, None, lat_step)
    ).astype(np.float32)

    v = v_ds['v'].sel(
        pressure_level=pressure_levels,
        **{time_dim: target_date},
        longitude=slice(None, None, lon_step),
        latitude=slice(None, None, lat_step)
    ).astype(np.float32)

    # 关闭数据集释放内存
    q_ds.close()
    u_ds.close()
    v_ds.close()

    # 计算压力层厚度dp
    dp = np.diff(np.array(pressure_levels) * 100).astype(np.float32)
    dp = np.append(dp, dp[-1])  # 补全最后一层
    dp = xr.DataArray(dp, dims=['pressure_level'], coords={'pressure_level': pressure_levels})

    # 计算水汽通量积分
    flux_u = q * u
    flux_v = q * v
    integral_u = (1 / g) * (flux_u * dp).sum(dim='pressure_level')
    integral_v = (1 / g) * (flux_v * dp).sum(dim='pressure_level')
    flux_magnitude = np.sqrt(integral_u ** 2 + integral_v ** 2)

    # 提取经纬度坐标
    lon = integral_u.longitude.values
    lat = integral_u.latitude.values

    # 释放临时变量
    del q, u, v, flux_u, flux_v, dp
    gc.collect()

    return integral_u.values, integral_v.values, flux_magnitude.values, lon, lat


# ====================== 绘制61个子图（6列11行） ======================
def plot_61events_flux(event_list):
    """
    绘制61个降水事件的水汽通量积分图，6列11行布局
    包含：蓝色矩形框、保留°E/°N刻度、仅隐藏轴标题
    核心修复：矩形框添加zorder确保显示在最上层
    """
    # 设置全局字体
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 8
    plt.rcParams['axes.unicode_minus'] = False

    # 创建画布和网格（核心修改：11行6列）
    fig = plt.figure(figsize=fig_size)
    gs = fig.add_gridspec(11, 6, hspace=0.6, wspace=0.25)  # 11行6列匹配61个子图
    cbar_ax = fig.add_axes([0.92, 0.1, 0.02, 0.8])  # 颜色条位置
    contourf = None  # 用于统一颜色条
    quiver_ref = None  # 参考箭头的quiver对象

    # 遍历61个事件绘图
    for i in range(target_events):
        event = event_list[i]
        date_str = event['日期_str']
        year_month_str = event['年月_str']
        P = event['降雨量']
        delta18O = event['delta18O']
        target_date = pd.to_datetime(date_str)

        print(f"绘制第{i + 1}个事件：{date_str} | 年月：{year_month_str}")

        try:
            # 匹配对应的q/u/v文件（精准匹配）
            flux_files = match_flux_files(root_path, year_month_str)

            # 计算水汽通量积分
            u_integral, v_integral, flux_mag, lon, lat = calculate_single_timepoint_flux(
                flux_files, pressure_levels, lon_step, lat_step, target_date
            )

            # 计算子图位置（核心修改：6列11行，行=索引//6，列=索引%6）
            row = i // 6
            col = i % 6
            ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())
            ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

            # ========== 核心修复：绘制蓝色矩形框（添加zorder确保显示） ==========
            rect = mpatches.Rectangle(
                (box_lon1, box_lat1),  # 左下角经纬度
                box_lon2 - box_lon1,    # 矩形宽度（经度范围）
                box_lat2 - box_lat1,    # 矩形高度（纬度范围）
                linewidth=box_linewidth,
                edgecolor=box_color,
                facecolor='none',       # 无填充色
                linestyle=box_linestyle,
                transform=ccrs.PlateCarree(),  # 坐标投影匹配
                zorder=10,  # 关键：设置高zorder，确保矩形框在最上层
                alpha=1.0   # 确保不透明
            )
            ax.add_patch(rect)
            rect.set_antialiased(True)  # 抗锯齿，让线条更清晰

            # 2. 设置经纬度刻度（保留°E/°N，仅隐藏轴标题）
            ax.set_xticks(np.arange(40, 181, 20), crs=ccrs.PlateCarree())  # 经度40°E~180°E，步长20°
            ax.set_yticks(np.arange(-20, 71, 15), crs=ccrs.PlateCarree())  # 纬度20°S~70°N，步长15°
            # 格式化刻度，显示°E/°N
            ax.xaxis.set_major_formatter(LongitudeFormatter())
            ax.yaxis.set_major_formatter(LatitudeFormatter())
            # 调整刻度字体大小，避免重叠
            ax.tick_params(labelsize=7)
            # 仅隐藏轴标题，保留刻度文字
            ax.set_xlabel('')
            ax.set_ylabel('')

            # 3. 添加海岸线
            ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.6, color='black')

            # 4. 绘制填色图（仅第一个子图初始化contourf）
            if i == 0:
                contourf = ax.contourf(lon, lat, flux_mag,
                                       cmap=custom_cmap, levels=100, extend='both',
                                       transform=ccrs.PlateCarree())
            else:
                ax.contourf(lon, lat, flux_mag,
                            cmap=custom_cmap, levels=100, extend='both',
                            transform=ccrs.PlateCarree())

            # 5. 绘制箭头
            quiver_plot = ax.quiver(lon, lat, u_integral, v_integral,
                                    color='black', scale=arrow_scale, width=arrow_width,
                                    headwidth=arrow_head_width, headlength=arrow_head_length,
                                    transform=ccrs.PlateCarree())

            # 保存第一个quiver对象用于参考箭头
            if i == 0:
                quiver_ref = quiver_plot

            # 6. 子图标题（标注日期、降雨量、δ18O）
            title_text = (
                f"{date_str}\n"
                f"P: {P} mm, δ¹⁸O: {delta18O}‰\n"
            )
            ax.set_title(title_text, fontsize=8, fontweight='bold')

            # 释放当前事件数据
            del u_integral, v_integral, flux_mag, lon, lat, quiver_plot
            gc.collect()

        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)[:100]}"  # 缩短错误信息
            print(f"  警告：绘制{date_str}失败 - {error_msg}")
            # 绘制空图并标注错误
            row = i // 6  # 核心修改：适配6列
            col = i % 6   # 核心修改：适配6列
            ax = fig.add_subplot(gs[row, col])
            ax.axis('off')
            ax.text(0.5, 0.5, f"{date_str}\n{error_msg}", ha='center', va='center', fontsize=7, wrap=True)

    # 隐藏剩余的空图（核心修改：6*11=66，剩余5个空图）
    for i in range(target_events, 11 * 6):
        row = i // 6
        col = i % 6
        empty_ax = fig.add_subplot(gs[row, col])
        empty_ax.axis('off')

    # 添加参考箭头（仅第一个子图）
    if quiver_ref is not None:
        qk = ax.quiverkey(
            quiver_ref,
            ref_arrow_x, ref_arrow_y,
            ref_arrow_value,
            f'{ref_arrow_value} kg·m⁻¹·s⁻¹',
            labelpos='S', coordinates='axes',
            fontproperties={'size': 10, 'family': 'Times New Roman', 'weight': 'bold'},
            color='black'
        )

    # 添加颜色条
    if contourf is not None:
        cbar = fig.colorbar(contourf, cax=cbar_ax)
        cbar.set_label('kg·m$^{-1}$·s$^{-1}$', fontsize=12, fontweight='bold')
        cbar.ax.tick_params(labelsize=10)

    # 保存图片（bbox_inches='tight'防止内容被裁剪）
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"\n图片已保存至：{save_path}")


# ====================== 主程序执行 ======================
if __name__ == "__main__":
    try:
        # 第一步：打印目标目录文件清单（调试关键）
        print_directory_files(root_path)

        # 第二步：读取Excel中的61个降水事件
        event_list = load_excel_data(excel_path)

        # 第三步：检查事件数量
        if len(event_list) != target_events:
            print(f"警告：Excel中仅提取到{len(event_list)}个事件，不足{target_events}个！")

        # 第四步：绘制61个子图
        plot_61events_flux(event_list)

        print("\n===== 所有绘图任务执行完成！ =====")

    except Exception as e:
        print(f"\n程序执行出错：{type(e).__name__} - {e}")
        # 打印内存占用（调试用）
        import psutil
        process = psutil.Process(os.getpid())
        print(f"当前内存占用：{process.memory_info().rss / 1024 / 1024:.2f} MB")