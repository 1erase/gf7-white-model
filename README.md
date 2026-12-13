# gf7-white-model（高分七号提取白膜）

从高分七号立体像对生产的 DSM 中提取建筑白膜（LOD1：平面轮廓 + 高度，
无纹理），输出 GeoJSON 轮廓、OBJ/DXF 白模和逐栋报表。零依赖，Python ≥ 3.10。

## 它在流程中的位置

```
高分七号立体像对
  -> 专业摄影测量软件：RPC 定向、核线重采样、密集匹配、DSM/DTM 生产、真正射纠正
  -> GIS 软件：DSM/DTM 重采样到同一范围与分辨率，导出 ASCII grid (.asc)
  -> 本工具：nDSM = DSM - DTM -> 高度阈值 -> 连通域 -> 轮廓追踪 -> 高度估计 -> 白模拉伸
  -> QGIS / CAD 中叠加正射影像人工质检、修轮廓
```

本工具不做原始影像的立体匹配，也不做深度学习建筑分割；它把 DSM 之后的
提取、量测、建模这段做成可复现、可检查的命令行流程。树木、塔吊、临时构筑物
等高出地面的非建筑物会被阈值一起提出来，需要用 `--exclude-mask`（如 NDVI
植被掩膜）或人工质检剔除，报表里的 `confidence` 只是启发式提示，不是精度保证。

## 安装

```bash
uv tool install .
# 或免安装直接跑
PYTHONPATH=src python3 -m gf7_white_model.cli --help
```

## 快速开始（合成数据演示）

```bash
just demo
# 等价于：
python3 examples/make_synthetic.py out
gf7white inspect --dsm out/dsm.asc --dtm out/dtm.asc
gf7white extract --dsm out/dsm.asc --dtm out/dtm.asc \
  --out-geojson out/buildings.geojson \
  --out-model out/white_model.obj \
  --out-csv out/report.csv
```

合成场景含一栋 33m 塔楼、一栋 15m 的 L 形建筑、一栋 8m 仓库和几棵树，
提取结果应为 3 栋建筑，树冠被最小面积过滤。

## 真实数据用法

```bash
# DSM/DTM 必须是投影坐标系（米）、同一范围同一分辨率的 ASCII grid
gf7white extract --dsm gf7_dsm.asc --dtm gf7_dtm.asc \
  --min-height 2.5 --min-area 50 \
  --exclude-mask vegetation_mask.asc \
  --out-geojson buildings.geojson --out-model white_model.dxf --out-csv report.csv
```

常用参数：

- `--min-height` nDSM 阈值（米），默认 2.5；低矮建筑多可降到 2，噪声大可升到 3+
- `--min-area` 最小建筑平面面积（m²），默认 30，用于滤树冠和噪声斑块
- `--height-percentile` 屋面高度取分位数，默认 90，抗边缘低像素和屋顶杂物
- `--regularize-fill 0.85` 填充率高的轮廓用外接矩形替代，适合规则厂房
- `--simplify 1.0` 轮廓抽稀容差（米），减少锯齿节点
- `--base-mode ground` 白模底面放在地面高程；默认 `zero` 放在 0 高程便于 CAD 拼合
- 没有 DTM 时可省略 `--dtm`，工具用 DSM 低分位数估地面（平坦地区可用，起伏大不准）

## 已有轮廓时直接拉伸

轮廓来自人工勾绘、分割模型或 OSM，高度在属性里（`height_m`/`height`/`floors`）：

```bash
gf7white extrude footprints.geojson -o white_model.obj
```

经纬度坐标会自动换算为本地米制坐标（小范围近似）；投影坐标直接使用。

## 输出

- GeoJSON：每栋一个 Polygon，属性含 `height_m`、`base_elev_m`、`roof_elev_m`、
  `area_m2`、`floors_est`、`fill_ratio`、`confidence` 等
- OBJ/DXF：每栋一个分组/图层，LOD1 平屋顶白模，写入前做闭合流形校验
- CSV：逐栋报表，便于抽查高度和面积
- 庭院式建筑的内院洞口会保留在轮廓和白模中，不会被填实

## 开发

```bash
just test   # 14 个测试：合成 DSM 提取、高度/面积真值、掩膜、经纬度拉伸
just lint
```
