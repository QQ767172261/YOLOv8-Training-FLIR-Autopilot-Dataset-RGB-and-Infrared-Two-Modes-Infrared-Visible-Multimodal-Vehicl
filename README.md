**FLIR自动驾驶数据集，包含RGB与红外两种模态**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b80e9276dfc84bea9ea2762fa6d5d2ed.png)

该数据集为配准版本，包含4113对训练图像，514对验证图像，515对测试图像
含“bicycle”,“car”,“person”三种类别。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/290973fa9866481fb79cfdfa7b767ff3.png)

标签为yolo格式，可直接用于yolo目标检测模型训练

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ae0d6a76d9fc43ea9e963bad10ac9f53.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/32325e709a084a3eb34dd980a67d517c.png)
以下是 **FLIR 自动驾驶多模态数据集（配准版）** 的结构化信息表格：

| **项目**                | **内容说明**                                                                 |
|------------------------|------------------------------------------------------------------------------|
| **数据集名称**          | FLIR Aligned Dataset（配准版）                                               |
| **模态类型**            | 双模态：<br>• **RGB 图像**（可见光）<br>• **红外图像**（热成像，LWIR）         |
| **图像对数量**          | 共 **5,142 对**（每对包含 1 张 RGB + 1 张 红外图，严格空间配准）               |
| **数据划分**            |                                                                              |
| &nbsp;&nbsp;– 训练集   | 4,113 对                                                                     |
| &nbsp;&nbsp;– 验证集   | 514 对                                                                       |
| &nbsp;&nbsp;– 测试集   | 515 对                                                                       |
| **目标类别**            | 3 类（适用于自动驾驶感知）：<br>• `person`（行人）<br>• `bicycle`（自行车/骑车人）<br>• `car`（汽车） |
| **标签格式**            | ✅ **YOLO 格式（.txt）**<br>• 每张图像对应一个 `.txt` 文件<br>• 内容：`class_id x_center y_center width height`（归一化坐标）<br>• 可直接用于 YOLOv5/v8 等模型训练 |
| **图像分辨率**          | 红外图：**640 × 512**<br>RGB 图：**1280 × 1024**（部分版本已下采样对齐至 640×512） |
| **配准方式**            | 已通过硬件+软件完成 **像素级对齐**，RGB 与红外图像中的同一目标位置一致           |
| **适用任务**            | • 多模态目标检测（RGB + 红外融合）<br>• 夜间/低光照场景感知<br>• 热成像目标检测<br>• 模态互补学习 |
| **典型应用场景**        | 自动驾驶（尤其夜间、雾天、强眩光等恶劣视觉条件）、智能交通监控、ADAS 系统       |
| **优势特点**            | - 红外不受光照影响，可全天候工作<br>- RGB 提供纹理与颜色信息<br>- 配准后便于特征融合或双流网络训练 |

---

### 📁 博主推荐目录结构（用于 YOLO 训练）

```
flir_dataset/
├── images/
│   ├── train/
│   │   ├── rgb/      # RGB 图像（.jpg）
│   │   └── thermal/  # 红外图像（.jpg）
│   ├── val/
│   │   ├── rgb/
│   │   └── thermal/
│   └── test/
│       ├── rgb/
│       └── thermal/
└── labels/
    ├── train/        # YOLO .txt 标签（通常基于红外图标注）
    ├── val/
    └── test/
```

> 💡 **注意**：  
> - 官方 FLIR 数据集的 YOLO 标签通常以 **红外图像** 为基准生成（因热成像目标更清晰）；  
> - 若需在 **RGB 图上使用相同标签**，需确保图像已配准（本数据集已满足）。

---

### ✅ 支持的训练方式

| 方案 | 说明 |
|------|------|
| **单模态训练（红外）** | 使用 `thermal/` 图像 + YOLO 标签，适合夜间场景 |
| **单模态训练（RGB）** | 使用 `rgb/` 图像 + 相同标签（依赖配准精度） |
| **双模态融合训练** | 构建双流网络（如 early/late fusion），输入 [RGB + 红外] 通道 |

---

### 📊 性能预期（YOLOv8n，红外模态）

| 指标 | 预期值 |
|------|--------|
| mAP@0.5 (person) | ≥ 0.85 |
| mAP@0.5 (car)    | ≥ 0.90 |
| mAP@0.5 (bicycle)| ≥ 0.75（因目标小、易遮挡） |

---

> 🔍 **总结**：该数据集是 **自动驾驶多模态感知** 的优质资源，特别适合研究 **红外与可见光融合检测**，提升系统在低光照、恶劣天气下的鲁棒性。标签为标准 YOLO 格式，可“开箱即用”进行模型训练。


以上文字及代码仅供参考

 **FLIR 自动驾驶多模态数据集**（含 RGB + 红外图像，YOLO 格式标签），提供 **完整、 YOLOv8 训练方案**，包含数据准备、模型配置和代码。

---

## ✅ 一、前提条件

- 数据集结构如下（假设你已解压并整理好）：
  ```
  flir_dataset/
  ├── images/
  │   ├── train/          # 包含 rgb/ 和 thermal/ 子目录
  │   ├── val/
  │   └── test/
  └── labels/
      ├── train/
      ├── val/
      └── test/
  ```
- 标签为 YOLO 格式（`.txt`），基于 **红外图像尺寸（640×512）** 归一化。
- 安装环境：
  ```bash
  pip install ultralytics opencv-python numpy matplotlib tqdm
  ```

---

## 🎯 二、训练策略选择

| 策略 | 适用场景 | 推荐度 |
|------|--------|--------|
| **1. 单模态：仅用红外图** | 夜间/低光照检测，标签对齐最准 | ⭐⭐⭐⭐⭐（推荐入门） |
| **2. 单模态：仅用RGB图** | 白天场景，依赖配准精度 | ⭐⭐⭐ |
| **3. 双模态融合（RGB+红外）** | 全天候鲁棒检测，需自定义模型 | ⭐⭐⭐⭐（进阶） |

> 💡 **建议初学者先从策略1（红外单模态）开始**，效果稳定且无需修改模型。

---

## 🔧 三、方案1：单模态训练（红外图像）

### 步骤 1：创建 `data.yaml`

```yaml
# flir_thermal.yaml
path: ./flir_dataset
train: images/train/thermal
val: images/val/thermal
test: images/test/thermal

nc: 3
names: ['person', 'bicycle', 'car']
```

> 📌 注意：YOLO 标签必须与 `thermal/` 图像一一对应（文件名相同）。

### 步骤 2：训练脚本（`train_thermal.py`）

```python
# train_thermal.py
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8n.pt')  # 或 yolov8s.pt

# 开始训练
results = model.train(
    data='flir_thermal.yaml',
    epochs=100,
    imgsz=640,              # 与红外图高度匹配（640x512 → 自动填充为640x640）
    batch=16,
    name='flir_thermal_yolov8n',
    device=0,
    patience=20,
    hsv_h=0.01,
    hsv_s=0.5,
    hsv_v=0.3,
    degrees=5.0,
    mosaic=0.8
)

print("✅ 红外单模态训练完成！")
```

> ✅ **优势**：红外图像不受光照影响，行人/车辆热信号清晰，mAP 通常更高。

---

## 🌈 四、方案2：单模态训练（RGB图像）

> ⚠️ 前提：确保 RGB 图像已 **下采样并配准到 640×512**，否则标签坐标不匹配！

### 修改 `data.yaml`：

```yaml
# flir_rgb.yaml
path: ./flir_dataset
train: images/train/rgb
val: images/val/rgb
test: images/test/rgb

nc: 3
names: ['person', 'bicycle', 'car']
```

> 🔧 若原始 RGB 是 1280×1024，需先预处理为 640×512（保持标签有效）：

```python
# resize_rgb.py（一次性预处理）
import cv2
from pathlib import Path

rgb_dir = Path("flir_dataset/images/train/rgb")
out_dir = Path("flir_dataset/images/train/rgb_640")
out_dir.mkdir(parents=True, exist_ok=True)

for img_path in rgb_dir.glob("*.jpg"):
    img = cv2.imread(str(img_path))
    resized = cv2.resize(img, (640, 512))  # 注意：FLIR 红外是 640x512
    cv2.imwrite(str(out_dir / img_path.name), resized)
```

然后将 `train/rgb_640` 用于训练。

---

## 🔀 五、方案3：双模态融合训练（进阶）

YOLOv8 原生不支持四通道输入（RGB + 红外 = 4通道），需 **自定义模型头**。

### 方法：将红外图作为第4通道拼接到RGB

#### 步骤 1：构建四通道图像（预处理）

```python
# merge_rgb_thermal.py
import cv2
import numpy as np
from pathlib import Path

def merge_modalities(rgb_dir, thermal_dir, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for rgb_path in Path(rgb_dir).glob("*.jpg"):
        thermal_path = Path(thermal_dir) / rgb_path.name
        if not thermal_path.exists():
            continue
            
        rgb = cv2.imread(str(rgb_path))           # (512, 640, 3)
        thermal = cv2.imread(str(thermal_path), 0) # (512, 640) 灰度
        
        # 将 thermal 扩展为3通道 or 直接拼成4通道
        thermal_3ch = np.stack([thermal]*3, axis=-1)  # 可选：复制为3通道
        # 或者保留为1通道：merged = np.dstack([rgb, thermal]) → (512,640,4)
        
        # 这里我们简单拼成4通道
        merged = np.dstack([rgb, thermal])  # (H, W, 4)
        np.save(output_dir / (rgb_path.stem + ".npy"), merged)

# 示例
merge_modalities(
    "flir_dataset/images/train/rgb_640",
    "flir_dataset/images/train/thermal",
    "flir_dataset/images/train/fused"
)
```

#### 步骤 2：修改 YOLOv8 模型输入层（需自定义）

> 超出标准 YOLOv8 范围，建议使用 **Ultralytics 的自定义模型功能** 或改用 **MMDetection** / **Detectron2**。

> 📌 **简化替代方案**：  
> 训练两个单模态模型（RGB + 红外），推理时 **融合检测结果**（如 NMS 融合）。

---

## 🔍 六、推理与评估

```python
# detect_thermal.py
from ultralytics import YOLO

model = YOLO('runs/detect/flir_thermal_yolov8n/weights/best.pt')

# 检测红外图像
results = model('flir_dataset/images/val/thermal/00001.jpg')
results[0].show()  # 显示结果

# 评估 mAP
metrics = model.val(data='flir_thermal.yaml')
print(f"mAP50: {metrics.box.map50:.3f}")
```

---

## 📊 七、预期性能（红外模态，YOLOv8n）

| 类别      | mAP@0.5 | 说明 |
|----------|---------|------|
| person   | ~0.88   | 热信号强，易检测 |
| car      | ~0.92   | 发动机发热明显 |
| bicycle  | ~0.75   | 目标小，需高分辨率 |

---


---


