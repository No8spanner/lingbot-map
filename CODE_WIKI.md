# LingBot-Map Code Wiki

## 项目概述

**LingBot-Map** 是一个基于几何上下文变换器（Geometric Context Transformer, GCT）的流式3D重建系统。该系统专为在线推理设计，支持从图像序列或视频中实时重建3D场景，包括相机位姿估计、深度预测和点云生成。

### 核心特性

- **几何上下文变换器**：统一了坐标定位、密集几何线索和长距离漂移校正
- **高效流式推理**：前馈架构，支持约20 FPS的实时处理速度
- **KV缓存机制**：支持FlashInfer和SDPA两种后端，实现高效的序列推理
- **多尺度预测头**：包含相机位姿、深度和点云预测模块

### 版本信息

- Python版本要求：≥3.10
- 推荐PyTorch版本：2.8.0 (CUDA 12.8)
- 当前版本：0.1.0

---

## 目录

1. [项目架构](#项目架构)
2. [核心模块](#核心模块)
3. [数据流与推理流程](#数据流与推理流程)
4. [关键类与函数说明](#关键类与函数说明)
5. [依赖关系](#依赖关系)
6. [项目运行方式](#项目运行方式)
7. [扩展与开发](#扩展与开发)

---

## 项目架构

### 目录结构

```
lingbot-map/
├── lingbot_map/                 # 核心源码包
│   ├── models/                  # 模型定义
│   │   ├── gct_base.py          # GCT基类
│   │   ├── gct_stream.py        # 流式推理模型
│   │   └── gct_stream_window.py # 滑动窗口模型
│   ├── aggregator/              # 特征聚合器
│   │   ├── base.py              # 聚合器基类
│   │   └── stream.py            # 流式聚合器
│   ├── layers/                  # 神经网络层
│   │   ├── attention.py         # 注意力机制实现
│   │   ├── flashinfer_cache.py  # FlashInfer KV缓存
│   │   ├── block.py             # Transformer块
│   │   ├── rope.py              # 旋转位置编码
│   │   └── vision_transformer.py# 视觉编码器
│   ├── heads/                   # 预测头
│   │   ├── camera_head.py       # 相机位姿预测头
│   │   └── dpt_head.py          # 深度/点云预测头
│   ├── utils/                   # 工具函数
│   │   ├── geometry.py          # 几何计算
│   │   ├── pose_enc.py          # 位姿编码解码
│   │   └── load_fn.py           # 数据加载
│   └── vis/                     # 可视化模块
│       ├── point_cloud_viewer.py # 点云可视化
│       └── sky_segmentation.py   # 天空分割
├── demo.py                      # 交互式演示脚本
├── demo_render/                 # 离线渲染管线
│   └── batch_demo.py            # 批量渲染脚本
├── benchmark/                   # 评估基准
│   ├── run.py                   # 运行脚本
│   ├── evaluate.py              # 评估脚本
│   └── datasets/                # 数据集接口
└── example/                     # 示例数据
```

### 架构层次

```
┌─────────────────────────────────────────────────────────┐
│                     应用层                               │
│  demo.py (交互式)  │  batch_demo.py (离线渲染)          │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│                   模型层 (GCT)                           │
│  GCTStream (流式)  │  GCTStreamWindow (滑动窗口)        │
│  - inference_streaming()                                 │
│  - inference_windowed()                                  │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│                特征聚合层 (Aggregator)                   │
│  AggregatorStream                                        │
│  - Patch Embedding (DINOv2)                              │
│  - Frame Blocks (局部注意力)                             │
│  - Global Blocks (全局注意力 + KV缓存)                   │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│                   预测头层                               │
│  CameraCausalHead  │  DPTHead (深度/点云)               │
│  - 迭代细化                                             │
│  - 因果注意力                                           │
└─────────────────────────────────────────────────────────┘
```

---

## 核心模块

### 1. 模型层 (`lingbot_map/models/`)

#### GCTBase - 基类模型

**文件**: [lingbot_map/models/gct_base.py](lingbot_map/models/gct_base.py)

**职责**:
- 定义GCT模型的共享架构和功能
- 管理预测头（相机、深度、点云）
- 实现前向传播流程
- 集成HuggingFace模型库支持

**关键属性**:
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `img_size` | int | 518 | 输入图像尺寸 |
| `patch_size` | int | 14 | Patch大小 |
| `embed_dim` | int | 1024 | 嵌入维度 |
| `enable_camera` | bool | True | 启用相机预测头 |
| `enable_depth` | bool | True | 启用深度预测头 |
| `enable_point` | bool | True | 启用点云预测头 |

**核心方法**:
- `_build_aggregator()`: 构建特征聚合器（子类实现）
- `_build_camera_head()`: 构建相机预测头（子类实现）
- `_predict_camera()`: 执行相机位姿预测
- `_predict_depth()`: 执行深度预测
- `_predict_points()`: 执行点云预测
- `forward()`: 标准前向传播

---

#### GCTStream - 流式推理模型

**文件**: [lingbot_map/models/gct_stream.py](lingbot_map/models/gct_stream.py)

**职责**:
- 实现带KV缓存的流式推理
- 支持因果时间注意力
- 提供关键帧间隔策略以节省内存
- 支持FlashInfer和SDPA两种后端

**关键特性**:
- **Phase 1**: 处理初始scale帧（双向注意力）
- **Phase 2**: 逐帧处理（因果流式推理）
- **关键帧策略**: 每N帧存储一次KV，减少内存占用

**关键属性**:
| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `kv_cache_sliding_window` | int | 64 | KV缓存滑动窗口大小 |
| `kv_cache_scale_frames` | int | 8 | Scale帧数量 |
| `keyframe_interval` | int | 1 | 关键帧间隔 |
| `camera_num_iterations` | int | 4 | 相机头迭代次数 |
| `use_sdpa` | bool | False | 使用SDPA后端（默认FlashInfer） |

**核心方法**:

```python
@torch.no_grad()
def inference_streaming(
    self,
    images: torch.Tensor,
    num_scale_frames: Optional[int] = None,
    keyframe_interval: int = 1,
    output_device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """
    流式推理：先处理scale帧，然后逐帧处理
    
    Args:
        images: 输入图像 [S, 3, H, W]
        num_scale_frames: Scale帧数量
        keyframe_interval: 关键帧间隔
        output_device: 输出设备（用于CPU卸载）
    
    Returns:
        predictions: 包含pose_enc, depth, world_points等
    """
```

```python
def clean_kv_cache(self):
    """清理KV缓存，开始新序列时调用"""

def _set_skip_append(self, skip: bool):
    """设置是否跳过KV缓存追加（非关键帧模式）"""
```

---

### 2. 特征聚合层 (`lingbot_map/aggregator/`)

#### AggregatorStream - 流式聚合器

**文件**: [lingbot_map/aggregator/stream.py](lingbot_map/aggregator/stream.py)

**职责**:
- 管理DINOv2视觉编码器
- 实现因果时间注意力
- 处理特殊Token（相机、寄存器、Scale）
- 集成FlashInfer分页KV缓存

**架构组成**:
1. **Patch Embedding**: 基于DINOv2的图像编码
2. **Frame Blocks**: 局部空间注意力
3. **Global Blocks**: 全局时间注意力 + KV缓存

**特殊Token设计**:
- **Camera Token**: 用于相机位姿预测
- **Register Tokens**: 增强表达能力
- **Scale Token**: 用于尺度估计帧的标记

**KV缓存管理**:
```python
def _get_flashinfer_manager(self, device, dtype, tokens_per_frame=None):
    """延迟初始化FlashInfer KV缓存管理器"""
    
def clean_kv_cache(self):
    """清理KV缓存"""
```

**核心流程**:
```python
def _process_causal_stream(self, tokens, B, S_local, S_global, P, C, ...):
    """
    因果注意力流式处理
    
    1. 检查是否为首个块组（用于3D RoPE）
    2. 根据后端选择FlashInfer或SDPA
    3. 执行KV缓存追加和淘汰
    4. 更新全局帧计数器
    """
```

---

### 3. 注意力机制 (`lingbot_map/layers/attention.py`)

**文件**: [lingbot_map/layers/attention.py](lingbot_map/layers/attention.py)

该模块实现了多种注意力机制变体：

#### Attention - 标准注意力

用于局部帧内注意力和批量模式推理。

#### FlashInferAttention - FlashInfer注意力

**职责**:
- 集成FlashInfer分页KV缓存
- 支持单帧流式推理
- 实现KV缓存淘汰策略

**关键参数**:
| 参数 | 说明 |
|------|------|
| `kv_cache_sliding_window` | 滑动窗口大小（帧数） |
| `kv_cache_scale_frames` | 保留的Scale帧数 |
| `kv_cache_cross_frame_special` | 是否保留被淘汰帧的特殊Token |
| `kv_cache_camera_only` | 是否只保留相机Token |

**工作模式**:

1. **批量模式**: 无KV缓存，使用SDPA
2. **Phase 1**: Scale帧批量处理，逐帧追加KV
3. **Phase 2**: 单帧流式处理

```python
def forward(self, x, pos=None, num_patches=None, num_special=None, 
            num_frames=None, kv_cache=None, global_idx=0, ...):
    """
    前向传播
    
    Phase 1: 多帧批处理 + KV追加
    Phase 2: 单帧流式 + FlashInfer分页注意力
    """
```

#### SDPAAttention - SDPA注意力

PyTorch原生SDPA实现，无FlashInfer依赖。

#### CausalAttention - 因果注意力

用于相机头的因果自注意力，支持掩码和滑动窗口。

---

### 4. 预测头 (`lingbot_map/heads/`)

#### CameraCausalHead - 相机位姿预测头

**文件**: [lingbot_map/heads/camera_head.py](lingbot_map/heads/camera_head.py)

**职责**:
- 从聚合特征中预测相机位姿
- 支持迭代细化
- 实现因果注意力推理

**架构**:
```
Camera Token → Adaptive LayerNorm → Trunk Blocks → Pose Branch
                    ↓
            Iterative Refinement (4次)
                    ↓
            [translation, quaternion, fov]
```

**位姿编码**:
- 类型: `absT_quaR_FoV`
- 维度: 9维（3平移 + 4四元数 + 2FOV）
- 激活: 线性（平移）、线性（四元数）、ReLU（FOV）

**迭代细化流程**:
```python
def trunk_fn(self, pose_tokens, mask, num_iterations=4, ...):
    """
    迭代细化相机位姿
    
    For i in range(num_iterations):
        1. 使用上一次预测调制输入
        2. 通过Trunk块处理
        3. 预测增量更新
        4. 应用激活函数
    """
```

**KV缓存管理**:
```python
# 每次迭代维护独立的KV缓存
self.kv_cache[i] = {
    "k_0": None, "v_0": None,
    "k_1": None, "v_1": None,
    ...
}
```

---

#### DPTHead - 深度/点云预测头

**文件**: [lingbot_map/heads/dpt_head.py](lingbot_map/heads/dpt_head.py)

**职责**:
- 预测每像素的深度值和3D坐标
- 生成置信度图

**架构**: 基于DPT（Dense Prediction Transformer）的多尺度解码器

**输出**:
- `depth`: [B, S, H, W, 1] 深度图
- `depth_conf`: [B, S, H, W] 深度置信度
- `world_points`: [B, S, H, W, 3] 3D点坐标
- `world_points_conf`: [B, S, H, W] 点云置信度

---

### 5. KV缓存管理 (`lingbot_map/layers/flashinfer_cache.py`)

**文件**: [lingbot_map/layers/flashinfer_cache.py](lingbot_map/layers/flashinfer_cache.py)

**职责**:
- 实现分页KV缓存管理
- 支持帧级别的缓存淘汰
- 提供FlashInfer注意力接口

**关键组件**:
- **页面分配**: 为每帧分配固定数量的页面
- **淘汰策略**: 基于滑动窗口和Scale帧保留
- **特殊Token处理**: 可选保留被淘汰帧的特殊Token

---

## 数据流与推理流程

### 流式推理流程

```
输入: images [S, 3, H, W]
│
├─► Phase 1: Scale帧处理
│   │
│   ├─► 加载前N帧 (N=8)
│   ├─► 批量编码 (DINOv2)
│   ├─► 全局注意力 (双向)
│   ├─► 预测相机位姿/深度/点云
│   └─► 存储KV缓存
│
├─► Phase 2: 流式帧处理
│   │
│   ├─► 循环处理每帧
│   │   ├─► 单帧编码
│   │   ├─► 因果注意力 (FlashInfer/SDPA)
│   │   ├─► 查询KV缓存
│   │   ├─► 预测
│   │   └─► 更新KV缓存 (关键帧)
│   │
│   └─► 滑动窗口淘汰
│
└─► 输出: predictions
    ├─► pose_enc: [B, S, 9]
    ├─► depth: [B, S, H, W, 1]
    ├─► world_points: [B, S, H, W, 3]
    └─► confidence maps
```

### 关键帧策略

**目的**: 减少KV缓存内存占用

**机制**:
- 每N帧（keyframe_interval）存储一次KV
- 非关键帧：参与注意力计算，但不持久化KV
- 公式：`内存节省 ≈ 1 / keyframe_interval`

**示例**:
```python
# keyframe_interval = 4
# 只有第0, 4, 8, 12...帧的KV被缓存
# 其他帧仍参与推理，但KV不持久化
```

### 滑动窗口推理

用于超长序列（>3000帧）的场景：

```python
inference_windowed(
    images,
    window_size=128,        # 窗口大小
    overlap_keyframes=16,   # 重叠关键帧数
    keyframe_interval=2     # 关键帧间隔
)
```

---

## 关键类与函数说明

### 核心类

#### GCTStream

```python
class GCTStream(GCTBase):
    """
    流式GCT模型
    
    主要功能:
    - 流式推理 with KV缓存
    - 关键帧间隔策略
    - 两种后端支持 (FlashInfer/SDPA)
    
    关键方法:
    - inference_streaming(): 流式推理入口
    - clean_kv_cache(): 清理KV缓存
    - get_kv_cache_info(): 获取缓存状态
    """
```

#### AggregatorStream

```python
class AggregatorStream(AggregatorBase):
    """
    流式聚合器
    
    主要功能:
    - 管理DINOv2编码器
    - 实现因果时间注意力
    - KV缓存管理
    
    关键方法:
    - forward(): 特征聚合
    - _get_flashinfer_manager(): 获取缓存管理器
    - clean_kv_cache(): 清理缓存
    """
```

#### CameraCausalHead

```python
class CameraCausalHead(nn.Module):
    """
    因果相机预测头
    
    主要功能:
    - 迭代细化位姿预测
    - 因果注意力推理
    - 3D RoPE支持
    
    关键方法:
    - forward(): 前向传播
    - trunk_fn(): 迭代细化核心逻辑
    - clean_kv_cache(): 清理KV缓存
    """
```

#### FlashInferAttention

```python
class FlashInferAttention(Attention):
    """
    FlashInfer注意力实现
    
    主要功能:
    - 集成FlashInfer分页KV缓存
    - 支持单帧流式处理
    
    关键方法:
    - prepare_qkv(): 预处理Q/K/V
    - forward(): 前向传播
    """
```

### 工具函数

#### pose_encoding_to_extri_intri

```python
def pose_encoding_to_extri_intri(pose_enc, image_size_hw):
    """
    将位姿编码转换为外参和内参矩阵
    
    Args:
        pose_enc: [B, S, 9] 位姿编码
        image_size_hw: 图像尺寸 (H, W)
    
    Returns:
        extrinsic: [B, S, 3, 4] 外参矩阵
        intrinsic: [B, S, 3, 3] 内参矩阵
    """
```

#### closed_form_inverse_se3

```python
def closed_form_inverse_se3(se3_matrix):
    """
    SE(3)矩阵的闭式逆
    
    Args:
        se3_matrix: [B, S, 4, 4] SE(3)矩阵
    
    Returns:
        inverse: [B, S, 4, 4] 逆矩阵
    """
```

---

## 依赖关系

### Python包依赖

```
核心依赖:
├── torch >= 2.8.0 (推荐)
├── Pillow
├── huggingface_hub
├── einops
├── safetensors
├── opencv-python
├── tqdm
└── scipy

可视化依赖 (可选):
├── viser >= 0.2.23
├── trimesh
├── matplotlib
├── onnxruntime / onnxruntime-gpu
└── requests

渲染依赖 (可选):
├── kaolin (NVIDIA)
├── open3d >= 0.19
└── pyyaml

推理加速 (推荐):
└── flashinfer-python
```

### 模块依赖关系

```
demo.py
├── lingbot_map.models.gct_stream.GCTStream
├── lingbot_map.utils.load_fn.load_and_preprocess_images
├── lingbot_map.utils.pose_enc.pose_encoding_to_extri_intri
└── lingbot_map.vis.point_cloud_viewer.PointCloudViewer

GCTStream
├── lingbot_map.aggregator.stream.AggregatorStream
├── lingbot_map.heads.camera_head.CameraCausalHead
├── lingbot_map.heads.dpt_head.DPTHead
└── lingbot_map.utils.pose_enc

AggregatorStream
├── lingbot_map.layers.vision_transformer (DINOv2)
├── lingbot_map.layers.attention.FlashInferAttention / SDPAAttention
├── lingbot_map.layers.flashinfer_cache.FlashInferKVCacheManager
└── lingbot_map.layers.rope.WanRotaryPosEmbed

CameraCausalHead
├── lingbot_map.layers.block.CameraBlock
├── lingbot_map.layers.rope.WanRotaryPosEmbed
└── lingbot_map.heads.head_act.activate_pose
```

### 外部模型依赖

- **DINOv2**: Facebook的视觉编码器预训练模型
- **SkySeg**: 天空分割ONNX模型（可选）

---

## 项目运行方式

### 安装步骤

```bash
# 1. 创建环境
conda create -n lingbot-map python=3.10 -y
conda activate lingbot-map

# 2. 安装PyTorch (CUDA 12.8)
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

# 3. 安装lingbot-map
pip install -e .

# 4. 安装FlashInfer (推荐)
pip install --index-url https://pypi.org/simple flashinfer-python

# 5. 安装可视化依赖 (可选)
pip install -e ".[vis]"
```

### 模型下载

| 模型 | HuggingFace | ModelScope | 说明 |
|------|-------------|------------|------|
| lingbot-map-long | [链接](https://huggingface.co/robbyant/lingbot-map) | [链接](https://www.modelscope.cn/models/Robbyant/lingbot-map) | 适合长序列和大场景 |
| lingbot-map | [链接](https://huggingface.co/robbyant/lingbot-map) | [链接](https://www.modelscope.cn/models/Robbyant/lingbot-map) | 平衡版本 |

### 基本使用

#### 1. 交互式演示

```bash
# 从图像文件夹
python demo.py \
    --model_path /path/to/lingbot-map-long.pt \
    --image_folder example/courthouse \
    --mask_sky

# 从视频文件
python demo.py \
    --model_path /path/to/lingbot-map-long.pt \
    --video_path video.mp4 \
    --fps 10

# 使用关键帧间隔
python demo.py \
    --model_path /path/to/model.pt \
    --image_folder /path/to/images/ \
    --keyframe_interval 4 \
    --camera_num_iterations 4
```

#### 2. 离线渲染

```bash
# 长序列渲染
python demo_render/batch_demo.py \
    --video_path /path/to/video.mp4 \
    --output_folder /path/to/output/ \
    --model_path /path/to/model.pt \
    --config demo_render/config/indoor.yaml \
    --mode windowed \
    --window_size 128 \
    --keyframe_interval 10
```

### 参数说明

#### 模型参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model_path` | 必需 | 模型权重路径 |
| `--image_size` | 518 | 输入图像尺寸 |
| `--patch_size` | 14 | Patch大小 |

#### 推理参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mode` | streaming | 推理模式 (streaming/windowed) |
| `--keyframe_interval` | 自动 | 关键帧间隔 |
| `--num_scale_frames` | 8 | Scale帧数量 |
| `--camera_num_iterations` | 4 | 相机头迭代次数 |
| `--use_sdpa` | False | 使用SDPA后端 |
| `--offload_to_cpu` | False | 卸载预测到CPU |

#### 滑动窗口参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--window_size` | 64 | 窗口大小（关键帧数） |
| `--overlap_keyframes` | 16 | 窗口重叠关键帧数 |

#### 可视化参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--port` | 8080 | Viser端口 |
| `--conf_threshold` | 1.5 | 置信度阈值 |
| `--mask_sky` | False | 天空掩码 |

### Python API使用

```python
import torch
from lingbot_map.models.gct_stream import GCTStream

# 加载模型
model = GCTStream(
    img_size=518,
    patch_size=14,
    enable_3d_rope=True,
    camera_num_iterations=4,
)
model.load_state_dict(torch.load('model.pt'))
model.eval()

# 流式推理
images = load_images(...)  # [S, 3, H, W]
predictions = model.inference_streaming(
    images,
    num_scale_frames=8,
    keyframe_interval=4,
)

# 提取结果
pose_enc = predictions['pose_enc']      # [1, S, 9]
depth = predictions['depth']            # [1, S, H, W, 1]
world_points = predictions['world_points']  # [1, S, H, W, 3]
```

---

## 扩展与开发

### 添加新的预测头

```python
# 在 gct_base.py 中添加
def _build_new_head(self) -> nn.Module:
    return NewHead(
        dim_in=2 * self.embed_dim,
        patch_size=self.patch_size,
    )

def _predict_new(self, aggregated_tokens_list, images, patch_start_idx):
    # 实现预测逻辑
    pass
```

### 自定义注意力机制

```python
# 继承 Attention 类
class CustomAttention(Attention):
    def forward(self, x, pos=None, **kwargs):
        # 实现自定义注意力
        pass

# 在 aggregator 中使用
self.global_blocks = nn.ModuleList([
    CustomBlock(attention_class=CustomAttention, ...)
    for _ in range(depth)
])
```

### 添加新的数据集

```python
# 在 benchmark/datasets/ 中创建新文件
class NewDataset(BaseDataset):
    def __init__(self, config):
        super().__init__(config)
        # 初始化数据集
    
    def __getitem__(self, idx):
        # 返回数据样本
        return {
            'images': images,
            'poses': poses,
            'intrinsics': intrinsics,
        }
```

### 自定义评估指标

```python
# 在 benchmark/evaluation/ 中添加
def compute_new_metric(predictions, ground_truth):
    # 计算新指标
    score = ...
    return score
```

---

## 附录

### A. 配置文件说明

#### YAML配置结构

```yaml
# demo_render/config/indoor.yaml
camera:
  fov: 60.0              # 视场角
  transition: 30         # 段间过渡帧数
  segments:              # 相机路径段
    - mode: follow       # 模式: follow/birdeye/static/pivot
      frames: [0, -1]    # 帧范围
      back_offset: 0.3   # 后向偏移
      up_offset: 0.08    # 上向偏移
      look_offset: 0.4   # 前向偏移
      smooth_window: 30  # 平滑窗口
```

### B. 性能优化建议

| 场景 | 建议 |
|------|------|
| GPU内存有限 | 使用 `--offload_to_cpu`，减小 `--num_scale_frames` |
| 追求速度 | 设置 `--camera_num_iterations 1`，使用 `--compile` |
| 超长序列 | 使用滑动窗口模式，增大 `--keyframe_interval` |
| 无FlashInfer | 使用 `--use_sdpa` |

### C. 常见问题

**Q: 如何处理超过320帧的序列？**

A: 使用 `--keyframe_interval` 参数，自动选择大于1的间隔，或使用 `--mode windowed`。

**Q: FlashInfer安装失败怎么办？**

A: 使用 `--use_sdpa` 标志，模型会自动切换到PyTorch原生SDPA后端。

**Q: 如何导出预测结果？**

A: 使用 `--save_predictions` 标志，结果保存为NPZ格式。

---

## 更新日志

- **2026-06-28**: 修复SDPA KV缓存bug，优化长序列性能
- **2026-05-25**: 发布评估基准，支持KITTI和Oxford Spires数据集
- **2026-04-29**: 发布长视频演示，支持25,000帧序列
- **2026-04-27**: 加速推理，支持torch.compile优化

---

## 参考资料

- [项目论文](https://arxiv.org/abs/2604.14141)
- [项目网站](https://technology.robbyant.com/lingbot-map)
- [HuggingFace模型库](https://huggingface.co/robbyant/lingbot-map)
- [FlashInfer文档](https://docs.flashinfer.ai/)
- [DINOv2仓库](https://github.com/facebookresearch/dinov2)

---

**文档版本**: 1.0  
**最后更新**: 2026-07-20  
**维护团队**: Robbyant Team