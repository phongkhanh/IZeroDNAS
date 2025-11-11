# IZeroDNAS: Innovative Differentiable NAS Using Zero-Cost Metrics and SuperNet Initialization

Official implementation of the paper **"IZeroDNAS: Innovative Differentiable NAS Using Zero-Cost Metrics and SuperNet Initialization"**

---

## 📘 Overview

**IZeroDNAS** accelerates Neural Architecture Search (NAS) for object detection by combining **Differentiable NAS** with **Zero-Cost proxies**.  
While traditional DNAS requires costly SuperNet training, our approach ranks architectures **without training**, significantly reducing search time and computational demand.

To enhance stability, IZeroDNAS introduces a **SuperNet initialization strategy** that ensures more consistent and reproducible Zero-Cost rankings.  
Moreover, through **hardware-aware lookup tables**, the searched architectures are optimized for **real-world edge devices**.

In short, IZeroDNAS delivers **fast, stable, and device-efficient** NAS for object detection.

---

## 🔧 Environment Setup

```bash
# Clone the repository
git clone https://github.com/phongkhanh/IZeroDNAS.git
cd IZeroDNAS

# Create a new conda environment from the YAML file
conda env create -f requirements.yaml

# Activate the environment
conda activate izdnas

# (Optional) Verify environment versions
python --version     # should be Python 3.8
nvcc --version       # should match CUDA 11.3
```
## 🔍 Architecture Searching

Move into the search directory:

```bash
cd search_architecture
```
⚙️ Execution Steps (for Scaled-YOLOv4)

1️⃣ Train using IZeroDNAS

```bash
python ./tools/train_izdnas.py \
    --cfg config/search/train_izdnas.yaml \
    --data ./config/dataset/voc_dnas.yaml \
    --hyp ./config/training/hyp.zerocost.yaml \
    --model config/model/Search-YOLOv4-CSP.yaml \
    --device 0 \
    --exp_name EXP_NAME \
    --nas DNAS-50 \
    --zc naswot
```

2️⃣ Train using IZeroDNAS with Depth Loss and Latency Loss

```bash
python ./tools/train_izdnas_all.py \
    --cfg config/search/izdnasV4-P5.yaml \
    --data ./config/dataset/voc_dnas.yaml \
    --hyp ./config/training/hyp.zerocost.yaml \
    --model config/model/Search-YOLOv4-P5.yaml \
    --device 0 \
    --exp_name EXP_NAME \
    --nas DNAS-70 \
    --zc naswot \
    --lookup config/lookup/csp_tx2_gpu_modified_rounded.yaml
```

💡 The second command extends IZeroDNAS with depth and latency regularization to improve both accuracy and device efficiency.

2️⃣ Train using ZeroDNAS

```bash
python ./tools/train_zdnas.py \
--cfg config/search/train_zdnas.yaml \
--data ./config/dataset/voc_dnas.yaml \
--hyp ./config/training/hyp.zerocost.yaml \
--model config/model/Search-YOLOv4-CSP.yaml \
--device 0 \
--exp_name EXP_NAME \
--nas DNAS-50 \
--zc naswot
```
### ⚙️ Configuration: `config/search/train_izdnas.yaml`

This file defines the key settings for the **IZeroDNAS search stage**, including dataset setup, optimization strategy, and two-phase NAS training parameters.

#### 🔑 Important Parameters

| Category | Key | Description |
|-----------|-----|-------------|
| **General** | `MODEL: 'Supernet_Training'` | Enables SuperNet-based differentiable NAS training |
|  | `SAVE_PATH: './experiments/workspace/train'` | Directory for saving checkpoints and logs |
|  | `SEED: 44` | Random seed for reproducibility (options: 42–45) |
| **Dataset** | `NUM_CLASSES: 20` | Number of classes (Pascal VOC) |
|  | `IMAGE_SIZE: 416` | Input image resolution used during search |
|  | `BATCH_SIZE: 4` | Batch size for SuperNet training |
| **Optimization** | `OPT: 'sgd'`, `LR: 0.01`, `MOMENTUM: 0.937` | SGD optimization for weight updates |
|  | `THETA_OPTIMIZER: 'adam', LR: 0.005` | Adam optimizer for architecture parameters (θ) |
| **Phase 1** | `EPOCHS: 20` | Number of epochs for SuperNet pre-training |
| **Phase 2** | `STAGE2.EPOCHS: 40` | Number of epochs for architecture search |
|  | `STAGE2.ALPHA: 0.005`, `GAMMA: 0.03` | Balancing coefficients for depth and latency losses |
| **Others** | `EMA.USE: True` | Enables Exponential Moving Average tracking for model stability |

> 💡 *Phase 1 trains the SuperNet to stabilize gradients, while Phase 2 performs differentiable architecture search using zero-cost and hardware-aware objectives.*

### 📄 Output After Search

After completing the search phase, the discovered architecture will be saved as: experiments/workspace/train/model/phase2_naswot-best_f50.yaml


This file defines the **searched architecture** obtained from IZeroDNAS after Phase 2 (Zero-Cost Differentiable NAS).  
It contains the optimal layer configuration, depth, and channel settings tailored for the target hardware and dataset.

You will use this file as the **model definition** for the next stage — **Object Detection Training**.

## 🔍 training_object_detection

Move into the training directory:

```bash
cd training_object_detection
python train.py \
--batch-size 32 \
--img-size 416 416 \
--data ./data/voc.yaml \
--cfg SEARCHED_ARCHITECTURE.yaml \
--weights '' \
--device 0 \
--name EXP_NAME \
--hyp ./data/hyp.finetune.yaml

python test.py \
--img 416 \
--conf 0.001 \
--batch 8 \
--device 0 \
--data voc.yaml \
--weights BEST_WEIGHT.pt
```

