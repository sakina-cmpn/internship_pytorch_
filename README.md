# PyTorch Week 3 — Classic Deep Learning Papers

This repo contains PyTorch implementations of two classic models from scratch:

1. **ResNet-18** — (He et al., 2015) trained on CIFAR-10  
2. **Minimal Transformer (Encoder-Decoder)** — (Vaswani et al., 2017) trained on a toy translation dataset  

The goal is to understand deep learning architectures by implementing them with only PyTorch primitives (`nn.Conv2d`, `nn.Linear`, etc.), without using `torchvision.models` or `nn.Transformer`.

---

## 📂 Folder Structure
pytorch_week3/
├── code/
│ ├── resnet/ # ResNet-18 for CIFAR-10
│ │ ├── train.py
│ │ ├── eval.py
│ │ ├── dataset.py
│ │ ├── model.py
│ │ ├── helper.py
│ │ └── plot.py
│ │
│ └── transformer/ # Minimal Transformer for toy translation
│ ├── train.py
│ ├── eval.py
│ ├── dataset.py
│ ├── model.py
│ └── visualize.py
│
├── util/ # shared utilities (plotting, Grad-CAM, metrics)
│ ├── plotting.py
│ ├── gradcam.py
│ ├── visualization.py
│ └── metrics.py
│
├── runs/ # saved outputs
│ ├── cls/ # ResNet training logs & figures
│ └── mt/ # Transformer training logs & figures
│
└── report/ # report and one-page visual summary

---

