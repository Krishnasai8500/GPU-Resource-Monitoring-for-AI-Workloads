# GPU Resource Monitoring for AI Workloads

## Project Overview

This project demonstrates real-time monitoring of GPU performance metrics while training a deep learning model. Using PyTorch, a Convolutional Neural Network (CNN) is trained on the CIFAR-10 dataset, and GPU utilization, memory usage, and temperature are logged at regular intervals. The goal is to understand hardware resource usage, identify potential bottlenecks, and analyze the efficiency of AI workloads.

---

## Key Features

- Real-time monitoring of GPU metrics during training.
- Logs GPU utilization, memory usage, and temperature to a CSV file.
- Visualizes batch execution times to analyze performance.
- Supports single-GPU setups and can be extended to multi-GPU systems.

---

## Technologies Used

- Python
- PyTorch
- CUDA
- NVIDIA GPU tools (`nvidia-smi`)
- Threading for parallel GPU monitoring
- CSV for logging
- Matplotlib for plotting

---

## Usage

### 1. Clone the repository

```bash
git clone https://github.com/Krishnasai8500/gpu-acceleration-analysis.git
cd gpu-acceleration-analysis
```

### 2. Install dependencies

```bash
pip install torch torchvision matplotlib
```

### 3. Run the notebook

- Open `GPU_Resource_Monitoring.ipynb` in Google Colab or Jupyter.
- Run all cells sequentially.
- GPU metrics will be logged to `gpu_metrics_multi_gpu.csv`.
- Batch execution times will be plotted at the end.

---

## How It Works

1. A simple CNN is defined and trained on CIFAR-10 using PyTorch.
2. A separate thread continuously calls `nvidia-smi` to log GPU utilization, memory usage, and temperature.
3. Batch execution times are recorded during training.
4. After training, batch times are plotted, and the CSV can be used for further analysis.

---

## Outcomes

- Helps analyze GPU resource utilization during AI workloads.
- Shows potential bottlenecks in GPU memory or compute usage.
- Provides insights into optimizing AI training for faster performance and efficient resource usage.

---

## Future Enhancements

- Extend to real multi-GPU setups using `torch.nn.DataParallel` or `torch.distributed`.
- Include profiling of CUDA kernels with PyTorch Profiler.
- Add automatic alerts for GPU over-utilization or overheating.
- Integrate with cloud GPU instances for large-scale monitoring.

---

## Author

**Krishna Sai** — [GitHub](https://github.com/Krishnasai8500) | [LinkedIn](#)
