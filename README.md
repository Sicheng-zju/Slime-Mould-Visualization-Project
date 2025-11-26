# Slime Mould Algorithm & Physarum Simulation

这是一个基于 Web 的综合可视化平台，集成了两种不同的“黏菌”相关算法：用于数学函数寻找最优解的**启发式黏菌算法 (SMA)**，以及用于模拟生物形态和网络构建的 **Physarum Polycephalum 仿真模型**。

## ✨ 功能特性

### 1. 黏菌优化算法 (Optimization Mode)
基于 Li 等人 (2020) 提出的 Slime Mould Algorithm。
*   **多维度支持**：支持 2D 和 3D 搜索空间的可视化。
*   **多种测试函数**：内置 Sphere, Rastrigin, Rosenbrock, Ackley 等经典测试函数。
*   **实时数据**：实时展示最优适应度收敛曲线和种群分布。
*   **GPU 加速**：支持使用 CUDA/Cupy 加速大规模种群的计算。

### 2. Physarum 仿真 (Simulation Mode)
基于 Jeff Jones (2010) 的 Agent-Based Model。
*   **生物拟态**：模拟黏菌的感知、运动、沉积、扩散和衰减行为。
*   **高性能渲染**：后端生成二进制流，前端 Canvas 高速渲染，支持 10万+ 粒子实时交互。
*   **高度可配置**：
    *   **环境参数**：可调节耗散速度 (Decay)、扩散速率。
    *   **个体参数**：可调节传感器角度、转向角度、传感器距离、移动步长。
    *   **视觉效果**：自定义黏菌颜色、画布尺寸。
*   **GPU 加速**：利用 GPU 进行大规模并行计算（粒子更新 + 矩阵卷积），性能远超 CPU。

## 🛠️ 安装与运行

### 环境要求
*   Python 3.8+
*   CUDA Toolkit (可选，用于 GPU 加速)

### 1. 克隆项目
```bash
git clone <repository_url>
cd slime_mould_algorithm
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

> **关于 GPU 加速**：
> 如果您拥有 NVIDIA 显卡并希望体验流畅的仿真效果，请根据您的 CUDA 版本安装对应的 `cupy` 库。
> 例如 (CUDA 12.x):
> ```bash
> pip install cupy-cuda12x
> ```
> 如果未安装 Cupy，程序将自动回退到 CPU 模式 (NumPy/SciPy)。

### 3. 运行服务
```bash
python app.py
```

### 4. 访问
打开浏览器访问：`http://localhost:5000`

## 📂 项目结构

```
slime_mould_algorithm/
├── app.py                      # Flask 后端服务，处理 API 请求
├── slime_mould_algorithm.py    # 启发式优化算法实现 (SMA)
├── physarum_simulation.py      # 生物仿真模型实现 (Physarum)
├── templates/
│   └── index.html              # 前端界面 (HTML/JS/CSS)
├── ALGORITHM_DOCS.md           # 算法原理详细说明文档
├── requirements.txt            # 项目依赖
└── README.md                   # 项目说明
```

## 📚 参考文献

1.  **SMA**: Li, S., Chen, H., Wang, M., Heidari, A. A., & Mirjalili, S. (2020). "Slime mould algorithm: A new method for stochastic optimization." *Future Generation Computer Systems*.
2.  **Physarum Model**: Jones, J. (2010). "Characteristics of pattern formation and evolution in approximations of Physarum transport networks." *Artificial Life*.

## 📄 许可证

本项目采用 MIT 许可证。详情请参阅 LICENSE 文件。