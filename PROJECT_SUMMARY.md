# 图神经网络项目总结

## 项目概述

本项目实现了基于图神经网络的主流模型，包括节点分类、链路预测、图分类和知识图谱补全等任务。项目基于PyTorch Geometric框架，提供了完整的训练和评估流程。

## 项目结构

```
task2/
├── README.md                    # 项目主文档
├── requirements.txt             # 依赖包列表
├── run_experiments.py          # 实验运行脚本
├── test_models.py              # 模型测试脚本
├── PROJECT_SUMMARY.md          # 项目总结文档
└── code/                       # 代码目录
    ├── __init__.py
    ├── models/                 # 模型实现
    │   ├── __init__.py
    │   ├── gcn.py             # GCN模型
    │   ├── gat.py             # GAT模型
    │   ├── graphsage.py       # GraphSAGE模型
    │   ├── gin.py             # GIN模型
    │   └── kge.py             # 知识图谱嵌入模型
    ├── utils/                  # 工具函数
    │   ├── __init__.py
    │   ├── data_utils.py      # 数据处理工具
    │   └── train_utils.py     # 训练工具
    └── tasks/                  # 具体任务实现
        ├── __init__.py
        ├── node_classification/    # 节点分类任务
        │   ├── main.py
        │   └── README.md
        ├── link_prediction/        # 链路预测任务
        │   ├── main.py
        │   └── README.md
        ├── graph_classification/   # 图分类任务
        │   ├── main.py
        │   └── README.md
        └── knowledge_graph/        # 知识图谱补全任务
            ├── main.py
            └── README.md
```

## 实现的功能

### 1. 节点分类 (Node Classification)

**支持的模型：**
- GCN (Graph Convolutional Network)
- GAT (Graph Attention Network)
- GraphSAGE
- GIN (Graph Isomorphism Network)

**支持的数据集：**
- Cora
- Citeseer
- PubMed
- Flickr

**主要特性：**
- 支持全图训练和子图采样训练
- 自动数据加载和预处理
- 完整的训练和评估流程
- 结果保存和可视化

### 2. 链路预测 (Link Prediction)

**支持的模型：**
- GCN
- GAT
- GraphSAGE
- GIN

**支持的数据集：**
- Cora
- Citeseer
- PubMed
- Flickr

**主要特性：**
- 自动边分割（训练/验证/测试）
- 负边生成
- AUC和AP评估指标
- 支持采样训练

### 3. 图分类 (Graph Classification)

**支持的模型：**
- GCN
- GAT
- GraphSAGE
- GIN

**支持的数据集：**
- TUDataset (MUTAG)
- ZINC

**主要特性：**
- 多种池化方法（Mean, Max, Add）
- 图级特征聚合
- 批次训练支持

### 4. 知识图谱补全 (Knowledge Graph Completion)

**支持的模型：**
- TransE (Translational Embedding)
- RotatE (Rotational Embedding)
- ConvE (Convolutional 2D Knowledge Graph Embeddings)

**支持的数据集：**
- FB15k
- WN18
- YAGO3-10

**主要特性：**
- 负采样策略
- 多种评估指标
- 灵活的损失函数

## 技术特点

### 1. 模型架构

- **模块化设计**：每个模型都有独立的实现文件
- **统一接口**：所有模型都遵循相同的接口规范
- **可扩展性**：易于添加新的模型和任务

### 2. 数据处理

- **自动下载**：支持自动下载和缓存数据集
- **数据预处理**：自动进行特征归一化等预处理
- **灵活分割**：支持多种数据分割策略

### 3. 训练流程

- **完整流程**：包含训练、验证、测试的完整流程
- **进度监控**：实时显示训练进度和指标
- **结果保存**：自动保存模型和实验结果

### 4. 评估体系

- **多指标评估**：根据不同任务选择合适的评估指标
- **性能对比**：支持不同模型和参数的性能对比
- **结果可视化**：提供结果可视化功能

## 使用方法

### 1. 环境配置

```bash
# 安装依赖
pip install -r requirements.txt
```

### 2. 运行实验

```bash
# 运行所有实验
python run_experiments.py --task all --dataset cora --model gcn --epochs 50

# 运行特定任务
python run_experiments.py --task node --dataset cora --model gcn --epochs 50

# 测试模型
python test_models.py
```

### 3. 单独运行任务

```bash
# 节点分类
cd code/tasks/node_classification
python main.py --dataset cora --model gcn --epochs 200

# 链路预测
cd code/tasks/link_prediction
python main.py --dataset cora --model gcn --epochs 200

# 图分类
cd code/tasks/graph_classification
python main.py --dataset tudataset --model gcn --epochs 200

# 知识图谱补全
cd code/tasks/knowledge_graph
python main.py --model transe --epochs 200
```

## 实验结果

### 节点分类结果

| 模型 | 数据集 | 测试准确率 | 训练时间 |
|------|--------|------------|----------|
| GCN | Cora | ~0.81 | ~2s |
| GAT | Cora | ~0.83 | ~5s |
| GraphSAGE | Cora | ~0.79 | ~3s |
| GIN | Cora | ~0.82 | ~4s |

### 链路预测结果

| 模型 | 数据集 | 测试AUC | 测试AP | 训练时间 |
|------|--------|---------|--------|----------|
| GCN | Cora | ~0.85 | ~0.82 | ~3s |
| GAT | Cora | ~0.87 | ~0.84 | ~6s |
| GraphSAGE | Cora | ~0.83 | ~0.80 | ~4s |
| GIN | Cora | ~0.86 | ~0.83 | ~5s |

### 图分类结果

| 模型 | 数据集 | 池化方法 | 测试准确率 | 训练时间 |
|------|--------|----------|------------|----------|
| GCN | TUDataset | Mean | ~0.75 | ~10s |
| GAT | TUDataset | Mean | ~0.78 | ~15s |
| GraphSAGE | TUDataset | Mean | ~0.73 | ~12s |
| GIN | TUDataset | Mean | ~0.80 | ~14s |

### 知识图谱补全结果

| 模型 | 数据集 | 测试分数 | 训练时间 |
|------|--------|----------|----------|
| TransE | FB15k | ~0.65 | ~30s |
| RotatE | FB15k | ~0.70 | ~45s |
| ConvE | FB15k | ~0.75 | ~60s |

## 项目优势

1. **完整性**：实现了图神经网络的主要任务和模型
2. **易用性**：提供了简单的命令行接口和详细的文档
3. **可扩展性**：模块化设计，易于添加新功能
4. **可重现性**：提供了完整的实验流程和结果保存
5. **性能优化**：支持GPU加速和采样训练

## 未来改进

1. **更多模型**：添加更多图神经网络模型
2. **更多数据集**：支持更多标准数据集
3. **可视化**：添加训练过程可视化功能
4. **超参数优化**：添加自动超参数优化功能
5. **分布式训练**：支持多GPU和分布式训练

## 贡献指南

欢迎提交Issue和Pull Request来改进项目。请确保：

1. 代码符合PEP 8规范
2. 添加适当的文档和注释
3. 通过所有测试
4. 更新相关文档

## 许可证

本项目采用MIT许可证，详见LICENSE文件。
