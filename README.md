# 图神经网络-Beginner

本项目实现了基于图神经网络的主流模型，包括节点分类、链路预测、图分类和知识图谱补全等任务。

## 项目结构

```
task2/
├── data/                    # 数据集文件夹
├── code/                    # 代码文件夹
│   ├── models/             # 模型实现
│   ├── utils/              # 工具函数
│   └── tasks/              # 具体任务实现
├── requirements.txt         # 依赖包
└── README.md               # 项目说明
```

## 任务列表

### 任务一：节点分类 (Node Classification)
- 实现基于GNN主流模型(GCN, GAT, GraphSAGE, GIN)的节点分类
- 使用Cora, Citeseer, Flickr数据集
- 支持子图采样训练和全图训练对比

### 任务二：链路预测 (Link Prediction)
- 实现基于GNN主流模型的链路预测
- 使用Cora, Citeseer, Flickr数据集
- 支持子图采样训练和全图训练对比

### 任务三：图分类 (Graph Classification)
- 实现基于GNN主流模型的图分类
- 使用TUDataset, ZINC数据集
- 分析不同池化方法的影响

### 任务四：知识图谱补全 (Knowledge Graph Completion)
- 实现TransE, RotatE, ConvE模型
- 支持知识图谱补全任务

## 环境要求

- Python 3.8+
- PyTorch 1.12+
- PyTorch Geometric 2.0+
- DGL 1.0+
- NetworkX
- NumPy
- SciPy

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行说明

### 任务一：节点分类
```bash
cd code/tasks/node_classification
python main.py --dataset cora --model gcn --epochs 200
```

### 任务二：链路预测
```bash
cd code/tasks/link_prediction
python main.py --dataset cora --model gcn --epochs 200
```

### 任务三：图分类
```bash
cd code/tasks/graph_classification
python main.py --dataset tudataset --model gcn --epochs 200
```

### 任务四：知识图谱补全
```bash
cd code/tasks/knowledge_graph
python main.py --dataset fb15k --model transe --epochs 200
```

## 模型支持

- **GCN**: Graph Convolutional Network
- **GAT**: Graph Attention Network
- **GraphSAGE**: GraphSAGE
- **GIN**: Graph Isomorphism Network
- **TransE**: Translational Embedding
- **RotatE**: Rotational Embedding
- **ConvE**: Convolutional 2D Knowledge Graph Embeddings

## 数据集

- **节点分类/链路预测**: Cora, Citeseer, Flickr
- **图分类**: TUDataset, ZINC
- **知识图谱**: FB15k, WN18, YAGO3-10

## 实验结果

详细的实验结果和性能对比请参考各任务文件夹中的README文件。
