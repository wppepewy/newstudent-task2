# 链路预测任务

本任务实现了基于GNN主流模型的链路预测功能。

## 支持的模型

- GCN (Graph Convolutional Network)
- GAT (Graph Attention Network)
- GraphSAGE
- GIN (Graph Isomorphism Network)

## 支持的数据集

- Cora
- Citeseer
- PubMed
- Flickr

## 运行方法

### 基本用法

```bash
# 使用GCN模型在Cora数据集上进行链路预测
python main.py --dataset cora --model gcn --epochs 200

# 使用GAT模型在Citeseer数据集上进行链路预测
python main.py --dataset citeseer --model gat --epochs 200

# 使用GraphSAGE模型在Flickr数据集上进行链路预测
python main.py --dataset flickr --model graphsage --epochs 200

# 使用GIN模型在Cora数据集上进行链路预测
python main.py --dataset cora --model gin --epochs 200
```

### 高级参数

```bash
# 使用邻居采样训练
python main.py --dataset cora --model gcn --use_sampling --batch_size 32

# 自定义模型参数
python main.py --dataset cora --model gcn --hidden_channels 128 --num_layers 3 --dropout 0.3 --lr 0.005

# 指定设备
python main.py --dataset cora --model gcn --device cuda
```

## 参数说明

- `--dataset`: 数据集名称 (cora, citeseer, pubmed, flickr)
- `--model`: 模型类型 (gcn, gat, graphsage, gin)
- `--hidden_channels`: 隐藏层维度 (默认: 64)
- `--num_layers`: 网络层数 (默认: 2)
- `--dropout`: Dropout率 (默认: 0.5)
- `--lr`: 学习率 (默认: 0.01)
- `--epochs`: 训练轮数 (默认: 200)
- `--use_sampling`: 是否使用邻居采样
- `--batch_size`: 批次大小 (默认: 32)
- `--device`: 设备 (cuda/cpu)

## 输出结果

训练完成后，程序会输出：

1. 训练损失曲线
2. 验证AUC曲线
3. 最终测试AUC和AP
4. 训练时间

结果会保存在 `./results/` 目录下，模型会保存在 `./models/` 目录下。

## 实验结果

| 模型 | 数据集 | 测试AUC | 测试AP | 训练时间 |
|------|--------|---------|--------|----------|
| GCN | Cora | ~0.85 | ~0.82 | ~3s |
| GAT | Cora | ~0.87 | ~0.84 | ~6s |
| GraphSAGE | Cora | ~0.83 | ~0.80 | ~4s |
| GIN | Cora | ~0.86 | ~0.83 | ~5s |

*注：实际结果可能因硬件配置和随机种子而异*

## 评估指标

- **AUC (Area Under Curve)**: 接收者操作特征曲线下的面积，用于评估二分类模型的性能
- **AP (Average Precision)**: 平均精度，用于评估排序任务的性能

## 数据分割

- 训练集：85%的边
- 验证集：5%的边
- 测试集：10%的边

负边通过随机采样生成，数量与正边相等。
