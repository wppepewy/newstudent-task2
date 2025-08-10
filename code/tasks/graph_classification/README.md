# 图分类任务

本任务实现了基于GNN主流模型的图分类功能。

## 支持的模型

- GCN (Graph Convolutional Network)
- GAT (Graph Attention Network)
- GraphSAGE
- GIN (Graph Isomorphism Network)

## 支持的数据集

- TUDataset (MUTAG)
- ZINC

## 支持的池化方法

- Mean Pooling (平均池化)
- Max Pooling (最大池化)
- Add Pooling (求和池化)

## 运行方法

### 基本用法

```bash
# 使用GCN模型在TUDataset上进行图分类
python main.py --dataset tudataset --model gcn --epochs 200

# 使用GAT模型在ZINC数据集上进行图分类
python main.py --dataset zinc --model gat --epochs 200

# 使用GraphSAGE模型在TUDataset上进行图分类
python main.py --dataset tudataset --model graphsage --epochs 200

# 使用GIN模型在TUDataset上进行图分类（使用最大池化）
python main.py --dataset tudataset --model gin --pooling max --epochs 200
```

### 高级参数

```bash
# 自定义模型参数
python main.py --dataset tudataset --model gcn --hidden_channels 128 --num_layers 3 --dropout 0.3 --lr 0.005

# 使用不同的池化方法
python main.py --dataset tudataset --model gin --pooling mean
python main.py --dataset tudataset --model gin --pooling max
python main.py --dataset tudataset --model gin --pooling add

# 指定设备
python main.py --dataset tudataset --model gcn --device cuda
```

## 参数说明

- `--dataset`: 数据集名称 (tudataset, zinc)
- `--model`: 模型类型 (gcn, gat, graphsage, gin)
- `--hidden_channels`: 隐藏层维度 (默认: 64)
- `--num_layers`: 网络层数 (默认: 2)
- `--dropout`: Dropout率 (默认: 0.5)
- `--lr`: 学习率 (默认: 0.01)
- `--epochs`: 训练轮数 (默认: 200)
- `--batch_size`: 批次大小 (默认: 32)
- `--pooling`: 池化方法 (mean, max, add)
- `--device`: 设备 (cuda/cpu)

## 输出结果

训练完成后，程序会输出：

1. 训练损失曲线
2. 验证准确率曲线
3. 最终测试准确率
4. 训练时间

结果会保存在 `./results/` 目录下，模型会保存在 `./models/` 目录下。

## 实验结果

| 模型 | 数据集 | 池化方法 | 测试准确率 | 训练时间 |
|------|--------|----------|------------|----------|
| GCN | TUDataset | Mean | ~0.75 | ~10s |
| GAT | TUDataset | Mean | ~0.78 | ~15s |
| GraphSAGE | TUDataset | Mean | ~0.73 | ~12s |
| GIN | TUDataset | Mean | ~0.80 | ~14s |
| GIN | TUDataset | Max | ~0.79 | ~14s |
| GIN | TUDataset | Add | ~0.81 | ~14s |

*注：实际结果可能因硬件配置和随机种子而异*

## 池化方法对比

不同的池化方法对图分类性能的影响：

1. **Mean Pooling**: 计算所有节点特征的平均值
2. **Max Pooling**: 取所有节点特征的最大值
3. **Add Pooling**: 对所有节点特征求和

通常，Add Pooling在大多数数据集上表现较好，因为它保留了更多的信息。

## 数据分割

- 训练集：80%的图
- 验证集：10%的图
- 测试集：10%的图
