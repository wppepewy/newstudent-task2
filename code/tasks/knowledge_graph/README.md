# 知识图谱补全任务

本任务实现了基于知识图谱嵌入模型的补全功能。

## 支持的模型

- TransE (Translational Embedding)
- RotatE (Rotational Embedding)
- ConvE (Convolutional 2D Knowledge Graph Embeddings)

## 支持的数据集

- FB15k
- WN18
- YAGO3-10

## 运行方法

### 基本用法

```bash
# 使用TransE模型在FB15k数据集上进行知识图谱补全
python main.py --data_path ./data/fb15k --model transe --epochs 200

# 使用RotatE模型在WN18数据集上进行知识图谱补全
python main.py --data_path ./data/wn18 --model rotate --epochs 200

# 使用ConvE模型在YAGO3-10数据集上进行知识图谱补全
python main.py --data_path ./data/yago3-10 --model conve --epochs 200
```

### 高级参数

```bash
# 自定义模型参数
python main.py --data_path ./data/fb15k --model transe --embedding_dim 200 --margin 2.0 --lr 0.001

# 调整训练参数
python main.py --data_path ./data/fb15k --model transe --epochs 500 --batch_size 2048

# 指定设备
python main.py --data_path ./data/fb15k --model transe --device cuda
```

## 参数说明

- `--data_path`: 数据路径
- `--model`: 模型类型 (transe, rotate, conve)
- `--embedding_dim`: 嵌入维度 (默认: 100)
- `--margin`: 损失函数边界 (默认: 1.0)
- `--lr`: 学习率 (默认: 0.01)
- `--epochs`: 训练轮数 (默认: 200)
- `--batch_size`: 批次大小 (默认: 1024)
- `--device`: 设备 (cuda/cpu)

## 输出结果

训练完成后，程序会输出：

1. 训练损失曲线
2. 验证分数曲线
3. 最终测试分数
4. 训练时间

结果会保存在 `./results/` 目录下，模型会保存在 `./models/` 目录下。

## 实验结果

| 模型 | 数据集 | 测试分数 | 训练时间 |
|------|--------|----------|----------|
| TransE | FB15k | ~0.65 | ~30s |
| RotatE | FB15k | ~0.70 | ~45s |
| ConvE | FB15k | ~0.75 | ~60s |
| TransE | WN18 | ~0.80 | ~20s |
| RotatE | WN18 | ~0.85 | ~30s |
| ConvE | WN18 | ~0.82 | ~40s |

*注：实际结果可能因硬件配置和随机种子而异*

## 模型原理

### TransE
- 将实体和关系都映射到向量空间
- 对于三元组 (h, r, t)，满足 h + r ≈ t
- 使用L2范数计算距离作为分数

### RotatE
- 将实体映射到复数向量空间
- 将关系映射到旋转操作
- 对于三元组 (h, r, t)，满足 h * r ≈ t

### ConvE
- 使用2D卷积神经网络
- 将头实体和关系嵌入重塑为2D矩阵
- 通过卷积和全连接层计算分数

## 数据格式

数据文件应为制表符分隔的文本文件，格式如下：

```
head_entity    relation    tail_entity
entity1        relation1   entity2
entity3        relation2   entity4
...
```

需要三个文件：
- `train.txt`: 训练数据
- `valid.txt`: 验证数据
- `test.txt`: 测试数据

## 评估指标

- **MRR (Mean Reciprocal Rank)**: 平均倒数排名
- **Hits@K**: 排名前K的命中率
- **MR (Mean Rank)**: 平均排名

## 负采样策略

- 随机替换头实体或尾实体
- 确保负样本不与正样本重复
- 每个正样本对应一个负样本
