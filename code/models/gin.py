import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool, global_mean_pool, global_max_pool


class GIN(nn.Module):
    """
    Graph Isomorphism Network (GIN) 模型
    """
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super(GIN, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        
        # 创建GIN层
        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(GINConv(nn.Sequential(
                nn.Linear(in_channels, out_channels),
                nn.ReLU(),
                nn.Linear(out_channels, out_channels)
            )))
        else:
            self.convs.append(GINConv(nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels)
            )))
            for _ in range(num_layers - 2):
                self.convs.append(GINConv(nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels),
                    nn.ReLU(),
                    nn.Linear(hidden_channels, hidden_channels)
                )))
            self.convs.append(GINConv(nn.Sequential(
                nn.Linear(hidden_channels, out_channels),
                nn.ReLU(),
                nn.Linear(out_channels, out_channels)
            )))
    
    def forward(self, x, edge_index):
        """
        前向传播
        Args:
            x: 节点特征 [N, in_channels]
            edge_index: 边索引 [2, E]
        Returns:
            x: 输出特征 [N, out_channels]
        """
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class GINForNodeClassification(GIN):
    """
    用于节点分类的GIN模型
    """
    def __init__(self, in_channels, hidden_channels, num_classes, num_layers=2, dropout=0.5):
        super(GINForNodeClassification, self).__init__(
            in_channels, hidden_channels, num_classes, num_layers, dropout
        )
    
    def forward(self, x, edge_index):
        return super().forward(x, edge_index)


class GINForLinkPrediction(GIN):
    """
    用于链路预测的GIN模型
    """
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super(GINForLinkPrediction, self).__init__(
            in_channels, hidden_channels, out_channels, num_layers, dropout
        )
    
    def forward(self, x, edge_index):
        return super().forward(x, edge_index)
    
    def decode(self, z, edge_label_index):
        """
        解码边预测
        Args:
            z: 节点嵌入 [N, out_channels]
            edge_label_index: 边标签索引 [2, E]
        Returns:
            edge_pred: 边预测分数 [E]
        """
        return (z[edge_label_index[0]] * z[edge_label_index[1]]).sum(dim=-1)


class GINForGraphClassification(GIN):
    """
    用于图分类的GIN模型
    """
    def __init__(self, in_channels, hidden_channels, num_classes, num_layers=2, dropout=0.5, 
                 pooling='mean'):
        super(GINForGraphClassification, self).__init__(
            in_channels, hidden_channels, hidden_channels, num_layers, dropout
        )
        self.pooling = pooling
        self.classifier = nn.Linear(hidden_channels, num_classes)
    
    def forward(self, x, edge_index, batch=None):
        """
        前向传播
        Args:
            x: 节点特征 [N, in_channels]
            edge_index: 边索引 [2, E]
            batch: 批次索引 [N]
        Returns:
            x: 图级预测 [batch_size, num_classes]
        """
        # 获取节点嵌入
        x = super().forward(x, edge_index)
        
        # 图级池化
        if batch is not None:
            if self.pooling == 'mean':
                x = global_mean_pool(x, batch)
            elif self.pooling == 'max':
                x = global_max_pool(x, batch)
            elif self.pooling == 'add':
                x = global_add_pool(x, batch)
            else:
                x = global_mean_pool(x, batch)
        else:
            if self.pooling == 'mean':
                x = x.mean(dim=0, keepdim=True)
            elif self.pooling == 'max':
                x = x.max(dim=0, keepdim=True)[0]
            elif self.pooling == 'add':
                x = x.sum(dim=0, keepdim=True)
            else:
                x = x.mean(dim=0, keepdim=True)
        
        # 分类
        x = self.classifier(x)
        return x
