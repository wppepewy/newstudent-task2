import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GAT(nn.Module):
    """
    Graph Attention Network (GAT) 模型
    """
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, 
                 heads=8, dropout=0.5, concat=True):
        super(GAT, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.heads = heads
        self.concat = concat
        
        # 创建GAT层
        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(GATConv(in_channels, out_channels, heads=heads, 
                                    dropout=dropout, concat=concat))
        else:
            self.convs.append(GATConv(in_channels, hidden_channels // heads, 
                                    heads=heads, dropout=dropout, concat=concat))
            for _ in range(num_layers - 2):
                self.convs.append(GATConv(hidden_channels, hidden_channels // heads, 
                                        heads=heads, dropout=dropout, concat=concat))
            self.convs.append(GATConv(hidden_channels, out_channels, heads=1, 
                                    dropout=dropout, concat=False))
    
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


class GATForNodeClassification(GAT):
    """
    用于节点分类的GAT模型
    """
    def __init__(self, in_channels, hidden_channels, num_classes, num_layers=2, 
                 heads=8, dropout=0.5, concat=True):
        super(GATForNodeClassification, self).__init__(
            in_channels, hidden_channels, num_classes, num_layers, heads, dropout, concat
        )
    
    def forward(self, x, edge_index):
        return super().forward(x, edge_index)


class GATForLinkPrediction(GAT):
    """
    用于链路预测的GAT模型
    """
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, 
                 heads=8, dropout=0.5, concat=True):
        super(GATForLinkPrediction, self).__init__(
            in_channels, hidden_channels, out_channels, num_layers, heads, dropout, concat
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


class GATForGraphClassification(GAT):
    """
    用于图分类的GAT模型
    """
    def __init__(self, in_channels, hidden_channels, num_classes, num_layers=2, 
                 heads=8, dropout=0.5, concat=True):
        super(GATForGraphClassification, self).__init__(
            in_channels, hidden_channels, hidden_channels, num_layers, heads, dropout, concat
        )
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
            from torch_geometric.nn import global_mean_pool
            x = global_mean_pool(x, batch)
        else:
            x = x.mean(dim=0, keepdim=True)
        
        # 分类
        x = self.classifier(x)
        return x
