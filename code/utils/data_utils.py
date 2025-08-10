import torch
import torch_geometric
from torch_geometric.datasets import Planetoid, Flickr, TUDataset, ZINC
from torch_geometric.data import DataLoader
from torch_geometric.transforms import NormalizeFeatures
import numpy as np
import os


def load_dataset(dataset_name, root='./data'):
    """
    加载数据集
    Args:
        dataset_name: 数据集名称 ('cora', 'citeseer', 'flickr', 'tudataset', 'zinc')
        root: 数据根目录
    Returns:
        dataset: 数据集对象
    """
    if dataset_name.lower() in ['cora', 'citeseer', 'pubmed']:
        dataset = Planetoid(root=root, name=dataset_name.capitalize(), 
                           transform=NormalizeFeatures())
    elif dataset_name.lower() == 'flickr':
        dataset = Flickr(root=root, transform=NormalizeFeatures())
    elif dataset_name.lower() == 'tudataset':
        dataset = TUDataset(root=root, name='MUTAG')
    elif dataset_name.lower() == 'zinc':
        dataset = ZINC(root=root)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return dataset


def split_edges(data, val_ratio=0.05, test_ratio=0.1):
    """
    分割边用于链路预测
    Args:
        data: 图数据
        val_ratio: 验证集比例
        test_ratio: 测试集比例
    Returns:
        train_data, val_data, test_data: 分割后的数据
    """
    num_edges = data.edge_index.size(1)
    num_val = int(num_edges * val_ratio)
    num_test = int(num_edges * test_ratio)
    
    # 随机打乱边
    perm = torch.randperm(num_edges)
    edge_index = data.edge_index[:, perm]
    
    # 分割边
    val_edges = edge_index[:, :num_val]
    test_edges = edge_index[:, num_val:num_val + num_test]
    train_edges = edge_index[:, num_val + num_test:]
    
    # 创建新的数据对象
    train_data = data.clone()
    train_data.edge_index = train_edges
    
    val_data = data.clone()
    val_data.edge_index = val_edges
    
    test_data = data.clone()
    test_data.edge_index = test_edges
    
    return train_data, val_data, test_data


def create_negative_edges(data, num_neg_edges):
    """
    创建负边用于链路预测
    Args:
        data: 图数据
        num_neg_edges: 负边数量
    Returns:
        neg_edge_index: 负边索引
    """
    num_nodes = data.num_nodes
    edge_index = data.edge_index
    
    # 创建所有可能的边
    all_edges = torch.combinations(torch.arange(num_nodes), r=2).t()
    
    # 移除已存在的边
    existing_edges = set()
    for i in range(edge_index.size(1)):
        edge = tuple(sorted(edge_index[:, i].tolist()))
        existing_edges.add(edge)
    
    # 过滤掉已存在的边
    neg_edges = []
    for i in range(all_edges.size(1)):
        edge = tuple(sorted(all_edges[:, i].tolist()))
        if edge not in existing_edges:
            neg_edges.append(all_edges[:, i])
            if len(neg_edges) >= num_neg_edges:
                break
    
    if len(neg_edges) < num_neg_edges:
        # 如果负边不够，随机生成
        while len(neg_edges) < num_neg_edges:
            src = torch.randint(0, num_nodes, (1,))
            dst = torch.randint(0, num_nodes, (1,))
            if src != dst:
                edge = tuple(sorted([src.item(), dst.item()]))
                if edge not in existing_edges:
                    neg_edges.append(torch.tensor([src.item(), dst.item()]))
                    existing_edges.add(edge)
    
    neg_edge_index = torch.stack(neg_edges[:num_neg_edges], dim=1)
    return neg_edge_index


def get_data_loader(dataset, batch_size=32, shuffle=True):
    """
    获取数据加载器
    Args:
        dataset: 数据集
        batch_size: 批次大小
        shuffle: 是否打乱
    Returns:
        data_loader: 数据加载器
    """
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate_node_classification(model, data, mask):
    """
    评估节点分类性能
    Args:
        model: 模型
        data: 数据
        mask: 评估掩码
    Returns:
        accuracy: 准确率
    """
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)
        correct = pred[mask] == data.y[mask]
        accuracy = int(correct.sum()) / int(mask.sum())
    return accuracy


def evaluate_link_prediction(model, data, pos_edge_index, neg_edge_index):
    """
    评估链路预测性能
    Args:
        model: 模型
        data: 数据
        pos_edge_index: 正边索引
        neg_edge_index: 负边索引
    Returns:
        auc: AUC分数
        ap: AP分数
    """
    model.eval()
    with torch.no_grad():
        z = model(data.x, data.edge_index)
        
        # 计算正边和负边的分数
        pos_score = model.decode(z, pos_edge_index)
        neg_score = model.decode(z, neg_edge_index)
        
        # 计算AUC和AP
        from sklearn.metrics import roc_auc_score, average_precision_score
        
        y_true = torch.cat([torch.ones(pos_score.size(0)), torch.zeros(neg_score.size(0))])
        y_score = torch.cat([pos_score, neg_score])
        
        auc = roc_auc_score(y_true.cpu().numpy(), y_score.cpu().numpy())
        ap = average_precision_score(y_true.cpu().numpy(), y_score.cpu().numpy())
        
    return auc, ap


def evaluate_graph_classification(model, data_loader):
    """
    评估图分类性能
    Args:
        model: 模型
        data_loader: 数据加载器
    Returns:
        accuracy: 准确率
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data in data_loader:
            out = model(data.x, data.edge_index, data.batch)
            pred = out.argmax(dim=1)
            correct += int((pred == data.y).sum())
            total += int(data.y.size(0))
    
    accuracy = correct / total
    return accuracy
