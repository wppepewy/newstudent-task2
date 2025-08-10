import torch
import torch.nn.functional as F
from torch_geometric.loader import NeighborSampler
import time
import numpy as np
from tqdm import tqdm


def train_node_classification(model, data, optimizer, device, epochs=200, 
                            use_sampling=False, batch_size=32):
    """
    训练节点分类模型
    Args:
        model: 模型
        data: 数据
        optimizer: 优化器
        device: 设备
        epochs: 训练轮数
        use_sampling: 是否使用采样
        batch_size: 批次大小
    Returns:
        train_losses: 训练损失
        val_accuracies: 验证准确率
    """
    model.train()
    train_losses = []
    val_accuracies = []
    
    if use_sampling:
        # 使用邻居采样
        train_loader = NeighborSampler(
            data.edge_index, node_idx=data.train_mask,
            sizes=[25, 10], batch_size=batch_size, shuffle=True
        )
    
    for epoch in tqdm(range(epochs), desc="Training"):
        model.train()
        optimizer.zero_grad()
        
        if use_sampling:
            # 采样训练
            total_loss = 0
            for batch_size, n_id, adjs in train_loader:
                adjs = [adj.to(device) for adj in adjs]
                optimizer.zero_grad()
                
                out = model(data.x[n_id].to(device), adjs)
                loss = F.cross_entropy(out, data.y[n_id[:batch_size]].to(device))
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            train_loss = total_loss / len(train_loader)
        else:
            # 全图训练
            out = model(data.x.to(device), data.edge_index.to(device))
            loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask].to(device))
            loss.backward()
            optimizer.step()
            train_loss = loss.item()
        
        train_losses.append(train_loss)
        
        # 验证
        if epoch % 10 == 0:
            val_acc = evaluate_node_classification(model, data, data.val_mask, device)
            val_accuracies.append(val_acc)
            print(f'Epoch {epoch:03d}, Loss: {train_loss:.4f}, Val Acc: {val_acc:.4f}')
    
    return train_losses, val_accuracies


def train_link_prediction(model, data, optimizer, device, epochs=200, 
                         use_sampling=False, batch_size=32):
    """
    训练链路预测模型
    Args:
        model: 模型
        data: 数据
        optimizer: 优化器
        device: 设备
        epochs: 训练轮数
        use_sampling: 是否使用采样
        batch_size: 批次大小
    Returns:
        train_losses: 训练损失
        val_aucs: 验证AUC
    """
    model.train()
    train_losses = []
    val_aucs = []
    
    # 创建负边
    neg_edge_index = create_negative_edges(data, data.edge_index.size(1))
    
    if use_sampling:
        # 使用邻居采样
        train_loader = NeighborSampler(
            data.edge_index, node_idx=None,
            sizes=[25, 10], batch_size=batch_size, shuffle=True
        )
    
    for epoch in tqdm(range(epochs), desc="Training"):
        model.train()
        optimizer.zero_grad()
        
        if use_sampling:
            # 采样训练
            total_loss = 0
            for batch_size, n_id, adjs in train_loader:
                adjs = [adj.to(device) for adj in adjs]
                optimizer.zero_grad()
                
                z = model(data.x[n_id].to(device), adjs)
                pos_score = model.decode(z, data.edge_index.to(device))
                neg_score = model.decode(z, neg_edge_index.to(device))
                
                pos_loss = -F.logsigmoid(pos_score).mean()
                neg_loss = -F.logsigmoid(-neg_score).mean()
                loss = pos_loss + neg_loss
                
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            train_loss = total_loss / len(train_loader)
        else:
            # 全图训练
            z = model(data.x.to(device), data.edge_index.to(device))
            pos_score = model.decode(z, data.edge_index.to(device))
            neg_score = model.decode(z, neg_edge_index.to(device))
            
            pos_loss = -F.logsigmoid(pos_score).mean()
            neg_loss = -F.logsigmoid(-neg_score).mean()
            loss = pos_loss + neg_loss
            
            loss.backward()
            optimizer.step()
            train_loss = loss.item()
        
        train_losses.append(train_loss)
        
        # 验证
        if epoch % 10 == 0:
            val_auc, val_ap = evaluate_link_prediction(model, data, 
                                                     data.edge_index, neg_edge_index, device)
            val_aucs.append(val_auc)
            print(f'Epoch {epoch:03d}, Loss: {train_loss:.4f}, Val AUC: {val_auc:.4f}')
    
    return train_losses, val_aucs


def train_graph_classification(model, train_loader, val_loader, optimizer, device, epochs=200):
    """
    训练图分类模型
    Args:
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        optimizer: 优化器
        device: 设备
        epochs: 训练轮数
    Returns:
        train_losses: 训练损失
        val_accuracies: 验证准确率
    """
    model.train()
    train_losses = []
    val_accuracies = []
    
    for epoch in tqdm(range(epochs), desc="Training"):
        model.train()
        total_loss = 0
        
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            
            out = model(data.x, data.edge_index, data.batch)
            loss = F.cross_entropy(out, data.y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        train_loss = total_loss / len(train_loader)
        train_losses.append(train_loss)
        
        # 验证
        if epoch % 10 == 0:
            val_acc = evaluate_graph_classification(model, val_loader, device)
            val_accuracies.append(val_acc)
            print(f'Epoch {epoch:03d}, Loss: {train_loss:.4f}, Val Acc: {val_acc:.4f}')
    
    return train_losses, val_accuracies


def evaluate_node_classification(model, data, mask, device):
    """
    评估节点分类性能
    """
    model.eval()
    with torch.no_grad():
        out = model(data.x.to(device), data.edge_index.to(device))
        pred = out.argmax(dim=1)
        correct = pred[mask] == data.y[mask].to(device)
        accuracy = int(correct.sum()) / int(mask.sum())
    return accuracy


def evaluate_link_prediction(model, data, pos_edge_index, neg_edge_index, device):
    """
    评估链路预测性能
    """
    model.eval()
    with torch.no_grad():
        z = model(data.x.to(device), data.edge_index.to(device))
        pos_score = model.decode(z, pos_edge_index.to(device))
        neg_score = model.decode(z, neg_edge_index.to(device))
        
        from sklearn.metrics import roc_auc_score, average_precision_score
        
        y_true = torch.cat([torch.ones(pos_score.size(0)), torch.zeros(neg_score.size(0))])
        y_score = torch.cat([pos_score, neg_score])
        
        auc = roc_auc_score(y_true.cpu().numpy(), y_score.cpu().numpy())
        ap = average_precision_score(y_true.cpu().numpy(), y_score.cpu().numpy())
        
    return auc, ap


def evaluate_graph_classification(model, data_loader, device):
    """
    评估图分类性能
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data in data_loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.batch)
            pred = out.argmax(dim=1)
            correct += int((pred == data.y).sum())
            total += int(data.y.size(0))
    
    accuracy = correct / total
    return accuracy


def create_negative_edges(data, num_neg_edges):
    """
    创建负边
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
