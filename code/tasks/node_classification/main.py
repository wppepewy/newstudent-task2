import argparse
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, Flickr
from torch_geometric.transforms import NormalizeFeatures
import time
import numpy as np

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.gcn import GCNForNodeClassification
from models.gat import GATForNodeClassification
from models.graphsage import GraphSAGEForNodeClassification
from models.gin import GINForNodeClassification
from utils.train_utils import train_node_classification, evaluate_node_classification


def main():
    parser = argparse.ArgumentParser(description='Node Classification')
    parser.add_argument('--dataset', type=str, default='cora', 
                       choices=['cora', 'citeseer', 'pubmed', 'flickr'],
                       help='Dataset name')
    parser.add_argument('--model', type=str, default='gcn',
                       choices=['gcn', 'gat', 'graphsage', 'gin'],
                       help='Model type')
    parser.add_argument('--hidden_channels', type=int, default=64,
                       help='Hidden channels')
    parser.add_argument('--num_layers', type=int, default=2,
                       help='Number of layers')
    parser.add_argument('--dropout', type=float, default=0.5,
                       help='Dropout rate')
    parser.add_argument('--lr', type=float, default=0.01,
                       help='Learning rate')
    parser.add_argument('--epochs', type=int, default=200,
                       help='Number of epochs')
    parser.add_argument('--use_sampling', action='store_true',
                       help='Use neighbor sampling')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for sampling')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device(args.device)
    print(f'Using device: {device}')
    
    # 加载数据集
    print(f'Loading dataset: {args.dataset}')
    if args.dataset in ['cora', 'citeseer', 'pubmed']:
        dataset = Planetoid(root='./data', name=args.dataset.capitalize(), 
                           transform=NormalizeFeatures())
    elif args.dataset == 'flickr':
        dataset = Flickr(root='./data', transform=NormalizeFeatures())
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')
    
    data = dataset[0].to(device)
    print(f'Dataset: {dataset}')
    print(f'Number of nodes: {data.num_nodes}')
    print(f'Number of edges: {data.num_edges}')
    print(f'Number of features: {data.num_features}')
    print(f'Number of classes: {dataset.num_classes}')
    
    # 创建模型
    if args.model == 'gcn':
        model = GCNForNodeClassification(
            in_channels=data.num_features,
            hidden_channels=args.hidden_channels,
            num_classes=dataset.num_classes,
            num_layers=args.num_layers,
            dropout=args.dropout
        )
    elif args.model == 'gat':
        model = GATForNodeClassification(
            in_channels=data.num_features,
            hidden_channels=args.hidden_channels,
            num_classes=dataset.num_classes,
            num_layers=args.num_layers,
            dropout=args.dropout
        )
    elif args.model == 'graphsage':
        model = GraphSAGEForNodeClassification(
            in_channels=data.num_features,
            hidden_channels=args.hidden_channels,
            num_classes=dataset.num_classes,
            num_layers=args.num_layers,
            dropout=args.dropout
        )
    elif args.model == 'gin':
        model = GINForNodeClassification(
            in_channels=data.num_features,
            hidden_channels=args.hidden_channels,
            num_classes=dataset.num_classes,
            num_layers=args.num_layers,
            dropout=args.dropout
        )
    else:
        raise ValueError(f'Unknown model: {args.model}')
    
    model = model.to(device)
    print(f'Model: {model}')
    
    # 创建优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
    
    # 训练模型
    print(f'Training {args.model} on {args.dataset}...')
    start_time = time.time()
    
    train_losses, val_accuracies = train_node_classification(
        model=model,
        data=data,
        optimizer=optimizer,
        device=device,
        epochs=args.epochs,
        use_sampling=args.use_sampling,
        batch_size=args.batch_size
    )
    
    training_time = time.time() - start_time
    print(f'Training completed in {training_time:.2f} seconds')
    
    # 评估模型
    print('Evaluating model...')
    model.eval()
    
    # 训练集准确率
    train_acc = evaluate_node_classification(model, data, data.train_mask, device)
    
    # 验证集准确率
    val_acc = evaluate_node_classification(model, data, data.val_mask, device)
    
    # 测试集准确率
    test_acc = evaluate_node_classification(model, data, data.test_mask, device)
    
    print(f'Final Results:')
    print(f'  Train Accuracy: {train_acc:.4f}')
    print(f'  Val Accuracy: {val_acc:.4f}')
    print(f'  Test Accuracy: {test_acc:.4f}')
    print(f'  Training Time: {training_time:.2f}s')
    
    # 保存结果
    results = {
        'dataset': args.dataset,
        'model': args.model,
        'hidden_channels': args.hidden_channels,
        'num_layers': args.num_layers,
        'dropout': args.dropout,
        'lr': args.lr,
        'epochs': args.epochs,
        'use_sampling': args.use_sampling,
        'batch_size': args.batch_size,
        'train_accuracy': train_acc,
        'val_accuracy': val_acc,
        'test_accuracy': test_acc,
        'training_time': training_time,
        'train_losses': train_losses,
        'val_accuracies': val_accuracies
    }
    
    # 保存模型
    torch.save(model.state_dict(), f'./models/{args.model}_{args.dataset}_node_classification.pth')
    
    # 保存结果
    import json
    with open(f'./results/{args.model}_{args.dataset}_node_classification_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f'Results saved to ./results/{args.model}_{args.dataset}_node_classification_results.json')


if __name__ == '__main__':
    main()
