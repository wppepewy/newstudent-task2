import argparse
import torch
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset, ZINC
from torch_geometric.data import DataLoader
import time
import numpy as np

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.gcn import GCNForGraphClassification
from models.gat import GATForGraphClassification
from models.graphsage import GraphSAGEForGraphClassification
from models.gin import GINForGraphClassification
from utils.train_utils import train_graph_classification, evaluate_graph_classification


def main():
    parser = argparse.ArgumentParser(description='Graph Classification')
    parser.add_argument('--dataset', type=str, default='tudataset', 
                       choices=['tudataset', 'zinc'],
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
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--pooling', type=str, default='mean',
                       choices=['mean', 'max', 'add'],
                       help='Pooling method')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device(args.device)
    print(f'Using device: {device}')
    
    # 加载数据集
    print(f'Loading dataset: {args.dataset}')
    if args.dataset == 'tudataset':
        dataset = TUDataset(root='./data', name='MUTAG')
    elif args.dataset == 'zinc':
        dataset = ZINC(root='./data')
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')
    
    print(f'Dataset: {dataset}')
    print(f'Number of graphs: {len(dataset)}')
    print(f'Number of features: {dataset.num_features}')
    print(f'Number of classes: {dataset.num_classes}')
    
    # 分割数据集
    dataset_size = len(dataset)
    train_size = int(0.8 * dataset_size)
    val_size = int(0.1 * dataset_size)
    test_size = dataset_size - train_size - val_size
    
    train_dataset = dataset[:train_size]
    val_dataset = dataset[train_size:train_size + val_size]
    test_dataset = dataset[train_size + val_size:]
    
    print(f'Train size: {len(train_dataset)}')
    print(f'Val size: {len(val_dataset)}')
    print(f'Test size: {len(test_dataset)}')
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # 创建模型
    if args.model == 'gcn':
        model = GCNForGraphClassification(
            in_channels=dataset.num_features,
            hidden_channels=args.hidden_channels,
            num_classes=dataset.num_classes,
            num_layers=args.num_layers,
            dropout=args.dropout
        )
    elif args.model == 'gat':
        model = GATForGraphClassification(
            in_channels=dataset.num_features,
            hidden_channels=args.hidden_channels,
            num_classes=dataset.num_classes,
            num_layers=args.num_layers,
            dropout=args.dropout
        )
    elif args.model == 'graphsage':
        model = GraphSAGEForGraphClassification(
            in_channels=dataset.num_features,
            hidden_channels=args.hidden_channels,
            num_classes=dataset.num_classes,
            num_layers=args.num_layers,
            dropout=args.dropout
        )
    elif args.model == 'gin':
        model = GINForGraphClassification(
            in_channels=dataset.num_features,
            hidden_channels=args.hidden_channels,
            num_classes=dataset.num_classes,
            num_layers=args.num_layers,
            dropout=args.dropout,
            pooling=args.pooling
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
    
    train_losses, val_accuracies = train_graph_classification(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        epochs=args.epochs
    )
    
    training_time = time.time() - start_time
    print(f'Training completed in {training_time:.2f} seconds')
    
    # 评估模型
    print('Evaluating model...')
    model.eval()
    
    # 训练集准确率
    train_acc = evaluate_graph_classification(model, train_loader, device)
    
    # 验证集准确率
    val_acc = evaluate_graph_classification(model, val_loader, device)
    
    # 测试集准确率
    test_acc = evaluate_graph_classification(model, test_loader, device)
    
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
        'batch_size': args.batch_size,
        'pooling': args.pooling,
        'train_accuracy': train_acc,
        'val_accuracy': val_acc,
        'test_accuracy': test_acc,
        'training_time': training_time,
        'train_losses': train_losses,
        'val_accuracies': val_accuracies
    }
    
    # 保存模型
    torch.save(model.state_dict(), f'./models/{args.model}_{args.dataset}_graph_classification.pth')
    
    # 保存结果
    import json
    with open(f'./results/{args.model}_{args.dataset}_graph_classification_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f'Results saved to ./results/{args.model}_{args.dataset}_graph_classification_results.json')


if __name__ == '__main__':
    main()
