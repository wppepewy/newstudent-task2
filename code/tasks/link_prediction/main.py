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

from models.gcn import GCNForLinkPrediction
from models.gat import GATForLinkPrediction
from models.graphsage import GraphSAGEForLinkPrediction
from models.gin import GINForLinkPrediction
from utils.train_utils import train_link_prediction, evaluate_link_prediction
from utils.data_utils import split_edges, create_negative_edges


def main():
    parser = argparse.ArgumentParser(description='Link Prediction')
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
    
    # 分割边用于链路预测
    print('Splitting edges for link prediction...')
    train_data, val_data, test_data = split_edges(data, val_ratio=0.05, test_ratio=0.1)
    
    print(f'Training edges: {train_data.edge_index.size(1)}')
    print(f'Validation edges: {val_data.edge_index.size(1)}')
    print(f'Test edges: {test_data.edge_index.size(1)}')
    
    # 创建模型
    if args.model == 'gcn':
        model = GCNForLinkPrediction(
            in_channels=data.num_features,
            hidden_channels=args.hidden_channels,
            out_channels=args.hidden_channels,
            num_layers=args.num_layers,
            dropout=args.dropout
        )
    elif args.model == 'gat':
        model = GATForLinkPrediction(
            in_channels=data.num_features,
            hidden_channels=args.hidden_channels,
            out_channels=args.hidden_channels,
            num_layers=args.num_layers,
            dropout=args.dropout
        )
    elif args.model == 'graphsage':
        model = GraphSAGEForLinkPrediction(
            in_channels=data.num_features,
            hidden_channels=args.hidden_channels,
            out_channels=args.hidden_channels,
            num_layers=args.num_layers,
            dropout=args.dropout
        )
    elif args.model == 'gin':
        model = GINForLinkPrediction(
            in_channels=data.num_features,
            hidden_channels=args.hidden_channels,
            out_channels=args.hidden_channels,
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
    
    train_losses, val_aucs = train_link_prediction(
        model=model,
        data=train_data,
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
    
    # 创建负边用于评估
    val_neg_edges = create_negative_edges(val_data, val_data.edge_index.size(1))
    test_neg_edges = create_negative_edges(test_data, test_data.edge_index.size(1))
    
    # 验证集评估
    val_auc, val_ap = evaluate_link_prediction(model, val_data, 
                                             val_data.edge_index, val_neg_edges, device)
    
    # 测试集评估
    test_auc, test_ap = evaluate_link_prediction(model, test_data, 
                                               test_data.edge_index, test_neg_edges, device)
    
    print(f'Final Results:')
    print(f'  Val AUC: {val_auc:.4f}')
    print(f'  Val AP: {val_ap:.4f}')
    print(f'  Test AUC: {test_auc:.4f}')
    print(f'  Test AP: {test_ap:.4f}')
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
        'val_auc': val_auc,
        'val_ap': val_ap,
        'test_auc': test_auc,
        'test_ap': test_ap,
        'training_time': training_time,
        'train_losses': train_losses,
        'val_aucs': val_aucs
    }
    
    # 保存模型
    torch.save(model.state_dict(), f'./models/{args.model}_{args.dataset}_link_prediction.pth')
    
    # 保存结果
    import json
    with open(f'./results/{args.model}_{args.dataset}_link_prediction_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f'Results saved to ./results/{args.model}_{args.dataset}_link_prediction_results.json')


if __name__ == '__main__':
    main()
