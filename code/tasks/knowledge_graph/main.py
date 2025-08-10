import argparse
import torch
import torch.nn.functional as F
import numpy as np
import time
import os
import json
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.kge import KGEModel


def load_kge_data(data_path):
    """
    加载知识图谱数据
    Args:
        data_path: 数据路径
    Returns:
        train_triples: 训练三元组
        valid_triples: 验证三元组
        test_triples: 测试三元组
        entity2id: 实体到ID的映射
        relation2id: 关系到ID的映射
    """
    # 这里应该根据实际数据格式进行加载
    # 示例格式：假设数据是CSV格式，包含head,relation,tail三列
    
    train_triples = []
    valid_triples = []
    test_triples = []
    entity2id = {}
    relation2id = {}
    
    # 读取训练数据
    train_file = os.path.join(data_path, 'train.txt')
    if os.path.exists(train_file):
        with open(train_file, 'r', encoding='utf-8') as f:
            for line in f:
                head, relation, tail = line.strip().split('\t')
                if head not in entity2id:
                    entity2id[head] = len(entity2id)
                if tail not in entity2id:
                    entity2id[tail] = len(entity2id)
                if relation not in relation2id:
                    relation2id[relation] = len(relation2id)
                train_triples.append((entity2id[head], relation2id[relation], entity2id[tail]))
    
    # 读取验证数据
    valid_file = os.path.join(data_path, 'valid.txt')
    if os.path.exists(valid_file):
        with open(valid_file, 'r', encoding='utf-8') as f:
            for line in f:
                head, relation, tail = line.strip().split('\t')
                if head in entity2id and tail in entity2id and relation in relation2id:
                    valid_triples.append((entity2id[head], relation2id[relation], entity2id[tail]))
    
    # 读取测试数据
    test_file = os.path.join(data_path, 'test.txt')
    if os.path.exists(test_file):
        with open(test_file, 'r', encoding='utf-8') as f:
            for line in f:
                head, relation, tail = line.strip().split('\t')
                if head in entity2id and tail in entity2id and relation in relation2id:
                    test_triples.append((entity2id[head], relation2id[relation], entity2id[tail]))
    
    return train_triples, valid_triples, test_triples, entity2id, relation2id


def generate_negative_triples(pos_triples, num_entities, num_neg=1):
    """
    生成负三元组
    Args:
        pos_triples: 正三元组
        num_entities: 实体数量
        num_neg: 每个正三元组对应的负三元组数量
    Returns:
        neg_triples: 负三元组
    """
    neg_triples = []
    for head, relation, tail in pos_triples:
        for _ in range(num_neg):
            # 随机替换头实体或尾实体
            if np.random.random() < 0.5:
                # 替换头实体
                neg_head = np.random.randint(0, num_entities)
                while neg_head == head:
                    neg_head = np.random.randint(0, num_entities)
                neg_triples.append((neg_head, relation, tail))
            else:
                # 替换尾实体
                neg_tail = np.random.randint(0, num_entities)
                while neg_tail == tail:
                    neg_tail = np.random.randint(0, num_entities)
                neg_triples.append((head, relation, neg_tail))
    
    return neg_triples


def train_kge_model(model, train_triples, valid_triples, optimizer, device, epochs=200, batch_size=1024):
    """
    训练知识图谱补全模型
    Args:
        model: 模型
        train_triples: 训练三元组
        valid_triples: 验证三元组
        optimizer: 优化器
        device: 设备
        epochs: 训练轮数
        batch_size: 批次大小
    Returns:
        train_losses: 训练损失
        valid_scores: 验证分数
    """
    model.train()
    train_losses = []
    valid_scores = []
    
    num_triples = len(train_triples)
    num_batches = (num_triples + batch_size - 1) // batch_size
    
    for epoch in tqdm(range(epochs), desc="Training"):
        model.train()
        total_loss = 0
        
        # 生成负三元组
        neg_triples = generate_negative_triples(train_triples, model.model.num_entities)
        
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, num_triples)
            
            # 正三元组
            pos_batch = train_triples[start_idx:end_idx]
            pos_head = torch.tensor([t[0] for t in pos_batch], dtype=torch.long).to(device)
            pos_relation = torch.tensor([t[1] for t in pos_batch], dtype=torch.long).to(device)
            pos_tail = torch.tensor([t[2] for t in pos_batch], dtype=torch.long).to(device)
            
            # 负三元组
            neg_batch = neg_triples[start_idx:end_idx]
            neg_head = torch.tensor([t[0] for t in neg_batch], dtype=torch.long).to(device)
            neg_relation = torch.tensor([t[1] for t in neg_batch], dtype=torch.long).to(device)
            neg_tail = torch.tensor([t[2] for t in neg_batch], dtype=torch.long).to(device)
            
            optimizer.zero_grad()
            
            # 计算正负三元组分数
            pos_score = model(pos_head, pos_relation, pos_tail)
            neg_score = model(neg_head, neg_relation, neg_tail)
            
            # 计算损失
            margin = model.model.margin
            loss = torch.mean(F.relu(margin + pos_score - neg_score))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        train_losses.append(avg_loss)
        
        # 验证
        if epoch % 10 == 0:
            valid_score = evaluate_kge_model(model, valid_triples, device)
            valid_scores.append(valid_score)
            print(f'Epoch {epoch:03d}, Loss: {avg_loss:.4f}, Valid Score: {valid_score:.4f}')
    
    return train_losses, valid_scores


def evaluate_kge_model(model, test_triples, device):
    """
    评估知识图谱补全模型
    Args:
        model: 模型
        test_triples: 测试三元组
        device: 设备
    Returns:
        score: 评估分数
    """
    model.eval()
    total_score = 0
    
    with torch.no_grad():
        for head, relation, tail in test_triples:
            head_tensor = torch.tensor([head], dtype=torch.long).to(device)
            relation_tensor = torch.tensor([relation], dtype=torch.long).to(device)
            tail_tensor = torch.tensor([tail], dtype=torch.long).to(device)
            
            score = model.predict(head_tensor, relation_tensor, tail_tensor)
            total_score += score.item()
    
    return total_score / len(test_triples)


def main():
    parser = argparse.ArgumentParser(description='Knowledge Graph Completion')
    parser.add_argument('--data_path', type=str, default='./data/fb15k',
                       help='Data path')
    parser.add_argument('--model', type=str, default='transe',
                       choices=['transe', 'rotate', 'conve'],
                       help='Model type')
    parser.add_argument('--embedding_dim', type=int, default=100,
                       help='Embedding dimension')
    parser.add_argument('--margin', type=float, default=1.0,
                       help='Margin for loss function')
    parser.add_argument('--lr', type=float, default=0.01,
                       help='Learning rate')
    parser.add_argument('--epochs', type=int, default=200,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=1024,
                       help='Batch size')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device(args.device)
    print(f'Using device: {device}')
    
    # 加载数据
    print(f'Loading data from {args.data_path}...')
    train_triples, valid_triples, test_triples, entity2id, relation2id = load_kge_data(args.data_path)
    
    if not train_triples:
        print("No training data found. Please check the data path.")
        return
    
    print(f'Number of entities: {len(entity2id)}')
    print(f'Number of relations: {len(relation2id)}')
    print(f'Number of training triples: {len(train_triples)}')
    print(f'Number of validation triples: {len(valid_triples)}')
    print(f'Number of test triples: {len(test_triples)}')
    
    # 创建模型
    model = KGEModel(
        model_name=args.model,
        num_entities=len(entity2id),
        num_relations=len(relation2id),
        embedding_dim=args.embedding_dim,
        margin=args.margin
    )
    
    model = model.to(device)
    print(f'Model: {model}')
    
    # 创建优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # 训练模型
    print(f'Training {args.model}...')
    start_time = time.time()
    
    train_losses, valid_scores = train_kge_model(
        model=model,
        train_triples=train_triples,
        valid_triples=valid_triples,
        optimizer=optimizer,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    
    training_time = time.time() - start_time
    print(f'Training completed in {training_time:.2f} seconds')
    
    # 评估模型
    print('Evaluating model...')
    model.eval()
    
    # 测试集评估
    test_score = evaluate_kge_model(model, test_triples, device)
    
    print(f'Final Results:')
    print(f'  Test Score: {test_score:.4f}')
    print(f'  Training Time: {training_time:.2f}s')
    
    # 保存结果
    results = {
        'model': args.model,
        'embedding_dim': args.embedding_dim,
        'margin': args.margin,
        'lr': args.lr,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'test_score': test_score,
        'training_time': training_time,
        'train_losses': train_losses,
        'valid_scores': valid_scores
    }
    
    # 保存模型
    torch.save(model.state_dict(), f'./models/{args.model}_kge.pth')
    
    # 保存结果
    with open(f'./results/{args.model}_kge_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f'Results saved to ./results/{args.model}_kge_results.json')


if __name__ == '__main__':
    main()
