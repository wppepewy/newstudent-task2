import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class TransE(nn.Module):
    """
    TransE模型：Translational Embedding
    """
    def __init__(self, num_entities, num_relations, embedding_dim=100, margin=1.0):
        super(TransE, self).__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin
        
        # 实体嵌入
        self.entity_embeddings = nn.Embedding(num_entities, embedding_dim)
        # 关系嵌入
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)
        
        # 初始化
        nn.init.xavier_uniform_(self.entity_embeddings.weight.data)
        nn.init.xavier_uniform_(self.relation_embeddings.weight.data)
        
        # 归一化实体嵌入
        self.entity_embeddings.weight.data = F.normalize(self.entity_embeddings.weight.data, p=2, dim=1)
    
    def forward(self, head, relation, tail):
        """
        前向传播
        Args:
            head: 头实体索引 [batch_size]
            relation: 关系索引 [batch_size]
            tail: 尾实体索引 [batch_size]
        Returns:
            score: 三元组分数 [batch_size]
        """
        head_emb = self.entity_embeddings(head)
        relation_emb = self.relation_embeddings(relation)
        tail_emb = self.entity_embeddings(tail)
        
        # TransE: h + r ≈ t
        score = head_emb + relation_emb - tail_emb
        score = torch.norm(score, p=2, dim=1)
        
        return score
    
    def predict(self, head, relation, tail):
        """
        预测三元组分数
        """
        return -self.forward(head, relation, tail)


class RotatE(nn.Module):
    """
    RotatE模型：Rotational Embedding
    """
    def __init__(self, num_entities, num_relations, embedding_dim=100, margin=1.0):
        super(RotatE, self).__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin
        
        # 实体嵌入（复数形式）
        self.entity_embeddings = nn.Embedding(num_entities, embedding_dim * 2)
        # 关系嵌入（复数形式）
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)
        
        # 初始化
        nn.init.xavier_uniform_(self.entity_embeddings.weight.data)
        nn.init.xavier_uniform_(self.relation_embeddings.weight.data)
        
        # 归一化实体嵌入
        self.entity_embeddings.weight.data = F.normalize(self.entity_embeddings.weight.data, p=2, dim=1)
    
    def forward(self, head, relation, tail):
        """
        前向传播
        Args:
            head: 头实体索引 [batch_size]
            relation: 关系索引 [batch_size]
            tail: 尾实体索引 [batch_size]
        Returns:
            score: 三元组分数 [batch_size]
        """
        # 获取嵌入
        head_emb = self.entity_embeddings(head)
        relation_emb = self.relation_embeddings(relation)
        tail_emb = self.entity_embeddings(tail)
        
        # 转换为复数形式
        head_real, head_imag = head_emb[:, :self.embedding_dim], head_emb[:, self.embedding_dim:]
        tail_real, tail_imag = tail_emb[:, :self.embedding_dim], tail_emb[:, self.embedding_dim:]
        
        # 关系转换为复数
        relation_phase = relation_emb
        
        # RotatE: h * r ≈ t
        re_relation = torch.cos(relation_phase)
        im_relation = torch.sin(relation_phase)
        
        real_score = head_real * re_relation - head_imag * im_relation
        imag_score = head_real * im_relation + head_imag * re_relation
        
        score = torch.stack([real_score - tail_real, imag_score - tail_imag], dim=0)
        score = torch.norm(score, p=2, dim=0)
        score = torch.sum(score, dim=1)
        
        return score
    
    def predict(self, head, relation, tail):
        """
        预测三元组分数
        """
        return -self.forward(head, relation, tail)


class ConvE(nn.Module):
    """
    ConvE模型：Convolutional 2D Knowledge Graph Embeddings
    """
    def __init__(self, num_entities, num_relations, embedding_dim=100, margin=1.0):
        super(ConvE, self).__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.margin = margin
        
        # 实体嵌入
        self.entity_embeddings = nn.Embedding(num_entities, embedding_dim)
        # 关系嵌入
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)
        
        # 卷积层
        self.conv2d = nn.Conv2d(1, 32, (3, 3), padding=1)
        self.conv2d2 = nn.Conv2d(32, 32, (3, 3), padding=1)
        
        # 全连接层
        self.fc = nn.Linear(32 * 10 * 10, embedding_dim)
        
        # 初始化
        nn.init.xavier_uniform_(self.entity_embeddings.weight.data)
        nn.init.xavier_uniform_(self.relation_embeddings.weight.data)
    
    def forward(self, head, relation, tail):
        """
        前向传播
        Args:
            head: 头实体索引 [batch_size]
            relation: 关系索引 [batch_size]
            tail: 尾实体索引 [batch_size]
        Returns:
            score: 三元组分数 [batch_size]
        """
        batch_size = head.size(0)
        
        # 获取嵌入
        head_emb = self.entity_embeddings(head)
        relation_emb = self.relation_embeddings(relation)
        tail_emb = self.entity_embeddings(tail)
        
        # 重塑为2D
        head_emb = head_emb.view(batch_size, 1, 10, 10)
        relation_emb = relation_emb.view(batch_size, 1, 10, 10)
        
        # 拼接头实体和关系
        stacked_inputs = torch.cat([head_emb, relation_emb], dim=1)
        
        # 卷积
        x = F.relu(self.conv2d(stacked_inputs))
        x = F.relu(self.conv2d2(x))
        x = x.view(batch_size, -1)
        
        # 全连接
        x = self.fc(x)
        x = F.relu(x)
        
        # 计算分数
        score = torch.sum(x * tail_emb, dim=1)
        
        return score
    
    def predict(self, head, relation, tail):
        """
        预测三元组分数
        """
        return self.forward(head, relation, tail)


class KGEModel(nn.Module):
    """
    知识图谱补全模型包装器
    """
    def __init__(self, model_name, num_entities, num_relations, embedding_dim=100, margin=1.0):
        super(KGEModel, self).__init__()
        self.model_name = model_name
        
        if model_name.lower() == 'transe':
            self.model = TransE(num_entities, num_relations, embedding_dim, margin)
        elif model_name.lower() == 'rotate':
            self.model = RotatE(num_entities, num_relations, embedding_dim, margin)
        elif model_name.lower() == 'conve':
            self.model = ConvE(num_entities, num_relations, embedding_dim, margin)
        else:
            raise ValueError(f'Unknown model: {model_name}')
    
    def forward(self, head, relation, tail):
        return self.model(head, relation, tail)
    
    def predict(self, head, relation, tail):
        return self.model.predict(head, relation, tail)
    
    def get_embeddings(self):
        """
        获取实体和关系嵌入
        """
        if hasattr(self.model, 'entity_embeddings'):
            return self.model.entity_embeddings.weight.data, self.model.relation_embeddings.weight.data
        else:
            return None, None
