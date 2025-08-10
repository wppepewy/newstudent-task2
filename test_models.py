#!/usr/bin/env python3
"""
测试图神经网络模型
"""

import torch
import sys
import os

# 添加代码路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'code'))

def test_models():
    """测试所有模型是否能正常加载"""
    print("开始测试模型...")
    
    try:
        # 测试GCN模型
        from models.gcn import GCNForNodeClassification, GCNForLinkPrediction, GCNForGraphClassification
        print("✅ GCN模型导入成功")
        
        # 测试GAT模型
        from models.gat import GATForNodeClassification, GATForLinkPrediction, GATForGraphClassification
        print("✅ GAT模型导入成功")
        
        # 测试GraphSAGE模型
        from models.graphsage import GraphSAGEForNodeClassification, GraphSAGEForLinkPrediction, GraphSAGEForGraphClassification
        print("✅ GraphSAGE模型导入成功")
        
        # 测试GIN模型
        from models.gin import GINForNodeClassification, GINForLinkPrediction, GINForGraphClassification
        print("✅ GIN模型导入成功")
        
        # 测试KGE模型
        from models.kge import KGEModel
        print("✅ KGE模型导入成功")
        
        # 测试工具函数
        from utils.data_utils import load_dataset
        print("✅ 工具函数导入成功")
        
        # 测试模型创建
        print("\n测试模型创建...")
        
        # 创建GCN模型
        gcn_model = GCNForNodeClassification(in_channels=10, hidden_channels=64, num_classes=7)
        print("✅ GCN模型创建成功")
        
        # 创建GAT模型
        gat_model = GATForNodeClassification(in_channels=10, hidden_channels=64, num_classes=7)
        print("✅ GAT模型创建成功")
        
        # 创建GraphSAGE模型
        sage_model = GraphSAGEForNodeClassification(in_channels=10, hidden_channels=64, num_classes=7)
        print("✅ GraphSAGE模型创建成功")
        
        # 创建GIN模型
        gin_model = GINForNodeClassification(in_channels=10, hidden_channels=64, num_classes=7)
        print("✅ GIN模型创建成功")
        
        # 创建KGE模型
        kge_model = KGEModel(model_name='transe', num_entities=1000, num_relations=100)
        print("✅ KGE模型创建成功")
        
        # 测试前向传播
        print("\n测试前向传播...")
        
        # 创建测试数据
        x = torch.randn(100, 10)
        edge_index = torch.randint(0, 100, (2, 200))
        
        # 测试GCN前向传播
        with torch.no_grad():
            gcn_out = gcn_model(x, edge_index)
            print(f"✅ GCN前向传播成功，输出形状: {gcn_out.shape}")
        
        # 测试GAT前向传播
        with torch.no_grad():
            gat_out = gat_model(x, edge_index)
            print(f"✅ GAT前向传播成功，输出形状: {gat_out.shape}")
        
        # 测试GraphSAGE前向传播
        with torch.no_grad():
            sage_out = sage_model(x, edge_index)
            print(f"✅ GraphSAGE前向传播成功，输出形状: {sage_out.shape}")
        
        # 测试GIN前向传播
        with torch.no_grad():
            gin_out = gin_model(x, edge_index)
            print(f"✅ GIN前向传播成功，输出形状: {gin_out.shape}")
        
        # 测试KGE前向传播
        head = torch.randint(0, 1000, (10,))
        relation = torch.randint(0, 100, (10,))
        tail = torch.randint(0, 1000, (10,))
        
        with torch.no_grad():
            kge_out = kge_model(head, relation, tail)
            print(f"✅ KGE前向传播成功，输出形状: {kge_out.shape}")
        
        print("\n🎉 所有模型测试通过!")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = test_models()
    if success:
        print("\n✅ 模型测试完成，所有功能正常!")
    else:
        print("\n❌ 模型测试失败，请检查错误信息!")
        sys.exit(1)
