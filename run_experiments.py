#!/usr/bin/env python3
"""
图神经网络项目实验运行脚本
"""

import os
import sys
import subprocess
import argparse
import time

def run_command(command, description):
    """运行命令并显示结果"""
    print(f"\n{'='*50}")
    print(f"运行: {description}")
    print(f"命令: {command}")
    print(f"{'='*50}")
    
    start_time = time.time()
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        end_time = time.time()
        print(f"✅ {description} 完成 (耗时: {end_time - start_time:.2f}s)")
        print(f"输出:\n{result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        end_time = time.time()
        print(f"❌ {description} 失败 (耗时: {end_time - start_time:.2f}s)")
        print(f"错误:\n{e.stderr}")
        return False

def main():
    parser = argparse.ArgumentParser(description='运行图神经网络实验')
    parser.add_argument('--task', type=str, choices=['all', 'node', 'link', 'graph', 'kge'], 
                       default='all', help='要运行的任务')
    parser.add_argument('--dataset', type=str, default='cora', 
                       help='数据集名称')
    parser.add_argument('--model', type=str, default='gcn', 
                       help='模型类型')
    parser.add_argument('--epochs', type=int, default=50, 
                       help='训练轮数')
    parser.add_argument('--device', type=str, default='cpu', 
                       help='设备类型')
    
    args = parser.parse_args()
    
    # 创建必要的目录
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # 切换到项目目录
    os.chdir('code')
    
    results = []
    
    if args.task in ['all', 'node']:
        # 节点分类任务
        command = f"cd tasks/node_classification && python main.py --dataset {args.dataset} --model {args.model} --epochs {args.epochs} --device {args.device}"
        success = run_command(command, f"节点分类任务 ({args.model} on {args.dataset})")
        results.append(('节点分类', success))
    
    if args.task in ['all', 'link']:
        # 链路预测任务
        command = f"cd tasks/link_prediction && python main.py --dataset {args.dataset} --model {args.model} --epochs {args.epochs} --device {args.device}"
        success = run_command(command, f"链路预测任务 ({args.model} on {args.dataset})")
        results.append(('链路预测', success))
    
    if args.task in ['all', 'graph']:
        # 图分类任务
        command = f"cd tasks/graph_classification && python main.py --dataset tudataset --model {args.model} --epochs {args.epochs} --device {args.device}"
        success = run_command(command, f"图分类任务 ({args.model} on TUDataset)")
        results.append(('图分类', success))
    
    if args.task in ['all', 'kge']:
        # 知识图谱补全任务
        command = f"cd tasks/knowledge_graph && python main.py --model {args.model} --epochs {args.epochs} --device {args.device}"
        success = run_command(command, f"知识图谱补全任务 ({args.model})")
        results.append(('知识图谱补全', success))
    
    # 显示总结
    print(f"\n{'='*50}")
    print("实验总结:")
    print(f"{'='*50}")
    
    for task, success in results:
        status = "✅ 成功" if success else "❌ 失败"
        print(f"{task}: {status}")
    
    success_count = sum(1 for _, success in results if success)
    total_count = len(results)
    
    print(f"\n总体结果: {success_count}/{total_count} 个任务成功完成")
    
    if success_count == total_count:
        print("🎉 所有实验都成功完成!")
    else:
        print("⚠️  部分实验失败，请检查错误信息")

if __name__ == '__main__':
    main()
