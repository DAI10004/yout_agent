import os
import json
import random
from typing import List, Dict, Any
from datetime import datetime

def load_dialog_history(dialog_path: str) -> List[Dict[str, str]]:
    """加载对话历史"""
    with open(dialog_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def format_for_finetune(dialogs: List[Dict[str, str]], max_turns: int = 5) -> List[Dict[str, str]]:
    """将对话格式化为微调数据格式"""
    finetune_data = []
    
    for i in range(len(dialogs) - max_turns + 1):
        # 提取对话轮次
        turn_dialogs = dialogs[i:i+max_turns]
        
        # 构建对话上下文
        context = ""
        for dialog in turn_dialogs:
            context += f"User: {dialog['user']}\nAssistant: {dialog['assistant']}\n"
        
        # 构建提示和完成
        prompt = context.rstrip() + "\nUser: " + dialogs[i+max_turns]['user'] + "\nAssistant: "
        completion = dialogs[i+max_turns]['assistant']
        
        finetune_data.append({
            "prompt": prompt,
            "completion": completion
        })
    
    return finetune_data

def split_dataset(data: List[Dict[str, Any]], train_ratio: float = 0.8) -> Dict[str, List[Dict[str, Any]]]:
    """将数据集分为训练集和验证集"""
    random.shuffle(data)
    split_idx = int(len(data) * train_ratio)
    
    return {
        "train": data[:split_idx],
        "validation": data[split_idx:]
    }

def main():
    """主函数"""
    # 配置
    input_dir = "./data"
    output_dir = "./data/finetune"
    max_turns = 3
    train_ratio = 0.8
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载所有对话历史文件
    all_dialogs = []
    for filename in os.listdir(input_dir):
        if filename.endswith('.json') and 'dialog' in filename.lower():
            dialog_path = os.path.join(input_dir, filename)
            try:
                dialogs = load_dialog_history(dialog_path)
                all_dialogs.extend(dialogs)
                print(f"Loaded {len(dialogs)} dialogs from {filename}")
            except Exception as e:
                print(f"Error loading {filename}: {str(e)}")
    
    if not all_dialogs:
        print("No dialog data found!")
        return
    
    print(f"Total dialogs: {len(all_dialogs)}")
    
    # 格式化为微调数据
    finetune_data = format_for_finetune(all_dialogs, max_turns=max_turns)
    print(f"Generated {len(finetune_data)} finetune samples")
    
    # 分割数据集
    split_data = split_dataset(finetune_data, train_ratio=train_ratio)
    print(f"Train samples: {len(split_data['train'])}, Validation samples: {len(split_data['validation'])}")
    
    # 保存数据集
    train_file = os.path.join(output_dir, "train.json")
    validation_file = os.path.join(output_dir, "validation.json")
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(split_data['train'], f, ensure_ascii=False, indent=2)
    
    with open(validation_file, 'w', encoding='utf-8') as f:
        json.dump(split_data['validation'], f, ensure_ascii=False, indent=2)
    
    print(f"Dataset saved to {output_dir}")
    print(f"Train file: {train_file}")
    print(f"Validation file: {validation_file}")

if __name__ == "__main__":
    main()
