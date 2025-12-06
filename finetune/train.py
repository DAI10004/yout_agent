import os
import yaml
import argparse
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel
)
from datasets import load_dataset

def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="QLoRA微调脚本")
    parser.add_argument("--config", type=str, default="qlora_config.yaml", help="配置文件路径")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="从检查点恢复")
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 加载模型和分词器
    print(f"加载模型: {config['model_name_or_path']}")
    model = AutoModelForCausalLM.from_pretrained(
        config['model_name_or_path'],
        load_in_8bit=True,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        config['model_name_or_path'],
        trust_remote_code=True
    )
    
    # 配置分词器
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # 准备模型进行k位训练
    model = prepare_model_for_kbit_training(model)
    
    # 配置LoRA
    lora_config = LoraConfig(**config['lora_config'])
    model = get_peft_model(model, lora_config)
    
    # 打印模型可训练参数
    model.print_trainable_parameters()
    
    # 加载数据集
    print(f"加载数据集: {config['data_config']['train_file']}")
    dataset = load_dataset(
        "json",
        data_files={
            "train": config['data_config']['train_file'],
            "validation": config['data_config']['validation_file']
        }
    )
    
    # 数据预处理函数
    def preprocess_function(examples):
        inputs = [f"{prompt} {completion}" for prompt, completion in zip(examples["prompt"], examples["completion"])]
        model_inputs = tokenizer(
            inputs,
            max_length=config['data_config']['max_seq_length'],
            truncation=config['data_config']['truncation'],
            padding=config['data_config']['padding']
        )
        model_inputs["labels"] = model_inputs["input_ids"].copy()
        return model_inputs
    
    # 预处理数据集
    tokenized_datasets = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset["train"].column_names
    )
    
    # 数据整理器
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir=config['output_dir'],
        per_device_train_batch_size=config['training_args']['per_device_train_batch_size'],
        per_device_eval_batch_size=config['training_args']['per_device_eval_batch_size'],
        gradient_accumulation_steps=config['training_args']['gradient_accumulation_steps'],
        learning_rate=config['training_args']['learning_rate'],
        num_train_epochs=config['training_args']['num_train_epochs'],
        logging_steps=config['training_args']['logging_steps'],
        save_strategy=config['training_args']['save_strategy'],
        save_steps=config['training_args']['save_steps'],
        save_total_limit=config['training_args']['save_total_limit'],
        bf16=config['training_args']['bf16'],
        fp16=config['training_args']['fp16'],
        eval_strategy=config['training_args']['eval_strategy'],
        eval_steps=config['training_args']['eval_steps'],
        load_best_model_at_end=config['training_args']['load_best_model_at_end'],
        metric_for_best_model=config['training_args']['metric_for_best_model'],
        greater_is_better=config['training_args']['greater_is_better'],
        warmup_ratio=config['training_args']['warmup_ratio'],
        weight_decay=config['training_args']['weight_decay'],
        max_grad_norm=config['training_args']['max_grad_norm'],
        lr_scheduler_type=config['training_args']['lr_scheduler_type'],
        report_to="tensorboard"
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )
    
    # 开始训练
    print("开始训练...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    
    # 保存最终模型
    print("保存最终模型...")
    model.save_pretrained(os.path.join(config['output_dir'], "final_model"))
    tokenizer.save_pretrained(os.path.join(config['output_dir'], "final_model"))
    
    print("训练完成！")

if __name__ == "__main__":
    main()
