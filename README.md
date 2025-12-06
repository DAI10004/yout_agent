# Your Agent — 个人化智能体（最小可运行）

## 功能简介
- 本地运行的聊天代理
- 记忆模块（Chroma）
- 自动生成 LoRA 微调数据（`data/lora_data.jsonl`）
- 支持 Ollama 或 transformers 后端
- 个性化人格系统
- 动作执行引擎
- **双版本个性化学习系统**：
  - 内训练版：AI 自动学习用户对话风格和口吻
  - 用户端使用版：运用学习结果提供个性化交互

## 项目架构

### 系统架构图
```
┌───────────────────────────────────────────────────────────────────────────┐
│                            双版本个性化学习系统                            │
└───────────────────────────────────────────────────────────────────────────┘
                                  ▲               ▲
                                  │               │
┌─────────────────┐     ┌─────────┴─────────┐     │
│    Streamlit    │────▶│  Dialog Manager   │─────┘
│     Web UI      │     │                 │     ┌─────────────────┐
└─────────────────┘     └─────────────────┘     │  LLM Backend    │
                                  ▲             │                 │
                                  │             └─────────┬───────┘
                                  │                         │
┌─────────────────┐     ┌─────────┴─────────┐     ┌─────────▼───────┐
│  内训练版 (Trainer) │◀────│  Memory System  │◀────│  Personality    │
│  - 对话风格学习     │     │                 │     │  System         │
│  - 口吻模仿         │     └─────────────────┘     └─────────────────┘
│  - 微调数据生成     │             ▲                      ▲
└─────────────────┘     ┌─────────┴─────────┐     ┌─────────┴───────┐
                        │ Action Engine     │◀────│ 个性化学习引擎 │
                        │                   │     │ - 风格提取     │
                        └─────────────────┘     │ - 模型微调     │
                                               │ - 结果部署     │
                                               └─────────────────┘
```

### 核心模块说明

#### 1. 对话管理（dialog_manager.py）
- 负责处理用户输入和生成回复
- 管理对话上下文
- 调用 LLM 后端生成回复
- 协调记忆系统和人格系统

#### 2. LLM 后端（llm_backend.py）
- 支持 Ollama 和 transformers 两种后端
- 模型加载和推理
- 支持本地模型和远程模型
- 生成回复文本

#### 3. 记忆系统（memory.py）
- 基于 Chroma 向量数据库
- 存储短期记忆和长期记忆
- 记忆检索和相似度匹配
- 自动管理记忆生命周期

#### 4. 人格系统（personality.py）
- 基于人格种子文件生成回复风格
- 支持个性化配置
- 管理人格特质和说话方式
- 确保回复一致性

#### 5. 动作引擎（action_engine.py）
- 执行外部动作
- 支持扩展自定义动作
- 动作结果处理和反馈

#### 6. 个性化学习引擎
- **双版本设计**：
  - 内训练版：自动学习用户对话风格、口吻和表达习惯
  - 用户端使用版：部署学习后的模型，提供个性化交互
- **核心功能**：
  - 对话风格提取与分析
  - 自动生成微调数据集
  - 模型微调管理
  - 学习结果评估与部署
- **学习机制**：
  - 实时学习：在日常对话中持续学习
  - 定期微调：基于积累的数据进行模型优化
  - 增量学习：只更新变化的部分，提高效率

### 数据流

#### 用户端使用版数据流
1. 用户通过 Web UI 输入对话内容
2. 对话管理器接收输入，调用记忆系统检索相关记忆
3. 结合人格系统和学习成果生成个性化提示词
4. 调用 LLM 后端生成回复
5. 回复内容存储到记忆系统
6. 返回回复到 Web UI 展示

#### 内训练版数据流
1. 收集日常对话数据
2. 个性化学习引擎提取对话风格和口吻特征
3. 自动生成结构化微调数据集
4. 定期执行模型微调（LoRA）
5. 评估微调效果
6. 部署优化后的模型到用户端使用版
7. 持续迭代学习过程

### 技术栈
- **前端**: Streamlit
- **后端**: Python 3.10+
- **LLM**: 支持 Ollama 或 transformers
- **记忆**: Chroma DB
- **向量嵌入**: all-MiniLM-L6-v2
- **微调**: LoRA (QLoRA)

## 快速开始
1. 克隆项目并进入目录  
2. 安装依赖：`pip install -r requirements.txt`  
3. 编辑 `config.json` 以指定模型或 Ollama 配置  
4. 启动应用：`python -m streamlit run app.py`  
5. 使用聊天窗口对话，系统会自动记录历史和生成微调数据

## 配置说明

### config.json 配置项
```json
{
  "llm_config": {
    "backend_type": "local",       // 后端类型
    "model_name": "qwen:1.5b-chat", // 模型名称
    "use_ollama": true             // 是否使用 Ollama
  },
  "memory_config": {
    "memory_dir": "./memory/chroma", // 记忆存储目录
    "embedding_model": "all-MiniLM-L6-v2" // 嵌入模型
  },
  "paths": {
    "history_path": "./data/history.json", // 对话历史路径
    "lora_dataset_path": "./data/lora_data.jsonl", // LoRA 数据路径
    "lora_output_dir": "./model/lora" // LoRA 输出目录
  },
  "server": {
    "host": "127.0.0.1", // 服务器地址
    "port": 7860         // 服务器端口
  }
}
```

## 微调
- 使用 `train_lora.py` 进行 LoRA 微调（脚本在项目中）
- 将训练好的 LoRA 权重放到 `./model/lora` 并在加载模型时合并
- 自动生成的微调数据存储在 `data/lora_data.jsonl`

## 项目结构
```
your_agent/
├── agent_core/          # 核心模块
│   ├── action_engine.py  # 动作引擎
│   ├── dialog_manager.py # 对话管理
│   ├── llm_backend.py    # LLM 后端
│   ├── memory.py         # 记忆模块
│   └── personality.py    # 人格模块
├── data/                # 数据目录
│   ├── persona_seed/     # 人格种子数据
│   ├── history.json      # 对话历史
│   └── lora_data.jsonl   # LoRA 微调数据
├── memory/              # 记忆存储
│   └── chroma/           # Chroma 数据库
├── model/               # 模型目录
│   └── lora/             # LoRA 权重
├── ui/                  # UI 相关
├── app.py               # 主应用入口
├── config.json          # 配置文件
├── LICENSE              # 许可证
├── README.md            # 项目文档
├── requirements.txt     # 依赖列表
└── train_lora.py        # LoRA 微调脚本
```

## 后续扩展
- 桌面 GUI（PyQt / Electron）
- API（FastAPI）
- Docker 化部署
- 多模态支持
- 情绪识别
- 任务规划能力

## 最佳实践
- 定期备份 `memory/chroma` 目录以保存记忆
- 建议使用 Ollama 后端获得更好的性能
- 从小数据集开始微调，逐步增加数据量
- 保持人格描述和对话风格的一致性
- 监控内存和 CPU 使用情况

## 许可证
MIT License