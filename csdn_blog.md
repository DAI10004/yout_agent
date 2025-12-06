# 我的个人智能体开发：从静态配置到动态学习的创新之路

## 一、项目初心与创新点

作为一名AI爱好者，我发现市面上的智能助手大多是通用型的，缺乏真正的个性化。于是我开发了**Your Agent**——一个能从对话中学习、逐渐懂你的本地智能体。

### 核心创新点

1. **双版本个性化学习系统**：
   - 内训练版：负责从对话中提取特征、生成微调数据
   - 用户端使用版：部署微调后的模型，提供个性化交互

2. **从静态到动态的进化**：
   - 初期：基于静态配置的个性化
   - 中期：能从对话中提取风格特征
   - 远期：自动微调模型，实现真正的个性化

3. **本地运行+隐私优先**：所有数据都存储在本地，兼顾个性化和隐私安全

## 二、核心功能实现

### 1. 个性化人格系统（核心代码）

```python
class PersonalityModule:
    def __init__(self, config):
        self.persona_dir = config.get('persona_dir', './data/persona_seed')
        self.personality = self._load_personality()
        self.traits = self._load_traits()
        # 动态学习相关属性
        self.learned_features = defaultdict(str)
        self.style_history = []
    
    def learn_from_dialog(self, user_input, assistant_response):
        """从对话中学习用户风格"""
        # 1. 分析文本风格特征
        features = {
            'formality': self._calculate_formality(user_input),
            'vocabulary': self._extract_key_vocab(user_input),
            'sentence_length': len(user_input),
            'tone': self._detect_tone(user_input)
        }
        
        # 2. 保存风格历史
        self.style_history.append({
            'user': user_input,
            'features': features
        })
        
        # 3. 更新人格特征
        self._update_personality_from_features(features)
    
    def get_dynamic_system_prompt(self, context=None):
        """生成动态系统提示词"""
        base_prompt = self.personality
        dynamic_prompt = f"\n\n对话风格要求："
        dynamic_prompt += f"\n- 语气：{self.learned_features.get('tone', '自然')}"
        dynamic_prompt += f"\n- 说话风格：{self.learned_features.get('speech_style', '中性')}"
        return base_prompt + dynamic_prompt
```

### 2. 记忆系统（核心代码）

```python
def get_chroma_collection(memory_dir):
    """获取或创建Chroma记忆集合"""
    client = chromadb.PersistentClient(path=memory_dir)
    collection = client.get_or_create_collection(
        name="chat_memory",
        embedding_function=SentenceTransformerEmbeddingFunction()
    )
    return collection

def add_memory(collection, text):
    """添加记忆"""
    collection.add(
        documents=[text],
        metadatas=[{"timestamp": time.time()}],
        ids=[str(uuid.uuid4())]
    )

def query_memory(collection, query, n_results=3):
    """查询相关记忆"""
    results = collection.query(
        query_texts=[query],
        n_results=n_results
    )
    return results.get("documents", [[]])[0]
```

### 3. 轻量级模型优化

为了在普通PC上流畅运行，我做了以下优化：
- 选择1-7B参数的轻量级模型（qwen:1.5b-chat、llama3.2:1b）
- 实现增量记忆更新，减少内存占用
- 添加模型缓存，加速重复查询

测试结果：
- 响应时间：2-3秒
- 内存占用：约4GB
- GPU占用：1-2GB（无GPU时CPU也可运行）

## 三、开发过程中的挑战与解决方案

### 挑战1：个性化特征提取

**问题**：如何准确提取用户的说话风格和特征？

**解决方案**：
- 从多个维度分析：正式度、词汇、句子长度、语气
- 使用简单有效的规则提取，避免复杂的NLP模型
- 动态调整权重，优先保留最近的对话特征

### 挑战2：模型微调数据生成

**问题**：如何自动生成高质量的微调数据？

**解决方案**：
- 设计了结构化的微调数据格式：`{"instruction": "用户输入", "output": "智能体回复"}`
- 自动过滤低质量对话，只保留有意义的交互
- 支持人工审核，确保数据质量

### 挑战3：本地运行性能

**问题**：如何在普通PC上实现流畅的对话体验？

**解决方案**：
- 优化记忆查询逻辑，只返回相关度最高的结果
- 实现增量更新，避免每次重新渲染所有对话
- 添加加载状态提示，提升用户体验

## 四、应用场景与未来规划

### 应用场景

1. **个人助手**：记住你的喜好，提供个性化建议
2. **学习伴侣**：根据你的学习风格提供定制化学习计划
3. **创意伙伴**：模仿你的创作风格，一起头脑风暴
4. **情感支持**：理解你的情绪，提供共情回应

### 未来规划

1. **✨ 动态学习人格**：完成从对话到微调的全流程自动化
2. **🖼️ 多模态支持**：添加图像、语音等输入方式
3. **🤖 动作执行引擎**：支持调用外部工具和API
4. **📱 跨平台桌面应用**：支持Windows、macOS和Linux

## 五、快速上手

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 启动应用
```bash
python -m streamlit run app.py
```

访问`http://localhost:8501`，开始与你的智能体对话！

## 六、项目地址

如果你对这个项目感兴趣，欢迎来GitHub看看：
[https://github.com/DAI10004/yout_agent](https://github.com/DAI10004/yout_agent)

这里有完整的代码、详细的文档和最新的开发动态。期待你的Star和建议！

---

**开发感悟**：

在开发过程中，我深刻体会到：
1. **创新不一定需要复杂技术**：简单的组合（本地运行+个性化+动态学习）也能产生有价值的创新
2. **用户体验比技术复杂度更重要**：流畅的对话体验比复杂的功能更能打动用户
3. **持续迭代是关键**：从静态配置到动态学习，每一步都在改进

这个项目还在不断进化，欢迎加入一起打造更智能、更懂你的个人智能体！