from typing import List, Dict, Any, Optional
from .llm_backend import LLMBackend
from .memory import MemorySystem
from .personality import PersonalityModule

class DialogManager:
    def __init__(self, config: Dict[str, Any]):
        # 初始化各个模块
        self.llm_backend = LLMBackend(config.get('llm_config', {}))
        self.memory_system = MemorySystem(config.get('memory_config', {}))
        self.personality = PersonalityModule(config.get('personality_config', {}))
        
        # 对话配置
        self.max_context_length = config.get('max_context_length', 2048)
        self.max_dialog_history = config.get('max_dialog_history', 5)
        self.temperature = config.get('temperature', 0.7)
        
        # 当前对话历史
        self.dialog_history: List[Dict[str, str]] = []
    
    def add_to_history(self, role: str, content: str) -> None:
        """添加对话到历史记录"""
        self.dialog_history.append({
            'role': role,
            'content': content
        })
        
        # 限制对话历史长度
        if len(self.dialog_history) > self.max_dialog_history * 2:  # 每个轮次有user和assistant
            self.dialog_history = self.dialog_history[-self.max_dialog_history * 2:]
    
    def generate_prompt(self, user_input: str) -> str:
        """生成完整的提示词"""
        # 1. 获取相关记忆
        relevant_memories = self.memory_system.get_relevant_memories(user_input, n_results=3)
        memory_context = "\n".join(relevant_memories) if relevant_memories else ""
        
        # 2. 构建对话上下文
        dialog_context = ""
        for msg in self.dialog_history:
            dialog_context += f"{msg['role']}: {msg['content']}\n"
        
        # 3. 使用动态系统提示词
        full_context = memory_context + "\n" + dialog_context
        dynamic_prompt = self.personality.get_dynamic_system_prompt(full_context)
        
        # 4. 添加当前用户输入
        current_input = f"\n\n用户：{user_input}\n\n助手："
        
        # 5. 拼接完整提示
        full_prompt = dynamic_prompt + current_input
        
        # 6. 控制提示长度
        if len(full_prompt) > self.max_context_length:
            # 如果太长，只保留最近的对话和相关记忆
            recent_dialog = "\n".join([f"{msg['role']}: {msg['content']}" for msg in self.dialog_history[-4:]])
            trimmed_context = memory_context[-500:] + "\n" + recent_dialog
            trimmed_dynamic = self.personality.get_dynamic_system_prompt(trimmed_context)
            full_prompt = trimmed_dynamic + current_input
        
        return full_prompt
    
    def generate_response(self, user_input: str) -> str:
        """生成回复"""
        # 1. 生成完整提示
        prompt = self.generate_prompt(user_input)
        
        # 2. 使用LLM生成回复
        response = self.llm_backend.generate(
            prompt,
            temperature=self.temperature,
            max_new_tokens=512
        )
        
        # 3. 清理回复
        response = response.strip()
        
        # 4. 添加到对话历史
        self.add_to_history('user', user_input)
        self.add_to_history('assistant', response)
        
        # 5. 保存到记忆系统
        self.memory_system.add_dialog_memory(user_input, response)
        
        # 6. 从对话中学习用户风格
        self.personality.learn_from_dialog(user_input, response)
        
        return response
    
    def chat(self, user_input: str) -> str:
        """聊天接口"""
        return self.generate_response(user_input)
    
    def clear_dialog_history(self) -> None:
        """清空对话历史"""
        self.dialog_history = []
        self.memory_system.clear_short_term_memory()
    
    def get_dialog_history(self) -> List[Dict[str, str]]:
        """获取对话历史"""
        return self.dialog_history.copy()
    
    def set_temperature(self, temperature: float) -> None:
        """设置生成温度"""
        self.temperature = max(0.1, min(1.0, temperature))
    
    def set_max_dialog_history(self, max_history: int) -> None:
        """设置最大对话历史长度"""
        self.max_dialog_history = max(1, max_history)
        # 裁剪现有历史
        if len(self.dialog_history) > self.max_dialog_history * 2:
            self.dialog_history = self.dialog_history[-self.max_dialog_history * 2:]
    
    def get_stats(self) -> Dict[str, Any]:
        """获取对话统计信息"""
        return {
            'dialog_history_length': len(self.dialog_history),
            'memory_count': self.memory_system.get_memory_count(),
            'temperature': self.temperature,
            'max_dialog_history': self.max_dialog_history
        }

# 使用示例
if __name__ == "__main__":
    config = {
        "llm_config": {
            "backend_type": "ollama",
            "model_name": "qwen:1.5b-chat"
        },
        "memory_config": {
            "memory_dir": "./data/memories"
        },
        "personality_config": {
            "persona_dir": "./data/persona_seed"
        },
        "temperature": 0.7,
        "max_dialog_history": 5
    }
    
    dialog_manager = DialogManager(config)
    
    # 测试对话
    while True:
        user_input = input("你: ")
        if user_input.lower() in ["退出", "quit", "exit"]:
            break
        
        response = dialog_manager.chat(user_input)
        print(f"AI: {response}")
        
        # 打印对话统计
        print("\n对话统计:", dialog_manager.get_stats())
        print("-" * 50)
