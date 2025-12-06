import os
import json
import requests
from typing import Dict, Any, Optional

class LLMBackend:
    def __init__(self, config: Dict[str, Any]):
        self.backend_type = config.get('backend_type', 'ollama')
        self.model_name = config.get('model_name', 'qwen:1.5b-chat')
        self.config = config
        
        if self.backend_type == 'ollama':
            self.ollama_url = config.get('ollama_url', 'http://localhost:11434')
        elif self.backend_type == 'transformers':
            self._init_transformers()
        else:
            raise ValueError(f"Unsupported backend type: {self.backend_type}")
    
    def _init_transformers(self):
        """初始化transformers后端"""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map="auto",
                load_in_4bit=True if self.config.get('quantization', False) else False
            )
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer
            )
        except ImportError:
            raise ImportError("transformers library not installed. Please install it with 'pip install transformers'")
    
    def generate(self, prompt: str, **kwargs) -> str:
        """生成文本"""
        if self.backend_type == 'ollama':
            return self._generate_ollama(prompt, **kwargs)
        elif self.backend_type == 'transformers':
            return self._generate_transformers(prompt, **kwargs)
        else:
            raise ValueError(f"Unsupported backend type: {self.backend_type}")
    
    def _generate_ollama(self, prompt: str, **kwargs) -> str:
        """使用Ollama生成文本"""
        headers = {'Content-Type': 'application/json'}
        data = {
            'model': self.model_name,
            'prompt': prompt,
            'stream': False,
            **kwargs
        }
        
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                headers=headers,
                json=data,
                timeout=30
            )
            response.raise_for_status()
            return response.json().get('response', '')
        except requests.exceptions.RequestException as e:
            return f"Error connecting to Ollama: {str(e)}"
    
    def _generate_transformers(self, prompt: str, **kwargs) -> str:
        """使用transformers生成文本"""
        try:
            result = self.pipeline(
                prompt,
                max_new_tokens=kwargs.get('max_new_tokens', 1024),
                temperature=kwargs.get('temperature', 0.7),
                top_p=kwargs.get('top_p', 0.9),
                do_sample=True
            )
            return result[0]['generated_text'][len(prompt):]
        except Exception as e:
            return f"Error generating text with transformers: {str(e)}"
    
    def chat(self, messages: list, **kwargs) -> str:
        """聊天接口，支持多轮对话"""
        if self.backend_type == 'ollama':
            return self._chat_ollama(messages, **kwargs)
        elif self.backend_type == 'transformers':
            # 转换为prompt格式
            prompt = self._format_chat_prompt(messages)
            return self._generate_transformers(prompt, **kwargs)
        else:
            raise ValueError(f"Unsupported backend type: {self.backend_type}")
    
    def _chat_ollama(self, messages: list, **kwargs) -> str:
        """使用Ollama进行聊天"""
        headers = {'Content-Type': 'application/json'}
        data = {
            'model': self.model_name,
            'messages': messages,
            'stream': False,
            **kwargs
        }
        
        try:
            response = requests.post(
                f"{self.ollama_url}/api/chat",
                headers=headers,
                json=data,
                timeout=30
            )
            response.raise_for_status()
            return response.json().get('message', {}).get('content', '')
        except requests.exceptions.RequestException as e:
            return f"Error connecting to Ollama: {str(e)}"
    
    def _format_chat_prompt(self, messages: list) -> str:
        """将聊天消息格式化为transformers模型可接受的prompt"""
        formatted_prompt = ""
        for message in messages:
            role = message['role']
            content = message['content']
            formatted_prompt += f"<{role}>{content}</{role}>\n"
        formatted_prompt += "<assistant>"
        return formatted_prompt

# 使用示例
if __name__ == "__main__":
    config = {
        "backend_type": "ollama",
        "model_name": "qwen:1.5b-chat"
    }
    
    llm = LLMBackend(config)
    response = llm.chat([
        {"role": "user", "content": "你好，我是你的开发者"}
    ])
    print(response)
