import os
import json
import requests
import asyncio
import aiohttp
from typing import Dict, Any, Optional, List
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from concurrent.futures import ThreadPoolExecutor

# 导入自定义日志配置
from logging_config import logger

class LLMBackend:
    def __init__(self, config: Dict[str, Any]):
        self.backend_type = config.get('backend_type', 'ollama')
        self.model_name = config.get('model_name', 'qwen:1.5b-chat')
        self.config = config
        self.timeout = config.get('timeout', 60)  # 增加超时时间配置
        self.executor = ThreadPoolExecutor(max_workers=4)
        
        if self.backend_type == 'ollama':
            self.ollama_url = config.get('ollama_url', 'http://localhost:11434')
            # 创建带有重试机制的会话
            self.session = self._create_session()
            # 异步会话初始化
            self.async_session = None
        elif self.backend_type == 'transformers':
            self._init_transformers()
            # 异步会话初始化
            self.async_session = None
        else:
            raise ValueError(f"Unsupported backend type: {self.backend_type}")
    
    def _create_session(self):
        """创建带有重试机制的会话"""
        session = requests.Session()
        
        # 配置重试策略
        retry_strategy = Retry(
            total=3,  # 总重试次数
            backoff_factor=1,  # 重试间隔时间因子
            status_forcelist=[429, 500, 502, 503, 504],  # 需要重试的状态码
            allowed_methods=["HEAD", "GET", "POST"]  # 允许重试的HTTP方法
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        
        return session
    
    async def _init_async_session(self):
        """初始化异步会话"""
        if not self.async_session:
            self.async_session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout),
                connector=aiohttp.TCPConnector(limit=100, limit_per_host=30)
            )
    
    async def generate_async(self, prompt: str, **kwargs) -> str:
        """异步生成文本"""
        await self._init_async_session()
        
        if self.backend_type == 'ollama':
            return await self._generate_ollama_async(prompt, **kwargs)
        elif self.backend_type == 'transformers':
            # 使用线程池执行同步方法
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                self.executor,
                self._generate_transformers,
                prompt,
                **kwargs
            )
        else:
            raise ValueError(f"Unsupported backend type: {self.backend_type}")
    
    async def _generate_ollama_async(self, prompt: str, **kwargs) -> str:
        """异步使用Ollama生成文本"""
        headers = {'Content-Type': 'application/json'}
        data = {
            'model': self.model_name,
            'prompt': prompt,
            'stream': False,
            **kwargs
        }
        
        try:
            async with self.async_session.post(
                f"{self.ollama_url}/api/generate",
                headers=headers,
                json=data
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    return result.get('response', '')
                else:
                    error_msg = f"HTTP Error {response.status}"
                    logger.error(f"Ollama 生成错误: {error_msg}")
                    return f"Error: {error_msg}"
        except asyncio.TimeoutError:
            logger.error(f"Ollama 生成响应超时: {self.timeout}秒")
            return f"Error: Ollama 服务响应超时，请检查服务是否正常运行"
        except aiohttp.ClientConnectionError:
            logger.error(f"无法连接到 Ollama 服务: {self.ollama_url}")
            return f"Error: 无法连接到 Ollama 服务，请检查服务是否启动或地址是否正确"
        except Exception as e:
            logger.error(f"Ollama 生成错误: {str(e)}")
            return f"Error: 生成文本失败，请稍后重试"
    
    def test_connection(self) -> bool:
        """测试与Ollama服务的连接"""
        if self.backend_type != 'ollama':
            return True
        
        try:
            response = self.session.get(
                f"{self.ollama_url}/api/tags",
                timeout=self.timeout
            )
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Ollama 连接测试失败: {e}")
            return False
    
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
            # 使用带有重试机制的会话
            response = self.session.post(
                f"{self.ollama_url}/api/generate",
                headers=headers,
                json=data,
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json().get('response', '')
        except requests.exceptions.Timeout:
            logger.error(f"Ollama 生成响应超时: {self.timeout}秒")
            return f"Error: Ollama 服务响应超时，请检查服务是否正常运行"
        except requests.exceptions.ConnectionError:
            logger.error(f"无法连接到 Ollama 服务: {self.ollama_url}")
            return f"Error: 无法连接到 Ollama 服务，请检查服务是否启动或地址是否正确"
        except requests.exceptions.HTTPError as e:
            logger.error(f"Ollama HTTP 错误: {e.response.status_code} - {e.response.reason}")
            return f"Error: Ollama 服务返回错误: {e.response.status_code} - {e.response.reason}"
        except Exception as e:
            logger.error(f"Ollama 生成错误: {str(e)}")
            return f"Error: 生成文本失败，请稍后重试"
    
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
    
    async def chat_async(self, messages: list, **kwargs) -> str:
        """异步聊天接口，支持多轮对话"""
        await self._init_async_session()
        
        if self.backend_type == 'ollama':
            return await self._chat_ollama_async(messages, **kwargs)
        elif self.backend_type == 'transformers':
            # 使用线程池执行同步方法
            prompt = self._format_chat_prompt(messages)
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                self.executor,
                self._generate_transformers,
                prompt,
                **kwargs
            )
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
            # 使用带有重试机制的会话
            response = self.session.post(
                f"{self.ollama_url}/api/chat",
                headers=headers,
                json=data,
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json().get('message', {}).get('content', '')
        except requests.exceptions.Timeout:
            logger.error(f"Ollama 聊天响应超时: {self.timeout}秒")
            return f"Error: Ollama 服务响应超时，请检查服务是否正常运行"
        except requests.exceptions.ConnectionError:
            logger.error(f"无法连接到 Ollama 服务: {self.ollama_url}")
            return f"Error: 无法连接到 Ollama 服务，请检查服务是否启动或地址是否正确"
        except requests.exceptions.HTTPError as e:
            logger.error(f"Ollama HTTP 错误: {e.response.status_code} - {e.response.reason}")
            return f"Error: Ollama 服务返回错误: {e.response.status_code} - {e.response.reason}"
        except Exception as e:
            logger.error(f"Ollama 聊天错误: {str(e)}")
            return f"Error: 聊天失败，请稍后重试"
    
    async def _chat_ollama_async(self, messages: list, **kwargs) -> str:
        """异步使用Ollama进行聊天"""
        headers = {'Content-Type': 'application/json'}
        data = {
            'model': self.model_name,
            'messages': messages,
            'stream': False,
            **kwargs
        }
        
        try:
            async with self.async_session.post(
                f"{self.ollama_url}/api/chat",
                headers=headers,
                json=data
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    return result.get('message', {}).get('content', '')
                else:
                    error_msg = f"HTTP Error {response.status}"
                    logger.error(f"Ollama 聊天错误: {error_msg}")
                    return f"Error: {error_msg}"
        except asyncio.TimeoutError:
            logger.error(f"Ollama 聊天响应超时: {self.timeout}秒")
            return f"Error: Ollama 服务响应超时，请检查服务是否正常运行"
        except aiohttp.ClientConnectionError:
            logger.error(f"无法连接到 Ollama 服务: {self.ollama_url}")
            return f"Error: 无法连接到 Ollama 服务，请检查服务是否启动或地址是否正确"
        except Exception as e:
            logger.error(f"Ollama 聊天错误: {str(e)}")
            return f"Error: 聊天失败，请稍后重试"
    
    def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        """批量生成文本"""
        results = []
        for prompt in prompts:
            results.append(self.generate(prompt, **kwargs))
        return results
    
    async def generate_batch_async(self, prompts: List[str], **kwargs) -> List[str]:
        """异步批量生成文本"""
        tasks = [self.generate_async(prompt, **kwargs) for prompt in prompts]
        return await asyncio.gather(*tasks)
    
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
