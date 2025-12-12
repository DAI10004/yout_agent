import base64
from typing import Dict, Any, Optional
import cv2
import numpy as np
from PIL import Image
import io
import requests

class MultimodalEngine:
    def __init__(self, config: Dict[str, Any]):
        self.vision_model = config.get('vision_model', 'llava')  # 支持图像理解
        self.audio_model = config.get('audio_model', 'whisper')  # 支持语音识别
        self.tts_model = config.get('tts_model', 'tts')  # 支持文本转语音
        self.ollama_url = config.get('ollama_url', 'http://localhost:11434')
        self.timeout = config.get('timeout', 120)
    
    def process_image(self, image_path: str, prompt: str = "描述这张图片") -> str:
        """处理图像并生成描述"""
        # 读取并编码图片
        with open(image_path, "rb") as image_file:
            encoded_image = base64.b64encode(image_file.read()).decode('utf-8')
        
        # 构造请求
        payload = {
            "model": self.vision_model,
            "prompt": prompt,
            "images": [encoded_image]
        }
        
        # 发送请求到Ollama
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json=payload,
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                return response.json().get('response', '无法处理图片')
            else:
                return f"图片处理失败: {response.status_code}"
        except Exception as e:
            return f"图片处理错误: {str(e)}"
    
    def transcribe_audio(self, audio_path: str) -> str:
        """语音转文本"""
        # 这里可以集成Whisper或其他ASR模型
        # 示例实现，通过Ollama调用whisper模型
        try:
            with open(audio_path, "rb") as audio_file:
                audio_data = audio_file.read()
            
            # 构造请求
            payload = {
                "model": self.audio_model,
                "prompt": "请将以下语音转换为文本"
            }
            
            # 发送请求到Ollama
            response = requests.post(
                f"{self.ollama_url}/api/audio",
                json=payload,
                files={"audio": audio_data},
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                return response.json().get('response', '无法识别语音')
            else:
                return f"语音识别失败: {response.status_code}"
        except Exception as e:
            return f"语音识别错误: {str(e)}"
    
    def text_to_speech(self, text: str, output_path: str) -> bool:
        """文本转语音"""
        # 这里可以集成TTS模型
        # 示例实现，通过Ollama调用tts模型
        try:
            payload = {
                "model": self.tts_model,
                "prompt": text
            }
            
            # 发送请求到Ollama
            response = requests.post(
                f"{self.ollama_url}/api/tts",
                json=payload,
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                with open(output_path, "wb") as f:
                    f.write(response.content)
                return True
            else:
                return False
        except Exception as e:
            print(f"文本转语音错误: {str(e)}")
            return False
    
    def analyze_image(self, image_path: str, prompt: str = "分析这张图片的内容") -> Dict[str, Any]:
        """深度分析图像内容"""
        description = self.process_image(image_path, prompt)
        return {
            'description': description,
            'image_path': image_path,
            'prompt': prompt
        }
    
    def process_multimodal_input(self, text: Optional[str] = None, image_path: Optional[str] = None, audio_path: Optional[str] = None) -> Dict[str, Any]:
        """处理多模态输入，支持文本、图像和语音的组合"""
        result = {
            'type': 'multimodal',
            'text': text,
            'image': None,
            'audio': None,
            'combined': ""
        }
        
        # 处理图像输入
        if image_path:
            image_result = self.analyze_image(image_path)
            result['image'] = image_result
            result['combined'] += f"图像分析结果：{image_result['description']}\n"
        
        # 处理语音输入
        if audio_path:
            audio_result = self.transcribe_audio(audio_path)
            result['audio'] = audio_result
            result['combined'] += f"语音识别结果：{audio_result}\n"
        
        # 处理文本输入
        if text:
            result['combined'] += f"文本输入：{text}\n"
        
        # 合并所有输入，生成最终结果
        result['combined'] = result['combined'].strip()
        
        return result
