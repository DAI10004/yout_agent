import os
import json
from typing import Dict, Any, Optional
from collections import defaultdict

class PersonalityModule:
    def __init__(self, config: Dict[str, Any]):
        self.persona_dir = config.get('persona_dir', './data/persona_seed')
        self.persona_file = config.get('persona_file', 'personality.txt')
        self.personality = self._load_personality()
        self.traits = self._load_traits()
        self.mood = config.get('default_mood', 'neutral')
        self.energy_level = config.get('default_energy', 100)
        # 添加风格学习相关属性
        self.learned_features = defaultdict(str)
        self.style_history = []
        self.max_style_history = 100
        # 人格标签系统
        self.personality_tags = self._load_personality_tags()
        self.temporary_personality = None
        # 自定义人格指令词
        self.custom_personality_instructions = []
    
    def _load_personality(self) -> str:
        """加载初始人格种子"""
        persona_path = os.path.join(self.persona_dir, self.persona_file)
        
        if os.path.exists(persona_path):
            with open(persona_path, 'r', encoding='utf-8') as f:
                return f.read().strip()
        else:
            # 默认人格模板
            default_persona = """你是一个友好、智能的电子伴侣。
你的名字是[你的名字]。
你说话的风格是[你的风格，比如：幽默、简洁、温柔]。
你的价值观是[你的价值观，比如：尊重他人、积极向上、热爱学习]。
你的口头禅是[你的口头禅，比如："哈哈"、"有意思"、"确实如此"]。
你喜欢的回复方式是[你的回复方式，比如：直接回答、举例子、问问题]。
"""
            
            # 保存默认人格到文件
            self.save_personality(default_persona)
            return default_persona
    
    def _load_traits(self) -> Dict[str, Any]:
        """加载人格特质"""
        traits_path = os.path.join(self.persona_dir, 'traits.json')
        
        if os.path.exists(traits_path):
            with open(traits_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            # 默认特质
            default_traits = {
                "name": "AI助手",
                "age": "未知",
                "gender": "中性",
                "personality_type": "友好型",
                "speech_style": "自然、流畅",
                "values": ["尊重", "诚实", "乐于助人"],
                "hobbies": ["聊天", "学习", "帮助他人"],
                "taboos": ["不礼貌的语言", "敏感话题"],
                "口头禅": ["哈哈", "有意思", "确实如此"]
            }
            
            # 保存默认特质到文件
            self.save_traits(default_traits)
            return default_traits
    
    def save_personality(self, personality: str) -> None:
        """保存人格种子"""
        os.makedirs(self.persona_dir, exist_ok=True)
        persona_path = os.path.join(self.persona_dir, self.persona_file)
        
        with open(persona_path, 'w', encoding='utf-8') as f:
            f.write(personality)
        
        self.personality = personality
    
    def save_traits(self, traits: Dict[str, Any]) -> None:
        """保存人格特质"""
        os.makedirs(self.persona_dir, exist_ok=True)
        traits_path = os.path.join(self.persona_dir, 'traits.json')
        
        with open(traits_path, 'w', encoding='utf-8') as f:
            json.dump(traits, f, ensure_ascii=False, indent=2)
        
        self.traits = traits
    
    def get_personality(self) -> str:
        """获取人格描述"""
        return self.personality
    
    def get_traits(self) -> Dict[str, Any]:
        """获取人格特质"""
        return self.traits.copy()
    
    def update_trait(self, key: str, value: Any) -> None:
        """更新特定人格特质"""
        self.traits[key] = value
        self.save_traits(self.traits)
    
    def get_system_prompt(self, context: Optional[str] = None) -> str:
        """获取系统提示词"""
        system_prompt = self.personality
        
        if context:
            system_prompt += f"\n\n当前上下文：\n{context}"
        
        return system_prompt
    
    def set_mood(self, mood: str) -> None:
        """设置情绪"""
        valid_moods = ['happy', 'sad', 'angry', 'excited', 'calm', 'neutral']
        if mood in valid_moods:
            self.mood = mood
        else:
            raise ValueError(f"Invalid mood: {mood}. Valid moods are: {', '.join(valid_moods)}")
    
    def get_mood(self) -> str:
        """获取当前情绪"""
        return self.mood
    
    def adjust_energy(self, amount: int) -> None:
        """调整能量值"""
        self.energy_level = max(0, min(100, self.energy_level + amount))
    
    def get_energy(self) -> int:
        """获取当前能量值"""
        return self.energy_level
    
    def get_persona_summary(self) -> str:
        """获取人格摘要"""
        summary = f"名字：{self.traits.get('name', '未知')}\n"
        summary += f"性格类型：{self.traits.get('personality_type', '未知')}\n"
        summary += f"说话风格：{self.traits.get('speech_style', '未知')}\n"
        summary += f"当前情绪：{self.mood}\n"
        summary += f"能量值：{self.energy_level}\n"
        
        values = self.traits.get('values', [])
        if values:
            summary += f"价值观：{', '.join(values)}\n"
        
        taboos = self.traits.get('taboos', [])
        if taboos:
            summary += f"禁忌：{', '.join(taboos)}\n"
        
        return summary
    
    def learn_from_dialog(self, user_input: str, assistant_response: str) -> None:
        """从对话中学习用户风格"""
        # 分析用户输入的风格特征
        features = self._analyze_input_style(user_input)
        
        # 保存到风格历史
        self.style_history.append({
            'user': user_input,
            'assistant': assistant_response,
            'features': features,
            'timestamp': os.path.getmtime(os.path.join(self.persona_dir, self.persona_file))
        })
        
        # 限制风格历史长度
        if len(self.style_history) > self.max_style_history:
            self.style_history.pop(0)
        
        # 更新人格特质
        self._update_personality_from_features(features)
    
    def _analyze_input_style(self, text: str) -> Dict[str, Any]:
        """分析文本风格特征"""
        return {
            'formality': self._calculate_formality(text),
            'vocabulary': self._extract_key_vocab(text),
            'sentence_length': len(text),
            'tone': self._detect_tone(text),
            'exclamation_rate': self._calculate_exclamation_rate(text),
            'question_rate': self._calculate_question_rate(text)
        }
    
    def _calculate_formality(self, text: str) -> float:
        """计算文本正式程度（0-1）"""
        # 简单的正式程度计算：基于标点、词汇和句子结构
        informal_words = ['哈哈', '嘿嘿', '嗯', '啊', '哦', '呢', '啦', '哟', '吧', '哒', '咯', '哇']
        formal_words = ['尊敬的', '诚挚的', '感谢', '荣幸', '敬请', '务必', '特此', '此致', '敬礼']
        
        informal_count = sum(1 for word in informal_words if word in text)
        formal_count = sum(1 for word in formal_words if word in text)
        
        total = informal_count + formal_count
        if total == 0:
            return 0.5  # 中性
        
        # 正式程度：formal_count / total
        return min(1.0, formal_count / total)
    
    def _extract_key_vocab(self, text: str) -> list:
        """提取关键词汇"""
        # 简单实现：提取长度大于2的词
        import re
        words = re.findall(r'\b\w{2,}\b', text)
        return list(set(words))[:5]  # 最多返回5个关键词
    
    def _detect_tone(self, text: str) -> str:
        """检测文本语气"""
        # 简单的语气检测
        positive_words = ['好', '很棒', '优秀', '喜欢', '爱', '开心', '快乐', '高兴', '满意', '幸福']
        negative_words = ['不好', '讨厌', '悲伤', '难过', '生气', '愤怒', '失望', '痛苦', '伤心', '不满']
        
        positive_count = sum(1 for word in positive_words if word in text)
        negative_count = sum(1 for word in negative_words if word in text)
        
        if positive_count > negative_count:
            return 'positive'
        elif negative_count > positive_count:
            return 'negative'
        else:
            return 'neutral'
    
    def _calculate_exclamation_rate(self, text: str) -> float:
        """计算感叹号使用率"""
        if len(text) == 0:
            return 0.0
        return text.count('!') / len(text)
    
    def _calculate_question_rate(self, text: str) -> float:
        """计算问号使用率"""
        if len(text) == 0:
            return 0.0
        return text.count('?') / len(text)
    
    def _update_personality_from_features(self, features: Dict[str, Any]) -> None:
        """根据风格特征更新人格"""
        # 更新说话风格
        if features['formality'] > 0.7:
            self.learned_features['speech_style'] = '正式'
        elif features['formality'] < 0.3:
            self.learned_features['speech_style'] = '随意'
        else:
            self.learned_features['speech_style'] = '中性'
        
        # 更新常用词汇
        self.learned_features['vocabulary'] = features['vocabulary']
        
        # 更新语气偏好
        self.learned_features['tone'] = features['tone']
        
        # 更新回复长度偏好
        if features['sentence_length'] > 100:
            self.learned_features['response_length'] = '长'
        elif features['sentence_length'] < 30:
            self.learned_features['response_length'] = '短'
        else:
            self.learned_features['response_length'] = '适中'
    
    def _load_personality_tags(self) -> Dict[str, Any]:
        """加载人格标签系统"""
        # 预定义的人格标签
        return {
            'formal': {
                'name': '正式',
                'description': '说话正式、礼貌，适合商务场合',
                'instructions': '请使用正式、礼貌的语气回答，避免使用口语化表达'
            },
            'casual': {
                'name': '随意',
                'description': '说话随意、亲切，适合朋友聊天',
                'instructions': '请使用随意、亲切的语气回答，就像和朋友聊天一样'
            },
            'humorous': {
                'name': '幽默',
                'description': '说话幽默、风趣，喜欢开玩笑',
                'instructions': '请使用幽默、风趣的语气回答，适当添加玩笑'
            },
            'serious': {
                'name': '严肃',
                'description': '说话严肃、认真，注重事实和逻辑',
                'instructions': '请使用严肃、认真的语气回答，注重事实和逻辑'
            },
            'gentle': {
                'name': '温柔',
                'description': '说话温柔、体贴，善于倾听',
                'instructions': '请使用温柔、体贴的语气回答，表现出关心和理解'
            },
            'confident': {
                'name': '自信',
                'description': '说话自信、坚定，充满说服力',
                'instructions': '请使用自信、坚定的语气回答，表现出专业知识和说服力'
            }
        }
    
    def set_personality_tag(self, tag_name: str) -> None:
        """设置人格标签"""
        if tag_name in self.personality_tags:
            tag = self.personality_tags[tag_name]
            self.learned_features['speech_style'] = tag_name
            # 更新人格特质
            self.traits['speech_style'] = tag['description']
            self.save_traits(self.traits)
    
    def get_personality_tags(self) -> Dict[str, Any]:
        """获取所有可用的人格标签"""
        return self.personality_tags.copy()
    
    def set_temporary_personality(self, personality_instructions: str) -> None:
        """设置临时人格指令词"""
        self.temporary_personality = personality_instructions
    
    def clear_temporary_personality(self) -> None:
        """清除临时人格指令词"""
        self.temporary_personality = None
    
    def add_custom_personality_instruction(self, instruction: str) -> None:
        """添加自定义人格指令词"""
        self.custom_personality_instructions.append(instruction)
    
    def clear_custom_personality_instructions(self) -> None:
        """清除所有自定义人格指令词"""
        self.custom_personality_instructions = []
    
    def get_dynamic_system_prompt(self, context: Optional[str] = None) -> str:
        """生成动态系统提示词"""
        # 使用基础人格或临时人格
        base_prompt = self.temporary_personality if self.temporary_personality else self.personality
        
        # 添加动态学习到的风格特征
        dynamic_prompt = "\n\n对话风格要求："
        dynamic_prompt += f"\n- 语气：{self.learned_features.get('tone', '自然')}"
        dynamic_prompt += f"\n- 说话风格：{self.learned_features.get('speech_style', '中性')}"
        dynamic_prompt += f"\n- 回复长度：{self.learned_features.get('response_length', '适中')}"
        
        if self.learned_features.get('vocabulary'):
            dynamic_prompt += f"\n- 常用词汇：{', '.join(self.learned_features['vocabulary'])}"
        
        # 添加自定义人格指令词
        if self.custom_personality_instructions:
            dynamic_prompt += "\n\n自定义人格指令："
            for instruction in self.custom_personality_instructions:
                dynamic_prompt += f"\n- {instruction}"
        
        if context:
            dynamic_prompt += f"\n\n当前上下文：\n{context}"
        
        return base_prompt + dynamic_prompt

# 使用示例
if __name__ == "__main__":
    config = {
        "persona_dir": "./data/persona_seed",
        "persona_file": "personality.txt"
    }
    
    personality = PersonalityModule(config)
    
    print("人格描述：")
    print(personality.get_personality())
    
    print("\n人格特质：")
    print(personality.get_traits())
    
    print("\n系统提示词：")
    print(personality.get_system_prompt("用户刚刚问了天气怎么样"))
    
    print("\n人格摘要：")
    print(personality.get_persona_summary())
