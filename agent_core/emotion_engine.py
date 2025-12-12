import numpy as np
from typing import Dict, List, Any

class EmotionEngine:
    def __init__(self):
        # 情感词典
        self.emotion_lexicon = {
            'positive': ['开心', '高兴', '愉快', '满意', '喜欢', '爱', '兴奋', '激动', '幸福', '快乐', '惊喜', '感动', '美好', '棒', '优秀', '好', '很棒', '不错', '精彩', '成功'],
            'negative': ['难过', '悲伤', '愤怒', '失望', '讨厌', '恨', '沮丧', '焦虑', '痛苦', '悲伤', '伤心', '难过', '生气', '烦恼', '糟糕', '差', '坏', '讨厌', '失败', '痛苦', '悲伤'],
            'neutral': ['一般', '普通', '正常', '平常', '还行', '可以', '知道', '了解', '明白', '是的', '好的', '嗯', '哦', '对', '没错', '可能', '也许', '大概']
        }
        
        # 情感强度等级
        self.intensity_levels = {
            'very_low': 0.2,
            'low': 0.4,
            'medium': 0.6,
            'high': 0.8,
            'very_high': 1.0
        }
    
    def analyze_emotion(self, text: str) -> Dict[str, Any]:
        """分析文本情感"""
        # 确保文本不为None
        if not text:
            text = ""
        
        # 计算各类情感词汇出现频率
        emotion_scores = {}
        total_words = len(text.split())
        
        for emotion, words in self.emotion_lexicon.items():
            count = sum(1 for word in words if word in text)
            emotion_scores[emotion] = count / max(total_words, 1)
        
        # 确定主导情感
        dominant_emotion = max(emotion_scores, key=emotion_scores.get)
        intensity = emotion_scores[dominant_emotion]
        
        return {
            'dominant_emotion': dominant_emotion,
            'intensity': intensity,
            'scores': emotion_scores,
            'mood_adjustment': self._suggest_mood_adjustment(dominant_emotion, intensity)
        }
    
    def _suggest_mood_adjustment(self, emotion: str, intensity: float) -> str:
        """根据情感分析建议情绪调整"""
        if emotion == 'positive':
            if intensity > 0.5:
                return 'excited'
            else:
                return 'happy'
        elif emotion == 'negative':
            if intensity > 0.5:
                return 'sad'
            else:
                return 'calm'
        else:
            return 'neutral'
    
    def generate_empathetic_response(self, user_emotion: Dict[str, Any], ai_personality: str = '') -> str:
        """生成共情回应"""
        emotion = user_emotion['dominant_emotion']
        intensity = user_emotion['intensity']
        
        responses = {
            'positive': [
                "听起来你很开心呢！😊",
                "太棒了！我也为你感到高兴！🎉",
                "哇，这真是个好消息！😄",
                "能感受到你的喜悦，真好！✨",
                "恭喜你！这确实值得庆祝！🎊"
            ],
            'negative': [
                "我能理解你的感受，这确实不容易。😔",
                "听起来你现在有些困扰，需要聊聊吗？🤗",
                "抱歉听到你不开心，有什么我可以帮你的吗？💪",
                "这种感觉一定很难受，我在这里陪着你。❤️",
                "困难总会过去的，我会一直支持你！🌞"
            ],
            'neutral': [
                "了解了，谢谢你的分享。",
                "嗯，我明白了。",
                "好的，我知道了。",
                "感谢你的告知。",
                "我理解你的意思。"
            ]
        }
        
        # 根据AI人格调整回应风格
        if 'humorous' in ai_personality:
            responses['positive'].append("哈哈，你这是要上天啊！😄")
            responses['negative'].append("别担心，一切都会好起来的，就像太阳总会升起一样！🌞")
        
        if 'gentle' in ai_personality:
            responses['positive'].append("能看到你这么开心，我心里也暖暖的。💖")
            responses['negative'].append("别难过，我会一直陪在你身边的。🤗")
        
        return np.random.choice(responses.get(emotion, responses['neutral']))
    
    def get_emotion_label(self, emotion: str, intensity: float) -> str:
        """获取情感标签"""
        if intensity < 0.3:
            return f"轻微{emotion}"
        elif intensity < 0.6:
            return f"中等{emotion}"
        else:
            return f"强烈{emotion}"
    
    def update_emotion_lexicon(self, emotion: str, words: List[str]) -> None:
        """更新情感词典"""
        if emotion in self.emotion_lexicon:
            self.emotion_lexicon[emotion].extend(words)
            # 去重
            self.emotion_lexicon[emotion] = list(set(self.emotion_lexicon[emotion]))
        else:
            self.emotion_lexicon[emotion] = words

# 使用示例
if __name__ == "__main__":
    emotion_engine = EmotionEngine()
    
    # 测试积极情感
    text1 = "今天天气真好，我心情特别开心！"
    emotion1 = emotion_engine.analyze_emotion(text1)
    print(f"文本: {text1}")
    print(f"情感分析: {emotion1}")
    print(f"共情回应: {emotion_engine.generate_empathetic_response(emotion1)}")
    print()
    
    # 测试消极情感
    text2 = "今天工作不顺利，我感到很沮丧。"
    emotion2 = emotion_engine.analyze_emotion(text2)
    print(f"文本: {text2}")
    print(f"情感分析: {emotion2}")
    print(f"共情回应: {emotion_engine.generate_empathetic_response(emotion2)}")
    print()
    
    # 测试中性情感
    text3 = "今天天气一般，没什么特别的。"
    emotion3 = emotion_engine.analyze_emotion(text3)
    print(f"文本: {text3}")
    print(f"情感分析: {emotion3}")
    print(f"共情回应: {emotion_engine.generate_empathetic_response(emotion3)}")
