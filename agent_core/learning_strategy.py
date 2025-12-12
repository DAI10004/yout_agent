# learning_strategy.py
# 学习策略模块，根据不同版本调整学习策略

import os
import json
from typing import Dict, Any, Optional
from datetime import datetime

class LearningStrategy:
    def __init__(self, config: Dict[str, Any]):
        """初始化学习策略模块
        
        Args:
            config: 配置字典，包含版本信息和学习策略配置
        """
        self.config = config
        # 版本类型：web或local
        self.version_type = config.get('version_type', 'web')  # 默认网页版
        
        # 学习策略配置
        self.strategies = {
            'web': {
                'name': '轻量化学习',
                'description': '适合网页版的轻量化学习策略，快速响应',
                'style_analysis': {
                    'enabled': True,
                    'depth': 'shallow',  # 浅层分析
                    'update_frequency': 'low'  # 低频率更新
                },
                'memory_optimization': {
                    'enabled': True,
                    'auto_clean': True,
                    'max_memories': 500,  # 限制记忆数量
                    'min_weight': 0.2  # 更高的清理阈值
                },
                'personality_learning': {
                    'enabled': True,
                    'learning_rate': 'slow',  # 慢学习率
                    'update_threshold': 0.7  # 更高的更新阈值
                }
            },
            'local': {
                'name': '深度学习',
                'description': '适合本地版的深度学习策略，功能强大',
                'style_analysis': {
                    'enabled': True,
                    'depth': 'deep',  # 深层分析
                    'update_frequency': 'high'  # 高频率更新
                },
                'memory_optimization': {
                    'enabled': True,
                    'auto_clean': True,
                    'max_memories': 2000,  # 更多的记忆数量
                    'min_weight': 0.1  # 更低的清理阈值
                },
                'personality_learning': {
                    'enabled': True,
                    'learning_rate': 'fast',  # 快学习率
                    'update_threshold': 0.5  # 更低的更新阈值
                }
            }
        }
        
        # 当前使用的策略
        self.current_strategy = self.strategies[self.version_type]
        
        # 学习统计信息
        self.learning_stats = {
            'total_learning_cycles': 0,
            'successful_updates': 0,
            'last_update_time': datetime.now().isoformat()
        }
    
    def set_version_type(self, version_type: str) -> None:
        """设置版本类型，切换学习策略
        
        Args:
            version_type: 版本类型，'web'或'local'
        """
        if version_type in self.strategies:
            self.version_type = version_type
            self.current_strategy = self.strategies[version_type]
    
    def get_version_type(self) -> str:
        """获取当前版本类型
        
        Returns:
            当前版本类型，'web'或'local'
        """
        return self.version_type
    
    def get_current_strategy(self) -> Dict[str, Any]:
        """获取当前学习策略
        
        Returns:
            当前学习策略配置
        """
        return self.current_strategy.copy()
    
    def get_all_strategies(self) -> Dict[str, Any]:
        """获取所有学习策略
        
        Returns:
            所有学习策略配置
        """
        return self.strategies.copy()
    
    def should_analyze_style(self) -> bool:
        """是否应该分析风格
        
        Returns:
            是否应该分析风格
        """
        return self.current_strategy['style_analysis']['enabled']
    
    def get_style_analysis_depth(self) -> str:
        """获取风格分析深度
        
        Returns:
            风格分析深度：'shallow'或'deep'
        """
        return self.current_strategy['style_analysis']['depth']
    
    def should_update_personality(self, confidence: float) -> bool:
        """是否应该更新人格
        
        Args:
            confidence: 风格分析的置信度
        
        Returns:
            是否应该更新人格
        """
        threshold = self.current_strategy['personality_learning']['update_threshold']
        return confidence >= threshold
    
    def should_auto_clean_memories(self) -> bool:
        """是否应该自动清理记忆
        
        Returns:
            是否应该自动清理记忆
        """
        return self.current_strategy['memory_optimization']['auto_clean']
    
    def get_memory_clean_params(self) -> Dict[str, Any]:
        """获取记忆清理参数
        
        Returns:
            记忆清理参数，包含max_memories和min_weight
        """
        return {
            'max_memories': self.current_strategy['memory_optimization']['max_memories'],
            'min_weight': self.current_strategy['memory_optimization']['min_weight']
        }
    
    def update_learning_stats(self, success: bool) -> None:
        """更新学习统计信息
        
        Args:
            success: 学习是否成功
        """
        self.learning_stats['total_learning_cycles'] += 1
        if success:
            self.learning_stats['successful_updates'] += 1
        self.learning_stats['last_update_time'] = datetime.now().isoformat()
    
    def get_learning_stats(self) -> Dict[str, Any]:
        """获取学习统计信息
        
        Returns:
            学习统计信息
        """
        return self.learning_stats.copy()
    
    def auto_adjust_strategy(self, context: Dict[str, Any]) -> None:
        """根据上下文自动调整学习策略
        
        Args:
            context: 上下文信息，包含设备性能、网络状况等
        """
        # 基于设备性能调整策略
        if context.get('device_performance') == 'high':
            self.set_version_type('local')
        elif context.get('device_performance') == 'low':
            self.set_version_type('web')
        
        # 基于网络状况调整策略
        if context.get('network_status') == 'offline':
            self.set_version_type('local')
        
        # 基于电池状况调整策略（仅移动端）
        if context.get('battery_level', 100) < 20:
            self.set_version_type('web')

# 使用示例
if __name__ == "__main__":
    config = {
        'version_type': 'web'
    }
    
    learning_strategy = LearningStrategy(config)
    
    print("当前版本类型:", learning_strategy.get_version_type())
    print("当前学习策略:", learning_strategy.get_current_strategy()['name'])
    print("是否应该分析风格:", learning_strategy.should_analyze_style())
    print("风格分析深度:", learning_strategy.get_style_analysis_depth())
    print("是否应该更新人格 (置信度0.6):", learning_strategy.should_update_personality(0.6))
    print("是否应该自动清理记忆:", learning_strategy.should_auto_clean_memories())
    print("记忆清理参数:", learning_strategy.get_memory_clean_params())
    
    # 切换到本地版策略
    learning_strategy.set_version_type('local')
    print("\n切换到本地版后:")
    print("当前版本类型:", learning_strategy.get_version_type())
    print("当前学习策略:", learning_strategy.get_current_strategy()['name'])
    print("是否应该更新人格 (置信度0.6):", learning_strategy.should_update_personality(0.6))
    print("记忆清理参数:", learning_strategy.get_memory_clean_params())
    
    # 自动调整策略
    context = {
        'device_performance': 'high',
        'network_status': 'online',
        'battery_level': 80
    }
    learning_strategy.auto_adjust_strategy(context)
    print("\n自动调整后:")
    print("当前版本类型:", learning_strategy.get_version_type())
