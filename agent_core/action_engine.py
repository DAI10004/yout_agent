import os
import json
import subprocess
import webbrowser
from typing import Dict, Any, Optional, Callable

class ActionEngine:
    def __init__(self, config: Dict[str, Any]):
        self.actions = {
            'open_url': self.open_url,
            'send_notification': self.send_notification,
            'execute_command': self.execute_command,
            'play_music': self.play_music,
            'search_web': self.search_web
        }
        
        # 配置
        self.notification_enabled = config.get('notification_enabled', True)
        self.music_player = config.get('music_player', 'start')  # Windows 默认播放器
    
    def register_action(self, action_name: str, action_func: Callable) -> None:
        """注册自定义动作"""
        self.actions[action_name] = action_func
    
    def execute_action(self, action_name: str, **kwargs) -> Dict[str, Any]:
        """执行动作"""
        if action_name in self.actions:
            try:
                result = self.actions[action_name](**kwargs)
                return {
                    'success': True,
                    'action': action_name,
                    'result': result
                }
            except Exception as e:
                return {
                    'success': False,
                    'action': action_name,
                    'error': str(e)
                }
        else:
            return {
                'success': False,
                'action': action_name,
                'error': f"Action '{action_name}' not found"
            }
    
    def parse_action(self, text: str) -> Optional[Dict[str, Any]]:
        """从文本中解析动作指令"""
        # 简单的动作解析，例如：[action:open_url, url:https://example.com]
        if '[action:' in text and ']' in text:
            try:
                action_part = text.split('[action:')[1].split(']')[0]
                action_parts = action_part.split(', ')
                
                action_name = action_parts[0]
                kwargs = {}
                
                for part in action_parts[1:]:
                    if ':' in part:
                        key, value = part.split(':', 1)
                        kwargs[key.strip()] = value.strip()
                
                return {
                    'action': action_name,
                    'kwargs': kwargs
                }
            except Exception:
                return None
        
        return None
    
    def process_text_for_actions(self, text: str) -> str:
        """处理文本中的动作指令"""
        parsed_action = self.parse_action(text)
        
        if parsed_action:
            result = self.execute_action(parsed_action['action'], **parsed_action['kwargs'])
            if result['success']:
                # 替换动作指令为执行结果
                action_text = f"[action:{parsed_action['action']}, {', '.join([f'{k}:{v}' for k, v in parsed_action['kwargs'].items()])}]"
                return text.replace(action_text, f"动作已执行：{result['result']}")
            else:
                return text.replace(f"[action:{parsed_action['action']}]", f"动作执行失败：{result['error']}")
        
        return text
    
    # 内置动作实现
    def open_url(self, url: str, **kwargs) -> str:
        """打开URL"""
        webbrowser.open(url)
        return f"已打开URL: {url}"
    
    def send_notification(self, title: str, message: str, **kwargs) -> str:
        """发送桌面通知"""
        if not self.notification_enabled:
            return "通知功能已禁用"
        
        try:
            if os.name == 'nt':  # Windows
                from win10toast import ToastNotifier
                toaster = ToastNotifier()
                toaster.show_toast(title, message, duration=5)
                return f"已发送通知: {title}"
            elif os.name == 'posix':  # macOS/Linux
                if os.uname().sysname == 'Darwin':  # macOS
                    subprocess.run(["osascript", "-e", f'display notification "{message}" with title "{title}"'])
                else:  # Linux
                    subprocess.run(["notify-send", title, message])
                return f"已发送通知: {title}"
            else:
                return "不支持的操作系统"
        except Exception as e:
            return f"发送通知失败: {str(e)}"
    
    def execute_command(self, command: str, shell: bool = True, **kwargs) -> str:
        """执行系统命令"""
        try:
            result = subprocess.run(
                command,
                shell=shell,
                capture_output=True,
                text=True,
                timeout=30
            )
            if result.returncode == 0:
                return f"命令执行成功: {result.stdout.strip()}"
            else:
                return f"命令执行失败: {result.stderr.strip()}"
        except Exception as e:
            return f"执行命令时发生错误: {str(e)}"
    
    def play_music(self, file_path: str, **kwargs) -> str:
        """播放音乐"""
        if os.path.exists(file_path):
            try:
                if os.name == 'nt':  # Windows
                    subprocess.Popen([self.music_player, file_path], shell=True)
                elif os.name == 'posix':  # macOS/Linux
                    subprocess.Popen(["open", file_path] if os.uname().sysname == 'Darwin' else ["xdg-open", file_path])
                return f"正在播放音乐: {os.path.basename(file_path)}"
            except Exception as e:
                return f"播放音乐失败: {str(e)}"
        else:
            return f"音乐文件不存在: {file_path}"
    
    def search_web(self, query: str, engine: str = 'google', **kwargs) -> str:
        """搜索网页"""
        search_urls = {
            'google': f"https://www.google.com/search?q={query}",
            'bing': f"https://www.bing.com/search?q={query}",
            'baidu': f"https://www.baidu.com/s?wd={query}"
        }
        
        if engine in search_urls:
            webbrowser.open(search_urls[engine])
            return f"已在{engine}搜索: {query}"
        else:
            return f"不支持的搜索引擎: {engine}"

# 使用示例
if __name__ == "__main__":
    config = {
        "notification_enabled": True
    }
    
    action_engine = ActionEngine(config)
    
    # 测试内置动作
    print("测试打开URL:")
    result = action_engine.execute_action('open_url', url='https://www.baidu.com')
    print(result)
    
    print("\n测试发送通知:")
    result = action_engine.execute_action('send_notification', title='测试通知', message='这是一条测试通知')
    print(result)
    
    print("\n测试解析动作指令:")
    text = "你好，[action:open_url, url:https://www.example.com] 这是一个测试"
    parsed = action_engine.parse_action(text)
    print(f"解析结果: {parsed}")
    
    print("\n测试处理文本中的动作:")
    processed_text = action_engine.process_text_for_actions(text)
    print(f"处理后文本: {processed_text}")
