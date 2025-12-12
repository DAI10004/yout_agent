from typing import Dict, List, Any
import re
from datetime import datetime, timedelta

class TaskPlanner:
    def __init__(self):
        self.task_templates = {
            'reminder': {
                'pattern': r'(提醒我|记得|别忘了).*?(在|于|到).*?(点|下午|晚上|明天|后天|周一|周二|周三|周四|周五|周六|周日|星期)',
                'handler': self._handle_reminder
            },
            'schedule': {
                'pattern': r'(安排|计划|预约).*?(在|于|到).*?(点|下午|晚上|明天|后天|周一|周二|周三|周四|周五|周六|周日|星期)',
                'handler': self._handle_schedule
            },
            'todo': {
                'pattern': r'(要做|需要|应该).*?(事情|任务|工作|事情)',
                'handler': self._handle_todo
            }
        }
    
    def parse_task_request(self, text: str) -> Dict[str, Any]:
        """解析任务请求"""
        for task_type, template in self.task_templates.items():
            if re.search(template['pattern'], text):
                return template['handler'](text)
        
        return {'type': 'unknown', 'content': text}
    
    def _handle_reminder(self, text: str) -> Dict[str, Any]:
        """处理提醒任务"""
        # 提取时间信息（简化版）
        time_match = re.search(r'(明天|后天|今天|周一|周二|周三|周四|周五|周六|周日|星期.*?).*?(\d{1,2})点', text)
        if time_match:
            day, hour = time_match.groups()
            return {
                'type': 'reminder',
                'content': text,
                'scheduled_time': self._calculate_time(day, int(hour)),
                'priority': 'medium'
            }
        return {'type': 'reminder', 'content': text}
    
    def _handle_schedule(self, text: str) -> Dict[str, Any]:
        """处理日程安排"""
        time_match = re.search(r'(明天|后天|今天|周一|周二|周三|周四|周五|周六|周日|星期.*?).*?(\d{1,2})点', text)
        if time_match:
            day, hour = time_match.groups()
            return {
                'type': 'schedule',
                'content': text,
                'scheduled_time': self._calculate_time(day, int(hour)),
                'priority': 'high'
            }
        return {'type': 'schedule', 'content': text, 'priority': 'high'}
    
    def _handle_todo(self, text: str) -> Dict[str, Any]:
        """处理待办事项"""
        return {'type': 'todo', 'content': text, 'priority': 'low'}
    
    def _calculate_time(self, day: str, hour: int) -> datetime:
        """计算具体时间"""
        base_time = datetime.now().replace(hour=hour, minute=0, second=0, microsecond=0)
        
        # 处理星期
        if day.startswith('周一') or day == '星期一':
            days_to_add = (0 - base_time.weekday()) % 7
            return base_time + timedelta(days=days_to_add)
        elif day.startswith('周二') or day == '星期二':
            days_to_add = (1 - base_time.weekday()) % 7
            return base_time + timedelta(days=days_to_add)
        elif day.startswith('周三') or day == '星期三':
            days_to_add = (2 - base_time.weekday()) % 7
            return base_time + timedelta(days=days_to_add)
        elif day.startswith('周四') or day == '星期四':
            days_to_add = (3 - base_time.weekday()) % 7
            return base_time + timedelta(days=days_to_add)
        elif day.startswith('周五') or day == '星期五':
            days_to_add = (4 - base_time.weekday()) % 7
            return base_time + timedelta(days=days_to_add)
        elif day.startswith('周六') or day == '星期六':
            days_to_add = (5 - base_time.weekday()) % 7
            return base_time + timedelta(days=days_to_add)
        elif day.startswith('周日') or day == '星期日':
            days_to_add = (6 - base_time.weekday()) % 7
            return base_time + timedelta(days=days_to_add)
        # 处理今天/明天/后天
        elif day == '明天':
            return base_time + timedelta(days=1)
        elif day == '后天':
            return base_time + timedelta(days=2)
        else:
            return base_time
    
    def generate_task_summary(self, tasks: List[Dict[str, Any]]) -> str:
        """生成任务摘要"""
        if not tasks:
            return "当前没有待处理的任务。"
        
        summary = f"您有 {len(tasks)} 个待处理任务：\n"
        for i, task in enumerate(tasks, 1):
            summary += f"{i}. [{task['type'].upper()}] {task['content']}"
            if 'scheduled_time' in task:
                summary += f"（{task['scheduled_time'].strftime('%Y-%m-%d %H:%M')}）"
            summary += f" - 优先级：{task['priority']}\n"
        
        return summary
    
    def prioritize_tasks(self, tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """根据优先级排序任务"""
        priority_order = {'high': 0, 'medium': 1, 'low': 2}
        return sorted(tasks, key=lambda x: priority_order.get(x['priority'], 2))
    
    def update_task_status(self, task: Dict[str, Any], status: str) -> Dict[str, Any]:
        """更新任务状态"""
        task['status'] = status
        task['updated_at'] = datetime.now().isoformat()
        return task

# 使用示例
if __name__ == "__main__":
    planner = TaskPlanner()
    
    # 测试提醒任务
    text1 = "提醒我明天下午3点开会"
    task1 = planner.parse_task_request(text1)
    print(f"文本: {text1}")
    print(f"任务解析: {task1}")
    print()
    
    # 测试日程安排
    text2 = "安排下周一下午2点与客户见面"
    task2 = planner.parse_task_request(text2)
    print(f"文本: {text2}")
    print(f"任务解析: {task2}")
    print()
    
    # 测试待办事项
    text3 = "我要做的事情是完成这个项目"
    task3 = planner.parse_task_request(text3)
    print(f"文本: {text3}")
    print(f"任务解析: {task3}")
    print()
    
    # 测试任务摘要
    tasks = [task1, task2, task3]
    summary = planner.generate_task_summary(tasks)
    print(f"任务摘要: {summary}")
    print()
    
    # 测试任务排序
    prioritized_tasks = planner.prioritize_tasks(tasks)
    print(f"优先级排序后: {[task['type'] for task in prioritized_tasks]}")
