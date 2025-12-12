import os
import json
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import threading
from queue import Queue
import asyncio
from concurrent.futures import ThreadPoolExecutor

class MemorySystem:
    def __init__(self, config: Dict[str, Any]):
        self.memory_dir = config.get('memory_dir', './data/memories')
        self.embedding_model = config.get('embedding_model', 'all-MiniLM-L6-v2')
        self.collection_name = config.get('collection_name', 'agent_memories')
        self.max_memory_length = config.get('max_memory_length', 1000)
        
        # 缓存配置
        self.cache = {}  # 内存缓存
        self.cache_ttl = config.get('cache_ttl', 300)  # 缓存5分钟
        self.cache_max_size = config.get('cache_max_size', 1000)  # 最大缓存条目
        self.cache_access_count = {}  # 缓存访问计数
        
        # 后台写入配置
        self.write_queue = Queue()  # 写入队列
        self.write_thread = threading.Thread(target=self._background_writer, daemon=True)  # 后台写入线程
        self.write_thread.start()
        
        # 初始化Chroma客户端
        self.client = chromadb.Client(Settings(
            chroma_db_impl='duckdb+parquet',
            persist_directory=self.memory_dir
        ))
        
        # 获取或创建集合
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={'embedding_model': self.embedding_model}
        )
        
        # 短期记忆（当前对话上下文）
        self.short_term_memory = []
        self.max_short_term_memory = config.get('max_short_term_memory', 10)
        
        # 线程池用于异步操作
        self.executor = ThreadPoolExecutor(max_workers=4)
    
    def _background_writer(self):
        """后台写入线程，处理异步写入请求"""
        while True:
            try:
                operation, data = self.write_queue.get(timeout=1)  # 1秒超时检查
                if operation == 'add':
                    # 添加记忆
                    self.collection.add(
                        documents=[data['content']],
                        metadatas=[data['metadata']],
                        ids=[data['id']]
                    )
                elif operation == 'update':
                    # 更新记忆
                    self.collection.update(
                        ids=[data['id']],
                        metadatas=[data['metadata']]
                    )
                elif operation == 'delete':
                    # 删除记忆
                    self.collection.delete(ids=[data['id']])
                
                # 批量处理后持久化
                if self.write_queue.qsize() == 0:  # 队列为空时才持久化
                    self.client.persist()
                
                self.write_queue.task_done()
            except Exception as e:
                # 写入失败时记录日志，但不影响主流程
                print(f"后台写入失败: {e}")
    
    def add_memory(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """添加记忆到向量数据库"""
        if metadata is None:
            metadata = {}
        
        # 添加基本元数据
        metadata.update({
            'timestamp': datetime.now().isoformat(),
            'usage_count': 0,
            'last_used': datetime.now().isoformat(),
            'weight': 1.0  # 初始权重为1.0
        })
        
        # 生成唯一ID
        memory_id = f"memory_{int(datetime.now().timestamp() * 1000)}"
        
        # 将写入操作放入后台队列
        self.write_queue.put(('add', {
            'id': memory_id,
            'content': content,
            'metadata': metadata
        }))
        
        return memory_id
    
    def add_dialog_memory(self, user_input: str, assistant_response: str) -> str:
        """添加对话记忆"""
        content = f"User: {user_input}\nAssistant: {assistant_response}"
        metadata = {
            'type': 'dialog',
            'user': user_input,
            'assistant': assistant_response
        }
        
        # 添加到短期记忆
        self.short_term_memory.append({
            'user': user_input,
            'assistant': assistant_response,
            'timestamp': datetime.now().isoformat()
        })
        
        # 限制短期记忆长度
        if len(self.short_term_memory) > self.max_short_term_memory:
            self.short_term_memory.pop(0)
        
        return self.add_memory(content, metadata)
    
    def search_memories(self, query: str, n_results: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """搜索相关记忆"""
        # 生成缓存键
        cache_key = f"{query}_{n_results}_{str(kwargs.get('where', ''))}"
        
        # 检查缓存
        if cache_key in self.cache:
            cached_result, timestamp = self.cache[cache_key]
            if (datetime.now() - timestamp).total_seconds() < self.cache_ttl:
                # 更新访问计数
                self.cache_access_count[cache_key] = self.cache_access_count.get(cache_key, 0) + 1
                return cached_result
            else:
                # 缓存过期，删除
                del self.cache[cache_key]
                if cache_key in self.cache_access_count:
                    del self.cache_access_count[cache_key]
        
        # 执行实际查询
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=kwargs.get('where', None)
        )
        
        # 格式化结果并更新记忆元数据
        formatted_results = []
        for i in range(len(results['ids'][0])):
            memory_id = results['ids'][0][i]
            metadata = results['metadatas'][0][i].copy()
            
            # 更新使用计数和最后使用时间
            metadata['usage_count'] = metadata.get('usage_count', 0) + 1
            metadata['last_used'] = datetime.now().isoformat()
            
            # 重新计算权重（基于使用频率和时间衰减）
            # 时间衰减因子：每天衰减10%
            created_time = datetime.fromisoformat(metadata['timestamp'])
            days_since_created = (datetime.now() - created_time).days
            time_decay = 0.9 ** days_since_created
            
            # 使用频率权重：使用次数越多，权重越高
            usage_weight = 1 + (metadata['usage_count'] * 0.1)
            
            # 最终权重 = 初始权重 * 时间衰减 * 使用频率权重
            metadata['weight'] = metadata.get('weight', 1.0) * time_decay * usage_weight
            
            # 使用后台写入更新记忆元数据
            self.write_queue.put(('update', {
                'id': memory_id,
                'metadata': metadata
            }))
            
            formatted_results.append({
                'id': memory_id,
                'content': results['documents'][0][i],
                'metadata': metadata,
                'distance': results['distances'][0][i]
            })
        
        # 缓存结果
        self._cache_result(cache_key, formatted_results)
        
        return formatted_results
    
    def _cache_result(self, key: str, result: List[Dict[str, Any]]):
        """缓存查询结果"""
        # 检查缓存大小
        if len(self.cache) >= self.cache_max_size:
            # 删除访问次数最少的缓存项
            least_used = min(self.cache_access_count.items(), key=lambda x: x[1])
            del self.cache[least_used[0]]
            del self.cache_access_count[least_used[0]]
        
        # 缓存结果
        self.cache[key] = (result, datetime.now())
        self.cache_access_count[key] = 1
    
    def get_relevant_memories(self, current_context: str, n_results: int = 5) -> List[str]:
        """获取与当前上下文相关的记忆"""
        memories = self.search_memories(current_context, n_results=n_results)
        return [memory['content'] for memory in memories]
    
    def get_short_term_memory(self) -> List[Dict[str, Any]]:
        """获取短期记忆"""
        return self.short_term_memory.copy()
    
    def get_short_term_memory_str(self) -> str:
        """获取短期记忆的字符串形式"""
        memory_str = ""
        for item in self.short_term_memory:
            memory_str += f"User: {item['user']}\nAssistant: {item['assistant']}\n\n"
        return memory_str.strip()
    
    def clear_short_term_memory(self) -> None:
        """清空短期记忆"""
        self.short_term_memory = []
    
    def get_memory_count(self) -> int:
        """获取记忆数量"""
        return self.collection.count()
    
    def export_memories(self, export_path: str) -> None:
        """导出记忆到JSON文件"""
        # 获取所有记忆
        results = self.collection.get()
        
        # 格式化记忆
        memories = []
        for i in range(len(results['ids'])):
            memories.append({
                'id': results['ids'][i],
                'content': results['documents'][i],
                'metadata': results['metadatas'][i]
            })
        
        # 写入文件
        with open(export_path, 'w', encoding='utf-8') as f:
            json.dump(memories, f, ensure_ascii=False, indent=2)
    
    def import_memories(self, import_path: str) -> None:
        """从JSON文件导入记忆"""
        with open(import_path, 'r', encoding='utf-8') as f:
            memories = json.load(f)
        
        # 批量添加记忆
        documents = [memory['content'] for memory in memories]
        metadatas = [memory['metadata'] for memory in memories]
        ids = [memory['id'] for memory in memories]
        
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        self.client.persist()
    
    def delete_memory(self, memory_id: str) -> None:
        """删除特定记忆"""
        # 使用后台写入删除记忆
        self.write_queue.put(('delete', {
            'id': memory_id
        }))
    
    def auto_clean_memories(self, min_weight: float = 0.1, max_memories: int = 1000) -> int:
        """自动清理低价值记忆
        
        Args:
            min_weight: 最小记忆权重阈值，低于该值的记忆将被清理
            max_memories: 最大记忆数量，超过该数量时，按权重排序保留前max_memories个
        
        Returns:
            被清理的记忆数量
        """
        # 获取所有记忆
        results = self.collection.get()
        total_memories = len(results['ids'])
        
        if total_memories == 0:
            return 0
        
        # 计算需要清理的记忆
        memories_to_clean = []
        
        # 1. 清理权重低于阈值的记忆
        for i in range(total_memories):
            memory_id = results['ids'][i]
            metadata = results['metadatas'][i]
            
            if metadata.get('weight', 1.0) < min_weight:
                memories_to_clean.append(memory_id)
        
        # 2. 如果记忆数量超过最大值，按权重排序，保留前max_memories个
        if total_memories - len(memories_to_clean) > max_memories:
            # 创建记忆列表，包含ID和权重
            memory_list = []
            for i in range(total_memories):
                memory_id = results['ids'][i]
                if memory_id not in memories_to_clean:
                    metadata = results['metadatas'][i]
                    memory_list.append((memory_id, metadata.get('weight', 1.0)))
            
            # 按权重降序排序
            memory_list.sort(key=lambda x: x[1], reverse=True)
            
            # 保留前max_memories个，其余添加到清理列表
            for memory_id, _ in memory_list[max_memories:]:
                memories_to_clean.append(memory_id)
        
        # 执行清理
        if memories_to_clean:
            # 使用后台写入删除记忆
            for memory_id in memories_to_clean:
                self.write_queue.put(('delete', {
                    'id': memory_id
                }))
        
        return len(memories_to_clean)
    
    def clear_all_memories(self) -> None:
        """清空所有记忆"""
        # 获取所有记忆ID
        all_ids = self.collection.get()['ids']
        
        # 使用后台写入删除所有记忆
        for memory_id in all_ids:
            self.write_queue.put(('delete', {
                'id': memory_id
            }))
        
        # 清空短期记忆
        self.short_term_memory = []

# 使用示例
if __name__ == "__main__":
    config = {
        "memory_dir": "./data/memories",
        "embedding_model": "all-MiniLM-L6-v2"
    }
    
    memory_system = MemorySystem(config)
    
    # 添加对话记忆
    memory_system.add_dialog_memory("你好", "你好！我是你的智能助手。")
    memory_system.add_dialog_memory("今天天气怎么样？", "今天天气晴朗，温度适宜。")
    
    # 搜索相关记忆
    relevant_memories = memory_system.search_memories("天气", n_results=2)
    print("相关记忆：")
    for memory in relevant_memories:
        print(f"- {memory['content']} (相似度: {1 - memory['distance']:.2f})")
    
    # 获取短期记忆
    print("\n短期记忆：")
    print(memory_system.get_short_term_memory_str())
