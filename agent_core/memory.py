import os
import json
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
from datetime import datetime

class MemorySystem:
    def __init__(self, config: Dict[str, Any]):
        self.memory_dir = config.get('memory_dir', './data/memories')
        self.embedding_model = config.get('embedding_model', 'all-MiniLM-L6-v2')
        self.collection_name = config.get('collection_name', 'agent_memories')
        self.max_memory_length = config.get('max_memory_length', 1000)
        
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
    
    def add_memory(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """添加记忆到向量数据库"""
        if metadata is None:
            metadata = {}
        
        # 添加时间戳
        metadata['timestamp'] = datetime.now().isoformat()
        
        # 生成唯一ID
        memory_id = f"memory_{int(datetime.now().timestamp() * 1000)}"
        
        # 添加到向量数据库
        self.collection.add(
            documents=[content],
            metadatas=[metadata],
            ids=[memory_id]
        )
        
        # 持久化
        self.client.persist()
        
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
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=kwargs.get('where', None)
        )
        
        # 格式化结果
        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append({
                'id': results['ids'][0][i],
                'content': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i]
            })
        
        return formatted_results
    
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
        self.collection.delete(ids=[memory_id])
        self.client.persist()
    
    def clear_all_memories(self) -> None:
        """清空所有记忆"""
        self.collection.delete(ids=self.collection.get()['ids'])
        self.short_term_memory = []
        self.client.persist()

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
