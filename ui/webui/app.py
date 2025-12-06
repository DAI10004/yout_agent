# app.py
import streamlit as st
import json
import os
import time
import requests
import yaml
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

# ------------------------ 工具函数 ------------------------

# 加载历史记录
def load_history(path=None):
    if path is None:
        path = CFG["paths"]["history_path"] if "paths" in CFG and "history_path" in CFG["paths"] else "./data/history.json"
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except:
            return []

# 保存历史记录
def save_history(history, path=None):
    if path is None:
        path = CFG["paths"]["history_path"] if "paths" in CFG and "history_path" in CFG["paths"] else "./data/history.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

# 追加LoRA训练数据对
def append_lora_pair(user_text, assistant_text, path=None):
    if path is None:
        path = CFG["paths"]["lora_dataset_path"] if "paths" in CFG and "lora_dataset_path" in CFG["paths"] else "./data/lora_data.jsonl"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pair = {"instruction": user_text, "output": assistant_text}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(pair, ensure_ascii=False) + "\n")

# 获取Chroma集合
def get_chroma_collection(memory_dir=None):
    if memory_dir is None:
        memory_dir = CFG["memory_config"]["memory_dir"] if "memory_config" in CFG and "memory_dir" in CFG["memory_config"] else "./memory/chroma"
    os.makedirs(memory_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=memory_dir)
    # default embedding fn uses sentence-transformers inside if available; else we fallback
    try:
        ef = embedding_functions.DefaultEmbeddingFunction()
        collection = client.get_or_create_collection("memories", embedding_function=ef)
    except Exception:
        collection = client.get_or_create_collection("memories")
    return collection

# 添加记忆
def add_memory(collection, text, meta=None):
    uid = str(abs(hash(text)))
    try:
        collection.add(documents=[text], ids=[uid], metadatas=[meta or {}])
    except Exception:
        # duplicates or other issues
        pass

# 查询记忆
def query_memory(collection, query_text, n=5):
    try:
        res = collection.query(query_texts=[query_text], n_results=n)
        docs = res.get("documents", [[]])[0]
        return docs
    except Exception:
        return []

# load config
with open("config.json", "r", encoding="utf-8") as f:
    CFG = json.load(f)

MODEL_NAME = CFG["llm_config"]["model_name"]
USE_OLLAMA = CFG["llm_config"].get("use_ollama", False)

# 可选导入transformers，仅在不使用Ollama时需要
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
except ImportError:
    if not USE_OLLAMA:
        st.error("未安装transformers库，无法使用本地模型。请安装transformers或设置use_ollama=true")

# 检查Ollama服务状态
def check_ollama_status():
    if not USE_OLLAMA:
        return True
    try:
        ollama_url = CFG["llm_config"].get("ollama_url", "http://localhost:11434")
        r = requests.get(f"{ollama_url}/api/tags", timeout=5)
        return r.status_code == 200
    except:
        return False

# 获取可用模型
def get_available_models():
    if not USE_OLLAMA:
        return ["qwen:1.5b-chat", "mistral:7b", "llama3:8b"]
    try:
        ollama_url = CFG["llm_config"].get("ollama_url", "http://localhost:11434")
        r = requests.get(f"{ollama_url}/api/tags", timeout=5)
        if r.status_code == 200:
            return [model["name"] for model in r.json()["models"]]
        else:
            return ["qwen:1.5b-chat", "mistral:7b", "llama3:8b"]
    except:
        return ["qwen:1.5b-chat", "mistral:7b", "llama3:8b"]

# 计算动态统计信息
def get_dynamic_stats():
    # 记忆数量
    memory = get_chroma_collection()
    memory_count = 0
    if memory:
        try:
            memory_count = memory.count()
        except:
            memory_count = 0
    
    # 对话历史总数
    history = load_history()
    history_count = len(history)
    
    # 当前对话长度
    messages_length = len(st.session_state.messages) if "messages" in st.session_state else 0
    
    # 微调数据数量
    lora_data_path = CFG["paths"].get("lora_dataset_path", "./data/lora_data.jsonl")
    lora_count = 0
    if os.path.exists(lora_data_path):
        with open(lora_data_path, "r", encoding="utf-8") as f:
            lora_count = sum(1 for _ in f)
    
    return {
        "memory_count": memory_count,
        "history_count": history_count,
        "messages_length": messages_length,
        "lora_count": lora_count
    }

# 初始化会话状态
if "messages" not in st.session_state:
    st.session_state.messages = []
    
if "ollama_status" not in st.session_state:
    st.session_state.ollama_status = check_ollama_status()
    
if "available_models" not in st.session_state:
    st.session_state.available_models = get_available_models()
    
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "chat"

# ------------------------ 自定义CSS样式 ------------------------
custom_css = """
<style>
/* 全局样式 */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* {
    font-family: 'Inter', 'Microsoft YaHei', sans-serif !important;
}

body {
    background-color: #1E1E1E !important;
    color: #F5F5F5 !important;
}

/* 标题样式 */
h1, h2, h3, h4, h5, h6 {
    font-size: 24px !important;
    font-weight: 700 !important;
    color: #F5F5F5 !important;
}

h2 {
    font-size: 20px !important;
}

h3 {
    font-size: 16px !important;
}

/* 侧边栏样式 */
.stSidebar {
    background-color: #2D2D2D !important;
    width: 300px !important;
    border-right: 1px solid #3D3D3D !important;
}

/* 品牌区 */
.brand-container {
    text-align: center;
    margin-bottom: 20px;
    padding: 15px;
}

.brand-icon {
    font-size: 40px;
    animation: breathe 3s ease-in-out infinite;
    display: block;
    margin: 0 auto 10px;
}

.brand-name {
    font-size: 20px;
    font-weight: 700;
    background: linear-gradient(135deg, #8A9FD1 0%, #6A7FC8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

@keyframes breathe {
    0%, 100% { opacity: 0.8; }
    50% { opacity: 1; }
}

/* 模块分隔 */
.module-separator {
    display: flex;
    align-items: center;
    margin: 20px 0;
    gap: 10px;
}

.module-separator::before {
    content: '';
    flex: 1;
    height: 2px;
    background: linear-gradient(90deg, transparent 0%, #8A9FD1 50%, transparent 100%);
}

.module-separator::after {
    content: '';
    flex: 1;
    height: 2px;
    background: linear-gradient(90deg, transparent 0%, #8A9FD1 50%, transparent 100%);
}

/* 滑块样式 */
.stSlider > div > div {
    background-color: #E0E6F0 !important;
    border-radius: 8px !important;
}

.stSlider > div > div > div {
    background-color: #8A9FD1 !important;
    border-radius: 8px !important;
    width: 20px !important;
    height: 20px !important;
}

.stSlider > div > div > div:hover {
    transform: scale(1.1) !important;
    transition: transform 0.2s ease;
}

/* 按钮样式 */
.stButton > button {
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease;
    background-color: #8A9FD1 !important;
    color: white !important;
}

/* 应用配置按钮 */
.apply-btn {
    background-color: #8A9FD1 !important;
    color: white !important;
}

.apply-btn:hover {
    background-color: #6A7FC8 !important;
    box-shadow: 0 4px 12px rgba(138, 159, 209, 0.3) !important;
}

/* 清除对话按钮 */
.clear-btn {
    background-color: #FF7875 !important;
    color: white !important;
}

.clear-btn:hover {
    background-color: #FF5252 !important;
    box-shadow: 0 4px 12px rgba(255, 120, 117, 0.3) !important;
}

.clear-btn:active {
    transform: scale(0.98) !important;
    transition: transform 0.1s ease;
}

/* 统计卡片 */
.stats-card {
    background-color: #2D2D2D;
    padding: 15px;
    border-radius: 8px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
    margin: 10px 0;
    border: 1px solid #3D3D3D;
}

.stats-item {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 8px 0;
}

.stats-value {
    font-weight: 700;
    color: #8A9FD1;
    margin-left: auto;
}

/* 聊天区样式 */
.chat-container {
    max-width: 800px;
    margin: 0 auto;
    padding: 20px;
}

/* 聊天气泡 */
.message-bubble {
    margin: 10px 0;
    padding: 12px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
    animation: slideIn 0.3s ease-out;
    position: relative;
    max-width: 70%;
}

@keyframes slideIn {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.user-bubble {
    background-color: #343541;
    margin-left: auto;
    border-bottom-right-radius: 6px;
    text-align: left;
    color: #F5F5F5;
}

.assistant-bubble {
    background-color: #444654;
    margin-right: auto;
    border-bottom-left-radius: 6px;
    text-align: left;
    color: #F5F5F5;
}

/* 复制按钮 */
.copy-btn {
    position: absolute;
    top: 5px;
    right: 5px;
    opacity: 0;
    transition: opacity 0.2s ease;
    background: transparent;
    border: none;
    font-size: 12px;
    cursor: pointer;
    color: #999;
}

.message-bubble:hover .copy-btn {
    opacity: 1;
}

/* 空状态 */
.empty-state {
    text-align: center;
    padding: 60px 20px;
    color: #999;
}

.empty-state-icon {
    font-size: 60px;
    margin-bottom: 20px;
    animation: bounce 2s ease-in-out infinite;
}

@keyframes bounce {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-10px); }
}

/* 输入框 */
.stTextInput > div > div > input {
    border-radius: 18px !important;
    border: 1px solid #3D3D3D !important;
    padding: 14px 20px !important;
    font-size: 15px;
    background-color: #343541 !important;
    color: #F5F5F5 !important;
}

.stTextInput > div > div > input:focus,
.stTextInput > div > div > input:hover {
    border-color: #10A37F !important;
    box-shadow: 0 0 0 2px rgba(16, 163, 127, 0.2) !important;
    background-color: #343541 !important;
    color: #F5F5F5 !important;
}

/* 加载状态 */
.loading-container {
    display: flex;
    align-items: center;
    gap: 10px;
    color: #8A9FD1;
    font-weight: 500;
}

.loading-text {
    background: linear-gradient(90deg, #8A9FD1 0%, #6A7FC8 50%, #8A9FD1 100%);
    background-size: 200% 200%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: gradientShift 2s ease-in-out infinite;
}

@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* 状态提示 */
.custom-alert {
    position: fixed;
    bottom: 20px;
    right: 20px;
    padding: 12px 20px;
    border-radius: 8px;
    background-color: white;
    border-left: 4px solid #8A9FD1;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    z-index: 1000;
    animation: slideUp 0.3s ease-out;
}

@keyframes slideUp {
    from {
        opacity: 0;
        transform: translateY(20px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* 页脚 */
.footer {
    text-align: center;
    margin-top: 40px;
    padding-top: 20px;
    border-top: 1px solid #E0E6F0;
    color: #999;
    font-size: 12px;
}

/* 深色模式切换 */
.theme-toggle {
    position: fixed;
    bottom: 20px;
    left: 20px;
    padding: 10px 15px;
    border-radius: 20px;
    background-color: white;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
    cursor: pointer;
    font-size: 14px;
    font-weight: 500;
    transition: all 0.2s ease;
    z-index: 1000;
}

.theme-toggle:hover {
    transform: scale(1.05);
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
}
</style>
"""

st.markdown(custom_css, unsafe_allow_html=True)

# ------------------------ 主应用 ------------------------

# 页面配置
st.set_page_config(page_title="Your Agent", layout="wide", initial_sidebar_state="expanded")

# 侧边栏
with st.sidebar:
    # 品牌区
    st.markdown('<div class="brand-container"><div class="brand-icon">🤖</div><div class="brand-name">Your Agent</div></div>', unsafe_allow_html=True)
    
    # Ollama状态提示
    ollama_status = check_ollama_status()
    if not ollama_status and USE_OLLAMA:
        st.warning("⚠️ Ollama服务未运行，请确保Ollama已启动")
    
    # 模块：智能体信息
    st.markdown('<div class="module-separator">ℹ️</div>', unsafe_allow_html=True)
    st.subheader("🤯 智能体信息")
    
    # 获取AI名称
    try:
        with open("data/persona_seed/personality.txt", "r", encoding="utf-8") as f:
            lines = f.readlines()
            ai_name = "AI助手"
            for line in lines:
                if line.startswith("Name:"):
                    ai_name = line.split(":")[1].strip().split(" (")[0].strip()
    except:
        ai_name = "AI助手"
    
    st.write(f"**名称**: {ai_name}")
    st.write(f"**当前模型**: {MODEL_NAME}")
    st.write(f"**Ollama状态**: {'✅ 运行中' if ollama_status else '❌ 未运行'}")
    
    # 模块：配置选项
    st.markdown('<div class="module-separator">⚙️</div>', unsafe_allow_html=True)
    st.subheader("⚙️ 配置选项")
    
    # 配置滑块
    temperature = st.slider("温度", min_value=0.1, max_value=1.0, value=0.7, step=0.1)
    max_history = st.slider("最大对话历史", min_value=1, max_value=20, value=5, step=1)
    
    # 模型选择
    selected_model = st.selectbox("选择模型", st.session_state.available_models, index=st.session_state.available_models.index(MODEL_NAME) if MODEL_NAME in st.session_state.available_models else 0)
    
    # 应用配置按钮
    if st.button("应用配置", key="apply_config", help="应用当前配置"):
        # 更新配置文件
        CFG["llm_config"]["model_name"] = selected_model
        with open("config.json", "w", encoding="utf-8") as f:
            json.dump(CFG, f, ensure_ascii=False, indent=2)
        
        # 更新会话状态
        st.session_state.MODEL_NAME = selected_model
        st.markdown('<div class="custom-alert">配置已应用 ✅</div>', unsafe_allow_html=True)
        st.rerun()
    
    # 清除对话按钮
    if st.button("清除对话", key="clear_dialog", type="primary", help="清除当前对话历史"):
        # 安全访问session state
        if "messages" in st.session_state:
            st.session_state.messages = []
        st.markdown('<div class="custom-alert">对话已清除 ✅</div>', unsafe_allow_html=True)

# 主内容区 - 标签页
main_tab1, main_tab2, main_tab3 = st.tabs(["💬 聊天", "🧠 记忆管理", "📊 统计信息"])

with main_tab1:
    # 主聊天区
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    # 标题
    st.title("与你的电子伴侣聊天")
    
    # 加载历史
    history = load_history()
    
    # 显示聊天记录
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if not st.session_state.messages:
        # 空状态
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">🤖</div>
            <h3>👋 还没有对话哦～</h3>
            <p>快来和你的电子伴侣打个招呼吧！💬</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # 显示消息
        for i, message in enumerate(st.session_state.messages):
            # 用户消息
            st.markdown(f"""
            <div class="message-bubble user-bubble">
                <div class="message-avatar user-avatar">你</div>
                <div class="message-content">
                    <strong>你</strong>
                    <p>{message['user']}</p>
                </div>
                <button class="copy-btn" onclick="navigator.clipboard.writeText('{message['user']}')">📋</button>
            </div>
            """, unsafe_allow_html=True)
            
            # 助手消息
            st.markdown(f"""
            <div class="message-bubble assistant-bubble">
                <div class="message-avatar assistant-avatar">🤖</div>
                <div class="message-content">
                    <strong>{ai_name}</strong>
                    <p>{message['assistant']}</p>
                </div>
                <button class="copy-btn" onclick="navigator.clipboard.writeText('{message['assistant']}')">📋</button>
            </div>
            """, unsafe_allow_html=True)
    
    # 输入框
    user_input = st.text_input(
        "和你的电子伴侣聊聊吧～💬",
        key="user_input",
        placeholder="和你的电子伴侣聊聊吧～💬"
    )
    
    if user_input:
        # 显示加载状态
        loading_placeholder = st.empty()
        loading_placeholder.markdown(
            '<div class="loading-container"><span class="loading-text">🤖 正在翻阅记忆...</span></div>',
            unsafe_allow_html=True
        )
        
        # retrieve related memories
        memory = get_chroma_collection()
        related = memory.query(query_texts=[user_input], n_results=3) if memory else []
        related_texts = []
        if related:
            related_texts = related.get("documents", [[]])[0]
        context = "\n".join(related_texts)
        
        # build prompt
        system_prompt = ""
        try:
            with open("data/persona_seed/personality.txt", "r", encoding="utf-8") as f:
                system_prompt = f.read()
        except:
            system_prompt = "You are a helpful assistant."
        
        prompt = f"{system_prompt}\n\n相关记忆：\n{context}\n\n用户：{user_input}\n\n助手："
        
        # 模型生成
        if USE_OLLAMA:
            # minimal Ollama local API call
            import requests
            # 使用正确的 Ollama API 路径和配置
            ollama_url = CFG["llm_config"].get("ollama_url", "http://localhost:11434")
            payload = {"model": MODEL_NAME, "prompt": prompt, "stream": False, "max_tokens": 256}
            try:
                r = requests.post(f"{ollama_url}/api/generate", json=payload, timeout=20)
                reply = r.json().get("response", "").strip()
            except Exception as e:
                reply = f"错误：无法调用 Ollama，本地模型不可用。{str(e)}"
        else:
            # 这里可以添加本地模型加载和生成逻辑
            reply = f"我收到了你的消息：{user_input}\n\n（本地模型生成逻辑待实现）"
        
        # 清除加载状态
        loading_placeholder.empty()
        
        # 添加到会话状态
        st.session_state.messages.append({"user": user_input, "assistant": reply})
        
        # persist
        history.append({"user": user_input, "assistant": reply})
        save_history(history)
        
        # memory
        try:
            add_memory(memory, user_input)
        except Exception:
            pass
        
        # append for LoRA training later
        append_lora_pair(user_input, reply)
    
    # 关闭主聊天区容器
    st.markdown('</div>', unsafe_allow_html=True)

with main_tab2:
    # 记忆管理
    st.title("🧠 记忆管理")
    
    memory = get_chroma_collection()
    
    # 记忆查询
    st.subheader("查询记忆")
    query = st.text_input("输入关键词查询记忆")
    if st.button("查询", key="query_memory"):
        if query:
            results = query_memory(memory, query, n=5)
            if results:
                with st.expander("查询结果", expanded=True):
                    for i, result in enumerate(results):
                        st.write(f"**记忆 {i+1}:** {result}")
            else:
                st.info("没有找到相关记忆")
    
    # 记忆统计
    st.subheader("记忆统计")
    try:
        memory_count = memory.count() if memory else 0
        st.write(f"**总记忆数量**: {memory_count}")
    except Exception as e:
        st.error(f"获取记忆数量失败: {str(e)}")
    
    # 导出记忆
    if st.button("导出记忆", key="export_memory"):
        try:
            results = memory.get() if memory else None
            if results and "documents" in results:
                with open("memory_export.json", "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                st.markdown('<div class="custom-alert">记忆导出成功 ✅</div>', unsafe_allow_html=True)
        except Exception as e:
            st.error(f"导出记忆失败: {str(e)}")
    
    # 清除记忆
    if st.button("清除所有记忆", key="clear_memory", type="secondary"):
        try:
            if memory:
                memory.delete(where={"*": ["*"]})
            st.markdown('<div class="custom-alert">记忆已清除 ✅</div>', unsafe_allow_html=True)
        except Exception as e:
            st.error(f"清除记忆失败: {str(e)}")

with main_tab3:
    # 统计信息
    st.title("📊 统计信息")
    
    # 动态统计
    stats = get_dynamic_stats()
    
    # 统计卡片
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="stats-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="stats-item">🧠 记忆数量 <span class="stats-value">{stats["memory_count"]}</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="stats-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="stats-item">💬 当前对话长度 <span class="stats-value">{stats["messages_length"]}</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="stats-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="stats-item">📝 历史对话总数 <span class="stats-value">{stats["history_count"]}</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="stats-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="stats-item">🔧 LoRA 数据量 <span class="stats-value">{stats["lora_count"]}</span></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # 历史对话趋势
    st.subheader("历史对话趋势")
    history = load_history()
    if history:
        # 简单的对话数量统计
        st.write(f"**总对话次数**: {len(history)}")
        st.write(f"**最近对话**: {history[-1] if history else '无'}")
    else:
        st.info("还没有对话历史")

# 页脚
st.markdown("""
<div class="footer">
    <p>📝 Your Agent — 带个人性格的电子伴侣智能体</p>
    <p>© 2025 Personal AI Project</p>
</div>
""", unsafe_allow_html=True)
