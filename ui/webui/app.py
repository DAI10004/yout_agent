# app.py
import streamlit as st
import json
import os
import time
import requests

# 添加项目根目录到Python路径
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

# 导入自定义日志配置
from logging_config import logger

# ------------------------ 应用基础设置 ------------------------
# 获取当前文件目录，确保从任何位置运行都能正常工作
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 项目根目录
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, '../../'))

# 确保在项目根目录运行，解决相对路径问题
os.chdir(ROOT_DIR)

# ------------------------ 配置加载 ------------------------
# 使用缓存装饰器加载配置文件
@st.cache_data(ttl=3600, show_spinner=False)  # 缓存1小时
def load_config(config_path="config.json"):
    """加载配置文件，带缓存"""
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        # 确保使用llama3模型
        if "llm_config" not in cfg:
            cfg["llm_config"] = {
                "model_name": "llama3:8b",
                "use_ollama": True,
                "ollama_url": "http://localhost:11434"
            }
        else:
            cfg["llm_config"]["model_name"] = "llama3:8b"  # 强制使用llama3
        return cfg
    else:
        # 默认配置，确保使用llama3
        cfg = {
            "llm_config": {
                "model_name": "llama3:8b",
                "use_ollama": True,
                "ollama_url": "http://localhost:11434"
            },
            "memory_config": {
                "memory_dir": "./memory/chroma",
                "embedding_model": "all-MiniLM-L6-v2"
            },
            "paths": {
                "history_path": "./data/history.json",
                "lora_dataset_path": "./data/lora_data.jsonl",
                "lora_output_dir": "./model/lora"
            },
            "server": {
                "port": 8501
            }
        }
        # 保存默认配置
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        return cfg

# 加载配置
CFG = load_config()

MODEL_NAME = CFG["llm_config"]["model_name"]
USE_OLLAMA = CFG["llm_config"].get("use_ollama", True)

# ------------------------ 工具函数 ------------------------

# 延迟导入chromadb，加速启动
@st.cache_resource(show_spinner=False)
def lazy_import_chromadb():
    """延迟导入chromadb，避免启动时阻塞，带缓存"""
    import chromadb
    from chromadb.utils import embedding_functions
    return chromadb, embedding_functions

# 加载历史记录
@st.cache_data(ttl=300, show_spinner=False)  # 缓存5分钟
def load_history(path=None):
    if path is None:
        path = CFG["paths"]["history_path"]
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
        path = CFG["paths"]["history_path"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

# 追加LoRA训练数据对
def append_lora_pair(user_text, assistant_text, path=None):
    if path is None:
        path = CFG["paths"]["lora_dataset_path"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pair = {"instruction": user_text, "output": assistant_text}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(pair, ensure_ascii=False) + "\n")

# 获取Chroma集合
@st.cache_resource(show_spinner=False)
def get_chroma_collection(memory_dir=None):
    """延迟初始化Chroma集合，加速启动，带缓存"""
    if memory_dir is None:
        memory_dir = CFG["memory_config"]["memory_dir"]
    os.makedirs(memory_dir, exist_ok=True)
    # 延迟导入chromadb
    chromadb, embedding_functions = lazy_import_chromadb()
    
    client = chromadb.PersistentClient(path=memory_dir)
    # 快速创建集合，使用默认配置
    try:
        collection = client.get_or_create_collection("memories")
    except Exception:
        # 简化初始化，避免复杂配置
        collection = client.get_or_create_collection("memories")
    return collection

# 添加记忆
def add_memory(collection, text, meta=None):
    uid = str(abs(hash(text)))
    try:
        collection.add(documents=[text], ids=[uid], metadatas=[meta or {}])
    except Exception:
        # duplicates or other issues, skip silently
        pass

# 查询记忆
def query_memory(collection, query_text, n=3):
    """优化查询，减少返回数量，加速响应"""
    try:
        res = collection.query(query_texts=[query_text], n_results=n)
        docs = res.get("documents", [[]])[0]
        return docs
    except Exception:
        return []

# 检查Ollama服务状态（异步检查，不阻塞启动）
@st.cache_data(ttl=60, show_spinner=False)  # 缓存1分钟
def check_ollama_status(ollama_url):
    """快速检查Ollama状态，超时时间短，带缓存"""
    if not USE_OLLAMA:
        return True
    try:
        r = requests.get(f"{ollama_url}/api/tags", timeout=2)  # 缩短超时时间
        return r.status_code == 200
    except:
        return False

# 获取可用模型
@st.cache_data(ttl=300, show_spinner=False)  # 缓存5分钟
def get_available_models(ollama_url):
    """获取可用模型，默认包含llama3，带缓存"""
    default_models = ["llama3:8b"]
    if not USE_OLLAMA:
        return default_models
    try:
        r = requests.get(f"{ollama_url}/api/tags", timeout=2)
        if r.status_code == 200:
            models = [model["name"] for model in r.json()["models"]]
            # 确保llama3在列表中
            if "llama3:8b" not in models:
                models.insert(0, "llama3:8b")
            return models
        else:
            return default_models
    except:
        return default_models

# 缓存LLMBackend实例
@st.cache_resource(show_spinner=False)
def get_llm_backend(llm_config):
    """获取LLMBackend实例，带缓存"""
    from agent_core.llm_backend import LLMBackend
    return LLMBackend(llm_config)

# 计算动态统计信息（优化版）
def get_dynamic_stats():
    """优化统计信息计算，减少IO操作"""
    # 记忆数量 - 延迟加载，避免启动时初始化chromadb
    memory_count = 0
    
    # 对话历史总数 - 快速计算
    history_count = 0
    try:
        history = load_history()
        history_count = len(history)
    except:
        pass
    
    # 当前对话长度
    messages_length = len(st.session_state.messages) if "messages" in st.session_state else 0
    
    # 微调数据数量 - 优化计算，减少IO
    lora_count = 0
    try:
        lora_path = CFG["paths"]["lora_dataset_path"]
        if os.path.exists(lora_path):
            # 快速统计行数，避免逐行读取
            with open(lora_path, "rb") as f:
                lora_count = sum(1 for _ in f)
    except:
        pass
    
    return {
        "memory_count": memory_count,
        "history_count": history_count,
        "messages_length": messages_length,
        "lora_count": lora_count
    }

# ------------------------ 会话状态初始化 ------------------------
# 最小化启动时的计算量
if "messages" not in st.session_state:
    st.session_state.messages = []
    
if "ollama_status" not in st.session_state:
    st.session_state.ollama_status = False  # 延迟检查，加速启动
    
if "available_models" not in st.session_state:
    st.session_state.available_models = ["llama3:8b"]  # 先使用默认值，后续异步更新
    
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "chat"

# ------------------------ 端口处理 ------------------------
def get_available_port():
    """获取可用端口，处理端口冲突"""
    import socket
    from contextlib import closing
    
    # 尝试默认端口
    default_port = CFG.get("server", {}).get("port", 8501)
    
    # 检查端口是否可用
    for port in range(default_port, default_port + 5):
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(('127.0.0.1', port)) != 0:
                return port
    return default_port

# ------------------------ 加载外部CSS样式 ------------------------

# 获取当前文件目录
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 加载样式文件
def load_css(file_path):
    """从文件加载CSS样式"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

# 加载主要样式
styles_css = load_css(os.path.join(CURRENT_DIR, 'static/styles.css'))
# 加载动画样式
animations_css = load_css(os.path.join(CURRENT_DIR, 'static/animations.css'))

# 渲染CSS
st.markdown(f'<style>{styles_css}</style>', unsafe_allow_html=True)
st.markdown(f'<style>{animations_css}</style>', unsafe_allow_html=True)

# ------------------------ 导入组件 ------------------------
from components.chat_ui import ChatUI

# ------------------------ 主应用 ------------------------

# 页面配置
st.set_page_config(page_title="Your Agent", layout="wide", initial_sidebar_state="expanded")

# 侧边栏
with st.sidebar:
    # 品牌区
    st.markdown('<div class="brand-container"><div class="brand-icon">🤖</div><div class="brand-name">Your Agent</div></div>', unsafe_allow_html=True)
    
    # 异步检查Ollama状态，避免阻塞启动
    import threading
    
    def check_ollama_async():
        """异步检查Ollama状态"""
        ollama_url = CFG["llm_config"].get("ollama_url", "http://localhost:11434")
        ollama_status = check_ollama_status(ollama_url)
        st.session_state.ollama_status = ollama_status
        # 异步获取可用模型
        st.session_state.available_models = get_available_models(ollama_url)
    
    # 启动异步检查
    threading.Thread(target=check_ollama_async, daemon=True).start()
    
    # Ollama状态提示
    if not st.session_state.ollama_status and USE_OLLAMA:
        st.warning("⚠️ Ollama服务未运行，请确保Ollama已启动")
    
    # 模块：智能体信息
    st.markdown('<div class="module-separator">ℹ️</div>', unsafe_allow_html=True)
    st.subheader("🤯 智能体信息")
    
    # 获取AI名称
    ai_name = "AI助手"
    personality_path = os.path.join(ROOT_DIR, "data/persona_seed/personality.txt")
    if os.path.exists(personality_path):
        try:
            with open(personality_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                for line in lines:
                    if line.startswith("Name:"):
                        ai_name = line.split(":")[1].strip().split(" (")[0].strip()
                        break
        except:
            ai_name = "AI助手"
    
    st.write(f"**名称**: {ai_name}")
    st.write(f"**当前模型**: {MODEL_NAME}")
    st.write(f"**Ollama状态**: {'✅ 运行中' if st.session_state.ollama_status else '❌ 未运行'}")
    
    # 模块：配置选项
    st.markdown('<div class="module-separator">⚙️</div>', unsafe_allow_html=True)
    st.subheader("⚙️ 配置选项")
    
    # Ollama设置
    st.markdown("### 🦙 Ollama 设置")
    
    # 获取当前Ollama配置
    ollama_url = CFG["llm_config"].get("ollama_url", "http://localhost:11434")
    ollama_timeout = CFG["llm_config"].get("timeout", 60)
    
    # Ollama服务地址输入
    new_ollama_url = st.text_input(
        "Ollama 服务地址",
        value=ollama_url,
        help="Ollama API服务地址，默认：http://localhost:11434"
    )
    
    # 超时时间滑块
    new_ollama_timeout = st.slider(
        "超时时间 (秒)",
        min_value=10,
        max_value=120,
        value=ollama_timeout,
        step=5,
        help="Ollama API请求超时时间"
    )
    
    # 连接测试按钮
    if st.button("🔍 测试连接", key="test_ollama_connection"):
        try:
            r = requests.get(f"{new_ollama_url}/api/tags", timeout=5)
            if r.status_code == 200:
                st.success("✅ 连接成功！Ollama服务正常运行")
                # 显示可用模型
                models = r.json()["models"]
                st.write(f"📦 可用模型 ({len(models)}个):")
                for model in models[:3]:  # 只显示前3个模型
                    st.write(f"   - {model['name']}")
                if len(models) > 3:
                    st.write(f"   - ... 还有 {len(models) - 3} 个模型")
            else:
                st.error(f"❌ 连接失败，状态码：{r.status_code}")
        except requests.exceptions.ConnectionError:
            st.error("❌ 连接失败，请检查Ollama服务是否启动或地址是否正确")
        except requests.exceptions.Timeout:
            st.error("❌ 连接超时，请检查Ollama服务是否正常运行")
        except Exception as e:
            st.error(f"❌ 连接失败：{str(e)}")
    
    st.markdown("---")
    
    # 模型和对话配置
    st.markdown("### 🤖 模型和对话配置")
    
    # 配置滑块
    temperature = st.slider("温度", min_value=0.1, max_value=1.0, value=0.7, step=0.1)
    max_history = st.slider("最大对话历史", min_value=1, max_value=20, value=5, step=1)
    
    # 模型选择 - 确保默认选中llama3
    available_models = st.session_state.available_models
    if MODEL_NAME not in available_models:
        available_models = [MODEL_NAME] + available_models
    selected_model = st.selectbox("选择模型", available_models, index=0)
    
    # 应用配置按钮
    if st.button("应用配置", key="apply_config", help="应用当前配置"):
        # 更新配置文件
        CFG["llm_config"]["model_name"] = selected_model
        CFG["llm_config"]["ollama_url"] = new_ollama_url
        CFG["llm_config"]["timeout"] = new_ollama_timeout
        
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(CFG, f, ensure_ascii=False, indent=2)
        
        # 重新检查Ollama状态
        threading.Thread(target=check_ollama_async, daemon=True).start()
        
        st.markdown('<div style="padding: 8px 16px; background-color: #4CAF50; color: white; border-radius: 8px; margin: 10px 0;">配置已应用 ✅</div>', unsafe_allow_html=True)
        st.rerun()
    
    # 清除对话按钮
    if st.button("清除对话", key="clear_dialog", type="secondary", help="清除当前对话历史"):
        # 安全访问session state
        if "messages" in st.session_state:
            st.session_state.messages = []
        st.markdown('<div style="padding: 8px 16px; background-color: #4CAF50; color: white; border-radius: 8px; margin: 10px 0;">对话已清除 ✅</div>', unsafe_allow_html=True)

# 主内容区 - 标签页
main_tab1, main_tab2, main_tab3, main_tab4 = st.tabs(["💬 聊天", "🧠 记忆管理", "📊 统计信息", "🎭 人格定制"])

with main_tab1:
    # 主聊天区
    st.markdown('<div style="max-width: 800px; margin: 0 auto; padding: 20px;">', unsafe_allow_html=True)
    
    # 标题
    st.title("与你的电子伴侣聊天")
    
    # 创建ChatUI实例
    chat_ui = ChatUI(ai_name)
    
    # 显示聊天记录
    chat_ui.render_chat_history(st.session_state.messages)
    
    # 输入框
    user_input, uploaded_image = chat_ui.render_input_field()
    
    # 处理图像上传和文本输入
    if user_input or uploaded_image:
        # 保存上传的图像到临时文件
        temp_image_path = None
        if uploaded_image:
            import tempfile
            temp_dir = tempfile.gettempdir()
            temp_image_path = os.path.join(temp_dir, uploaded_image.name)
            with open(temp_image_path, "wb") as f:
                f.write(uploaded_image.getbuffer())
        
        # 先将用户消息添加到会话状态
        message_content = user_input or "[图像输入]"
        st.session_state.messages.append({"user": message_content, "assistant": "", "image_path": temp_image_path})
        
        # 立即渲染用户消息
        chat_ui.render_chat_history(st.session_state.messages)
        
        # 显示加载状态
        loading_placeholder = st.empty()
        chat_ui.render_loading()
        
        # 延迟导入chromadb，加速启动
        memory = get_chroma_collection()
        
        # retrieve related memories (优化：减少返回数量)
        related_texts = query_memory(memory, message_content, n=3) if message_content else []
        context = "\n".join(related_texts)
        
        # 处理多模态输入
        multimodal_result = None
        if temp_image_path:
            from agent_core.multimodal_engine import MultimodalEngine
            multimodal_engine = MultimodalEngine(CFG["llm_config"])
            multimodal_result = multimodal_engine.process_multimodal_input(
                text=user_input,
                image_path=temp_image_path
            )
            
        # 情感分析（仅对文本输入）
        user_emotion = None
        empathetic_response = ""
        if message_content:
            from agent_core.emotion_engine import EmotionEngine
            emotion_engine = EmotionEngine()
            user_emotion = emotion_engine.analyze_emotion(message_content)  # 使用message_content代替user_input
            empathetic_response = emotion_engine.generate_empathetic_response(user_emotion)
        
        # 任务规划（仅对文本输入）
        task = {"type": "unknown"}
        if message_content:
            from agent_core.task_planner import TaskPlanner
            task_planner = TaskPlanner()
            task = task_planner.parse_task_request(message_content)
            
            # 如果是任务请求，添加到任务列表
            if task['type'] != 'unknown':
                # 简单的任务存储（实际应保存到文件或数据库）
                if 'tasks' not in st.session_state:
                    st.session_state.tasks = []
                st.session_state.tasks.append(task)
                
                # 在聊天界面显示任务确认
                st.markdown(f"""
                <div class="task-confirmation" style="background-color: #4CAF50; color: white; padding: 10px; border-radius: 8px; margin: 10px 0;">
                    ✅ 已创建{task['type']}：{task['content']}
                    {f"（{task['scheduled_time'].strftime('%Y-%m-%d %H:%M')}）" if 'scheduled_time' in task else ""}
                </div>
                """, unsafe_allow_html=True)
        
        # build prompt with multimodal context
        system_prompt = """
        你是一个友好的电子伴侣，具有个性化的人格。
        使用自然、友好的语言与用户交流，保持对话流畅。
        参考相关记忆，回答用户问题。
        注意：在回复中加入共情回应，表现出对用户情感的理解。
        共情回应：{empathetic_response}
        """
        
        try:
            # 尝试加载人格文件
            personality_path = os.path.join(ROOT_DIR, "data/persona_seed/personality.txt")
            if os.path.exists(personality_path):
                with open(personality_path, "r", encoding="utf-8") as f:
                    personality_content = f.read()
                    system_prompt = f"{personality_content}\n\n注意：在回复中加入共情回应，表现出对用户情感的理解。\n共情回应：{empathetic_response}"
        except:
            pass
        
        # 构建多模态提示
        if multimodal_result:
            prompt = f"{system_prompt}\n\n相关记忆：\n{context}\n\n多模态输入：\n{multimodal_result['combined']}\n\n助手："
        else:
            prompt = f"{system_prompt}\n\n相关记忆：\n{context}\n\n用户：{message_content}\n\n助手："
        
        # 模型生成
        reply = ""
        if USE_OLLAMA:
            try:
                llm_config = {
                    "backend_type": "ollama",
                    "model_name": MODEL_NAME,
                    "ollama_url": new_ollama_url,
                    "timeout": new_ollama_timeout
                }
                
                # 使用缓存的LLMBackend实例
                llm_backend = get_llm_backend(llm_config)
                
                # 测试连接
                if llm_backend.test_connection():
                    # 调用生成方法
                    reply = llm_backend.generate(
                        prompt,
                        max_tokens=256  # 减少生成token数量，加速响应
                    )
                else:
                    reply = "错误：无法连接到 Ollama 服务，请检查服务是否启动或配置是否正确"
            except Exception as e:
                reply = f"错误：模型生成失败。{str(e)}"
        else:
            # 本地模型生成逻辑
            reply = f"我收到了你的输入\n\n（本地模型生成逻辑待实现）"
        
        # 清除加载状态
        loading_placeholder.empty()
        
        # 更新会话状态中的助手回复
        st.session_state.messages[-1]["assistant"] = reply
        
        # 使用打字机效果渲染回复
        chat_ui.render_typing_effect(reply, f"assistant_{len(st.session_state.messages)-1}")
        
        # persist
        history = load_history()
        history.append({"user": message_content, "assistant": reply})
        save_history(history)
        
        # memory
        try:
            add_memory(memory, message_content)
        except Exception:
            pass
        
        # append for LoRA training later
        append_lora_pair(message_content, reply)
    
    # 关闭主聊天区容器
    st.markdown('</div>', unsafe_allow_html=True)

with main_tab2:
    # 记忆管理
    st.title("🧠 记忆管理")
    
    # 延迟加载chromadb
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
                st.success("记忆导出成功 ✅")
        except Exception as e:
            st.error(f"导出记忆失败: {str(e)}")
    
    # 清除记忆
    if st.button("清除所有记忆", key="clear_memory", type="secondary"):
        try:
            if memory:
                memory.delete(where={"*": ["*"]})
            st.success("记忆已清除 ✅")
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
        
        # 对话历史可视化
        try:
            import pandas as pd
            import matplotlib.pyplot as plt
            
            # 创建对话历史数据框
            df_history = pd.DataFrame(history)
            df_history['timestamp'] = pd.to_datetime('now')  # 简化处理，实际应从历史记录中获取时间戳
            df_history['date'] = df_history['timestamp'].dt.date
            
            # 按日期统计对话次数
            daily_conversations = df_history.groupby('date').size().reset_index(name='对话次数')
            
            # 显示对话趋势图
            st.line_chart(daily_conversations.set_index('date'))
        except Exception as e:
            st.write(f"图表生成失败: {str(e)}")
            st.write(f"**最近对话**: {history[-1] if history else '无'}")
    else:
        st.info("还没有对话历史")
    
    # 学习效果可视化
    st.subheader("学习效果可视化")
    
    # 学习进度指示器
    st.markdown("### 学习进度")
    
    # 模拟学习进度数据（实际应从学习策略模块获取）
    learning_progress = {
        'style_matching_score': 0.75,  # 风格匹配度分数（0-1）
        'memory_usage': 0.6,  # 记忆使用率（0-1）
        'personality_evolution': 0.5  # 人格演化程度（0-1）
    }
    
    # 风格匹配度
    st.markdown("#### 风格匹配度")
    st.progress(learning_progress['style_matching_score'])
    st.write(f"当前风格匹配度: {learning_progress['style_matching_score']*100:.1f}%")
    st.caption("智能体的回复风格与您的匹配程度")
    
    # 记忆使用率
    st.markdown("#### 记忆使用率")
    st.progress(learning_progress['memory_usage'])
    st.write(f"当前记忆使用率: {learning_progress['memory_usage']*100:.1f}%")
    st.caption("智能体已存储的记忆数量占总容量的比例")
    
    # 人格演化程度
    st.markdown("#### 人格演化程度")
    st.progress(learning_progress['personality_evolution'])
    st.write(f"当前人格演化程度: {learning_progress['personality_evolution']*100:.1f}%")
    st.caption("智能体的人格根据您的对话风格演化的程度")
    
    # 学习效果详情
    st.markdown("### 学习效果详情")
    
    # 模拟学习效果数据
    learning_metrics = {
        '对话风格学习': {
            '已学习特征': ['词汇偏好', '句式结构', '语气风格', '回复长度'],
            '学习状态': ['✅ 已掌握', '✅ 已掌握', '🔄 学习中', '✅ 已掌握']
        },
        '记忆系统': {
            '记忆类型': ['短期记忆', '中期记忆', '长期记忆'],
            '记忆数量': [20, 150, 350]
        }
    }
    
    # 显示学习效果表格
    try:
        # 对话风格学习情况
        style_df = pd.DataFrame(learning_metrics['对话风格学习'])
        st.markdown("#### 对话风格学习情况")
        st.dataframe(style_df, use_container_width=True)
        
        # 记忆系统使用情况
        memory_df = pd.DataFrame(learning_metrics['记忆系统'])
        st.markdown("#### 记忆系统使用情况")
        st.bar_chart(memory_df.set_index('记忆类型'))
    except Exception as e:
        st.write(f"学习效果详情生成失败: {str(e)}")
    
    # 学习建议
    st.markdown("### 学习建议")
    
    if len(history) < 10:
        st.info("建议：继续与智能体对话，让它更好地了解您的风格和偏好")
    elif learning_progress['style_matching_score'] < 0.8:
        st.info("建议：尝试使用更多样化的表达方式，帮助智能体学习更全面的风格")
    else:
        st.success("智能体已经很好地掌握了您的对话风格，继续保持对话，它会变得更加智能！")

with main_tab4:
    # 人格定制标签页
    st.title("🎭 人格定制")
    
    # 初始化会话状态
    if "personality_tag" not in st.session_state:
        st.session_state.personality_tag = ""
    if "temporary_personality" not in st.session_state:
        st.session_state.temporary_personality = ""
    if "custom_instructions" not in st.session_state:
        st.session_state.custom_instructions = []
    
    # 人格标签选择
    st.subheader("1. 选择人格标签")
    
    # 预定义的人格标签
    personality_tags = {
        "formal": {
            "name": "正式",
            "description": "说话正式、礼貌，适合商务场合"
        },
        "casual": {
            "name": "随意",
            "description": "说话随意、亲切，适合朋友聊天"
        },
        "humorous": {
            "name": "幽默",
            "description": "说话幽默、风趣，喜欢开玩笑"
        },
        "serious": {
            "name": "严肃",
            "description": "说话严肃、认真，注重事实和逻辑"
        },
        "gentle": {
            "name": "温柔",
            "description": "说话温柔、体贴，善于倾听"
        },
        "confident": {
            "name": "自信",
            "description": "说话自信、坚定，充满说服力"
        }
    }
    
    # 显示人格标签选择器
    col1, col2, col3 = st.columns(3)
    for tag_key, tag_info in list(personality_tags.items())[:3]:
        with col1:
            if st.button(f"{tag_info['name']}", key=f"tag_{tag_key}"):
                st.session_state.personality_tag = tag_key
    for tag_key, tag_info in list(personality_tags.items())[3:]:
        with col2:
            if st.button(f"{tag_info['name']}", key=f"tag_{tag_key}"):
                st.session_state.personality_tag = tag_key
    
    # 显示当前选择的人格标签
    if st.session_state.personality_tag:
        st.success(f"已选择人格标签：{personality_tags[st.session_state.personality_tag]['name']}")
        st.write(f"描述：{personality_tags[st.session_state.personality_tag]['description']}")
    
    # 临时人格指令词
    st.subheader("2. 临时人格指令词")
    
    # 输入临时人格指令词
    temp_personality = st.text_area(
        "输入临时人格指令词（本次对话有效）",
        value=st.session_state.temporary_personality,
        placeholder="例如：请用幽默、风趣的语气回答，就像和朋友聊天一样",
        height=100
    )
    
    # 保存临时人格指令词
    if st.button("应用临时人格", key="apply_temp_personality"):
        st.session_state.temporary_personality = temp_personality
        st.success("临时人格已应用（本次对话有效）")
    
    # 清除临时人格指令词
    if st.button("清除临时人格", key="clear_temp_personality"):
        st.session_state.temporary_personality = ""
        temp_personality = ""
        st.success("临时人格已清除")
    
    # 自定义人格指令词
    st.subheader("3. 自定义人格指令词")
    
    # 输入自定义人格指令词
    new_instruction = st.text_input(
        "添加自定义人格指令词",
        placeholder="例如：说话要简洁明了，避免冗长的表达"
    )
    
    # 添加自定义人格指令词
    if st.button("添加指令", key="add_instruction"):
        if new_instruction:
            st.session_state.custom_instructions.append(new_instruction)
            st.success("自定义指令已添加")
    
    # 显示当前自定义指令词列表
    if st.session_state.custom_instructions:
        st.write("当前自定义指令词：")
        for i, instruction in enumerate(st.session_state.custom_instructions):
            col1, col2 = st.columns([0.8, 0.2])
            with col1:
                st.write(f"{i+1}. {instruction}")
            with col2:
                if st.button("删除", key=f"del_instruction_{i}"):
                    st.session_state.custom_instructions.pop(i)
                    st.success("自定义指令已删除")
                    st.rerun()
    
    # 清除所有自定义指令词
    if st.button("清除所有指令", key="clear_all_instructions"):
        st.session_state.custom_instructions = []
        st.success("所有自定义指令已清除")
    
    # 人格预览
    st.subheader("4. 人格预览")
    
    # 显示当前人格设置
    st.write("当前人格设置：")
    
    # 构建当前人格预览
    personality_preview = ""
    
    # 添加人格标签设置
    if st.session_state.personality_tag:
        personality_preview += f"- 人格标签：{personality_tags[st.session_state.personality_tag]['name']}\n"
    
    # 添加临时人格指令
    if st.session_state.temporary_personality:
        personality_preview += f"- 临时指令：{st.session_state.temporary_personality}\n"
    
    # 添加自定义指令
    if st.session_state.custom_instructions:
        personality_preview += "- 自定义指令：\n"
        for instruction in st.session_state.custom_instructions:
            personality_preview += f"  • {instruction}\n"
    
    if personality_preview:
        st.info(personality_preview)
    else:
        st.info("尚未设置任何人格选项，使用默认人格")

# 页脚
st.markdown("""
<div style="text-align: center; margin-top: 40px; padding-top: 20px; border-top: 1px solid #E0E6F0; color: #999; font-size: 12px;">
    <p>📝 Your Agent — 带个人性格的电子伴侣智能体</p>
    <p>© 2025 Personal AI Project</p>
</div>
""", unsafe_allow_html=True)

# ------------------------ 端口冲突提示 ------------------------
# 检查端口是否可用
import socket
from contextlib import closing

def check_port_available(port):
    """检查端口是否可用"""
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return sock.connect_ex(('127.0.0.1', port)) != 0

# 提示用户如果遇到端口冲突的解决方案
def show_port_conflict_hint():
    """显示端口冲突提示"""
    default_port = CFG.get("server", {}).get("port", 8501)
    if not check_port_available(default_port):
        # 找到可用端口
        available_port = get_available_port()
        st.sidebar.warning(f"⚠️ 端口 {default_port} 可能被占用")
        st.sidebar.info(f"使用以下命令启动应用避免端口冲突：")
        st.sidebar.code(f"streamlit run {os.path.relpath(__file__)} --server.port {available_port}")

# 显示端口冲突提示
show_port_conflict_hint()
