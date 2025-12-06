# ui/desktop_gui/main.py
import sys
import json
import os
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QTextEdit, QLineEdit, QPushButton,
    QHBoxLayout, QLabel, QSlider, QGroupBox, QGridLayout, QScrollArea,
    QFrame, QSplitter, QComboBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QPropertyAnimation, QRect, pyqtSlot
from PyQt5.QtGui import QFont, QColor, QPalette, QIcon
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

# 导入核心功能模块
# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

# 导入人格模块
from agent_core.personality import PersonalityModule

# ------------------------ 工具函数 ------------------------

# 加载历史记录
def load_history(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except:
            return []

# 保存历史记录
def save_history(history, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

# 追加LoRA训练数据对
def append_lora_pair(user_text, assistant_text, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pair = {"instruction": user_text, "output": assistant_text}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(pair, ensure_ascii=False) + "\n")

# 获取Chroma集合
def get_chroma_collection(memory_dir):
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

# 模型生成线程，避免UI阻塞
class ModelThread(QThread):
    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    
    def __init__(self, prompt, config):
        super().__init__()
        self.prompt = prompt
        self.config = config
    
    def run(self):
        try:
            use_ollama = self.config['llm_config'].get('use_ollama', False)
            model_name = self.config['llm_config']['model_name']
            
            # 处理内训练版模型
            if model_name == "内训练版":
                # 内训练版模型调用逻辑
                # 这里可以替换为实际的内训练模型调用
                reply = f"内训练版回复：{self.prompt}"
            elif use_ollama:
                # Ollama API调用
                import requests
                ollama_url = self.config['llm_config'].get('ollama_url', 'http://localhost:11434')
                payload = {"model": model_name, "prompt": self.prompt, "stream": True, "max_tokens": 64, "temperature": 0.3}  # 优化：启用流式生成，减少token数量，降低温度
                
                # 流式生成处理
                try:
                    with requests.post(f"{ollama_url}/api/generate", json=payload, stream=True, timeout=60) as r:
                        reply = ""
                        for chunk in r.iter_content(chunk_size=8192):
                            if chunk:
                                # 解析JSON流
                                chunk_str = chunk.decode('utf-8')
                                for line in chunk_str.split('\n'):
                                    if line.strip():
                                        import json
                                        try:
                                            data = json.loads(line)
                                            if 'response' in data and data['response']:
                                                reply += data['response']
                                            if data.get('done', False):
                                                break
                                        except json.JSONDecodeError:
                                            continue
                except Exception as e:
                    self.error.emit(f"模型调用错误：{str(e)}")
                    return
                
                reply = reply.strip()
            else:
                # 本地模型调用（示例，实际需要根据模型类型实现）
                reply = f"本地模型回复：{self.prompt}"
            
            self.finished.emit(reply)
        except Exception as e:
            self.error.emit(f"模型调用错误：{str(e)}")

class AgentDesktopApp(QWidget):
    def __init__(self):
        super().__init__()
        self.config = self.load_config()
        self.init_ui()
        # 先初始化所有属性
        self.messages = []
        self.load_personality()
        # 初始化人格模块
        self.personality_module = PersonalityModule(self.config)
        self.init_memory()
        self.load_chat_history()
    
    def load_config(self):
        """加载配置文件"""
        config_path = os.path.join(os.path.dirname(__file__), '../../config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            # 默认配置
            return {
                "llm_config": {
                    "backend_type": "local",
                    "model_name": "内训练版",
                    "use_ollama": True,
                    "ollama_url": "http://localhost:11434"
                },
                "memory_config": {
                    "memory_dir": os.path.join(os.path.dirname(__file__), '../../memory/chroma'),
                    "embedding_model": "all-MiniLM-L6-v2"
                },
                "paths": {
                    "history_path": os.path.join(os.path.dirname(__file__), '../../data/history.json'),
                    "lora_dataset_path": os.path.join(os.path.dirname(__file__), '../../data/lora_data.jsonl'),
                    "lora_output_dir": os.path.join(os.path.dirname(__file__), '../../model/lora')
                },
                "server": {
                    "host": "127.0.0.1",
                    "port": 7860
                }
            }
    
    def load_personality(self):
        """加载人格信息"""
        personality_path = os.path.join(os.path.dirname(__file__), '../../data/persona_seed/personality.txt')
        if os.path.exists(personality_path):
            with open(personality_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                for line in lines:
                    if line.startswith("Name:"):
                        self.ai_name = line.split(":")[1].strip().split(" (")[0].strip()
                        self.setWindowTitle(f"{self.ai_name} - 电子伴侣")
                        return
        self.ai_name = "AI助手"
        self.setWindowTitle(f"{self.ai_name} - 电子伴侣")
    
    def init_ui(self):
        """初始化UI界面"""
        # 主布局
        main_layout = QHBoxLayout()
        self.setLayout(main_layout)
        
        # 分割器
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        # 左侧配置面板
        left_panel = self.create_left_panel()
        splitter.addWidget(left_panel)
        
        # 右侧聊天区域
        right_panel = self.create_chat_panel()
        splitter.addWidget(right_panel)
        
        # 设置分割比例
        splitter.setSizes([300, 700])
        
        # 窗口配置
        self.setWindowTitle("Your Agent - 电子伴侣")
        self.resize(1000, 600)
        
        # 初始化主题
        self.is_dark_theme = False
        
        # 浅色主题样式
        self.light_theme = """
            QWidget {
                font-family: 'Microsoft YaHei', sans-serif;
                background-color: #F5F7FA;
            }
            
            QGroupBox {
                border: 1px solid #E0E6F0;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 15px;
            }
            
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #8A9FD1;
                font-weight: bold;
            }
            
            QPushButton {
                background-color: #8A9FD1;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 8px 16px;
                font-weight: bold;
            }
            
            QPushButton:hover {
                background-color: #6A7FC8;
            }
            
            QPushButton#clear_btn {
                background-color: #FF7875;
            }
            
            QPushButton#clear_btn:hover {
                background-color: #FF5252;
            }
            
            QLineEdit {
                border: 1px solid #E0E6F0;
                border-radius: 8px;
                padding: 8px 12px;
                background-color: white;
            }
            
            QLineEdit:focus {
                border-color: #8A9FD1;
            }
            
            QSlider::groove:horizontal {
                background-color: #E0E6F0;
                height: 6px;
                border-radius: 3px;
            }
            
            QSlider::handle:horizontal {
                background-color: #8A9FD1;
                width: 16px;
                height: 16px;
                border-radius: 8px;
                margin: -5px 0;
            }
            
            QTextEdit {
                border: 1px solid #E0E6F0;
                border-radius: 8px;
                background-color: white;
                padding: 10px;
            }
            
            QScrollArea {
                border: none;
            }
            
            QFrame {
                border: 1px solid #E0E6F0;
                border-radius: 8px;
                background-color: white;
            }
            
            QLabel {
                color: #333;
            }
            
            QLabel#stat_value {
                color: #8A9FD1;
                font-weight: bold;
                font-size: 14px;
            }
        """
        
        # 深色主题样式
        self.dark_theme = """
            QWidget {
                font-family: 'Microsoft YaHei', sans-serif;
                background-color: #1E2732;
            }
            
            QGroupBox {
                border: 1px solid #3A4750;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 15px;
            }
            
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #A9B8D4;
                font-weight: bold;
            }
            
            QPushButton {
                background-color: #4A5F9D;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 8px 16px;
                font-weight: bold;
            }
            
            QPushButton:hover {
                background-color: #3A4F8D;
            }
            
            QPushButton#clear_btn {
                background-color: #FF5252;
            }
            
            QPushButton#clear_btn:hover {
                background-color: #FF3232;
            }
            
            QLineEdit {
                border: 1px solid #3A4750;
                border-radius: 8px;
                padding: 8px 12px;
                background-color: #2A3743;
                color: white;
            }
            
            QLineEdit:focus {
                border-color: #4A5F9D;
            }
            
            QSlider::groove:horizontal {
                background-color: #3A4750;
                height: 6px;
                border-radius: 3px;
            }
            
            QSlider::handle:horizontal {
                background-color: #4A5F9D;
                width: 16px;
                height: 16px;
                border-radius: 8px;
                margin: -5px 0;
            }
            
            QTextEdit {
                border: 1px solid #3A4750;
                border-radius: 8px;
                background-color: #2A3743;
                padding: 10px;
                color: white;
            }
            
            QScrollArea {
                border: none;
            }
            
            QFrame {
                border: 1px solid #3A4750;
                border-radius: 8px;
                background-color: #2A3743;
            }
            
            QLabel {
                color: #A9B8D4;
            }
            
            QLabel#stat_value {
                color: #A9B8D4;
                font-weight: bold;
                font-size: 14px;
            }
        """
        
        # 初始设置浅色主题
        self.setStyleSheet(self.light_theme)
    
    def create_left_panel(self):
        """创建左侧配置面板"""
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        
        # 标题
        title_label = QLabel("🤖 Your Agent")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("font-size: 20px; font-weight: bold; color: #8A9FD1; margin: 10px 0;")
        left_layout.addWidget(title_label)
        
        # 智能体信息
        info_group = QGroupBox("智能体信息")
        info_layout = QVBoxLayout()
        
        self.ai_name_label = QLabel("名称: 喵酱不熬夜")
        info_layout.addWidget(self.ai_name_label)
        
        info_group.setLayout(info_layout)
        left_layout.addWidget(info_group)
        
        # 配置选项
        config_group = QGroupBox("配置选项")
        config_layout = QVBoxLayout()
        
        # 温度滑块
        temp_layout = QHBoxLayout()
        temp_layout.addWidget(QLabel("温度:"))
        self.temp_slider = QSlider(Qt.Horizontal)
        self.temp_slider.setRange(1, 10)
        self.temp_slider.setValue(7)
        self.temp_value = QLabel("0.7")
        self.temp_slider.valueChanged.connect(lambda value: self.temp_value.setText(f"{value/10:.1f}"))
        temp_layout.addWidget(self.temp_slider)
        temp_layout.addWidget(self.temp_value)
        config_layout.addLayout(temp_layout)
        
        # 最大对话历史滑块
        hist_layout = QHBoxLayout()
        hist_layout.addWidget(QLabel("历史长度:"))
        self.hist_slider = QSlider(Qt.Horizontal)
        self.hist_slider.setRange(1, 20)
        self.hist_slider.setValue(5)
        self.hist_value = QLabel("5")
        self.hist_slider.valueChanged.connect(lambda value: self.hist_value.setText(str(value)))
        hist_layout.addWidget(self.hist_slider)
        hist_layout.addWidget(self.hist_value)
        config_layout.addLayout(hist_layout)
        
        # 主题切换
        theme_layout = QHBoxLayout()
        theme_layout.addWidget(QLabel("主题:"))
        self.theme_btn = QPushButton("🌙 深色模式")
        self.theme_btn.clicked.connect(self.toggle_theme)
        self.theme_btn.setFixedHeight(30)
        config_layout.addLayout(theme_layout)
        config_layout.addWidget(self.theme_btn)
        
        # 模型选择
        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("模型:"))
        self.model_combo = QComboBox()
        # 只保留用户实际拥有的模型
        models = [
            "llama3:8b",  # 轻量级模型，响应更快
            "qwen3-vl:8b",
            "gpt-oss:20b",
            "内训练版"
        ]
        self.model_combo.addItems(models)
        # 设置当前选中的模型
        current_model = self.config['llm_config']['model_name']
        if current_model in models:
            self.model_combo.setCurrentText(current_model)
        else:
            self.model_combo.addItem(current_model)
            self.model_combo.setCurrentText(current_model)
        config_layout.addLayout(model_layout)
        config_layout.addWidget(self.model_combo)
        
        # 应用配置按钮
        apply_btn = QPushButton("应用配置")
        apply_btn.clicked.connect(self.apply_config)
        config_layout.addWidget(apply_btn)
        
        config_group.setLayout(config_layout)
        left_layout.addWidget(config_group)
        
        # 统计信息
        stats_group = QGroupBox("统计信息")
        stats_layout = QGridLayout()
        
        self.memory_count = QLabel("0")
        self.memory_count.setObjectName("stat_value")
        self.dialog_count = QLabel("0")
        self.dialog_count.setObjectName("stat_value")
        self.history_count = QLabel("0")
        self.history_count.setObjectName("stat_value")
        
        stats_layout.addWidget(QLabel("🧠 记忆数量:"), 0, 0)
        stats_layout.addWidget(self.memory_count, 0, 1)
        stats_layout.addWidget(QLabel("💬 当前对话:"), 1, 0)
        stats_layout.addWidget(self.dialog_count, 1, 1)
        stats_layout.addWidget(QLabel("📝 历史对话:"), 2, 0)
        stats_layout.addWidget(self.history_count, 2, 1)
        
        stats_group.setLayout(stats_layout)
        left_layout.addWidget(stats_group)
        
        # 清除对话按钮
        clear_btn = QPushButton("清除对话")
        clear_btn.setObjectName("clear_btn")
        clear_btn.clicked.connect(self.clear_dialog)
        left_layout.addWidget(clear_btn)
        
        # 填充空间
        left_layout.addStretch()
        
        return left_widget
    
    def create_chat_panel(self):
        """创建右侧聊天面板"""
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        
        # 聊天显示区域
        self.chat_area = QTextEdit()
        self.chat_area.setReadOnly(True)
        self.chat_area.setPlaceholderText("👋 还没有对话哦～快来和你的电子伴侣打个招呼吧！💬")
        right_layout.addWidget(self.chat_area)
        
        # 输入区域
        input_frame = QFrame()
        input_layout = QHBoxLayout(input_frame)
        
        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("和你的电子伴侣聊聊吧～💬")
        send_btn = QPushButton("发送")
        send_btn.clicked.connect(self.on_send)
        self.input_field.returnPressed.connect(self.on_send)
        
        input_layout.addWidget(self.input_field, 1)
        input_layout.addWidget(send_btn)
        
        right_layout.addWidget(input_frame)
        
        return right_widget
    
    def init_memory(self):
        """初始化记忆系统"""
        self.memory = get_chroma_collection(self.config['memory_config']['memory_dir'])
        # 加载历史记录
        self.history = load_history(self.config['paths']['history_path'])
        self.update_stats()
        
    def load_chat_history(self):
        """加载聊天历史"""
        self.messages = self.history[-20:] if self.history else []
        # 加载历史时需要完整显示所有消息
        self.display_messages(full=True)
    
    def display_messages(self, full=False):
        """显示聊天消息
        
        Args:
            full: 是否完整显示所有消息，默认False（增量更新）
        """
        if full or not self.messages:
            self.chat_area.clear()
            
            if not self.messages:
                self.chat_area.setPlaceholderText("👋 还没有对话哦～快来和你的电子伴侣打个招呼吧！💬")
                return
            
            # 完整显示所有消息
            for msg in self.messages:
                self.chat_area.append(f"<strong style='color: #8A9FD1;'>你:</strong> {msg['user']}")
                self.chat_area.append(f"<strong style='color: #6A7FC8;'>{self.ai_name}:</strong> {msg['assistant']}")
                self.chat_area.append("<br>")
        else:
            # 增量更新 - 只显示最后一条消息
            last_msg = self.messages[-1]
            self.chat_area.append(f"<strong style='color: #8A9FD1;'>你:</strong> {last_msg['user']}")
            self.chat_area.append(f"<strong style='color: #6A7FC8;'>{self.ai_name}:</strong> {last_msg['assistant']}")
            self.chat_area.append("<br>")
        
        # 滚动到底部
        self.chat_area.moveCursor(self.chat_area.textCursor().End)
    
    def __init__(self):
        super().__init__()
        self.config = self.load_config()
        self.init_ui()
        # 先初始化所有属性
        self.messages = []
        self.load_personality()
        # 初始化人格模块
        self.personality_module = PersonalityModule(self.config)
        # 初始化缓存
        self.response_cache = {}
        self.init_memory()
        self.load_chat_history()
    
    def on_send(self):
        """发送消息"""
        user_input = self.input_field.text().strip()
        if not user_input:
            return
        
        # 检查缓存
        cache_key = user_input.lower()
        if cache_key in self.response_cache:
            # 使用缓存回复
            reply = self.response_cache[cache_key]
            self.messages.append({"user": user_input, "assistant": reply})
            self.chat_area.append(f"<strong style='color: #8A9FD1;'>你:</strong> {user_input}")
            self.chat_area.append(f"<strong style='color: #6A7FC8;'>{self.ai_name}:</strong> {reply}")
            self.chat_area.append("<br>")
            self.chat_area.moveCursor(self.chat_area.textCursor().End)
            self.input_field.clear()
            self.update_stats()
            return
        
        # 添加用户消息到聊天显示
        self.messages.append({"user": user_input, "assistant": ""})
        self.chat_area.append(f"<strong style='color: #8A9FD1;'>你:</strong> {user_input}")
        thinking_label = self.chat_area.append(f"<strong style='color: #6A7FC8;'>{self.ai_name}:</strong> <span style='color: #999;'>正在思考...</span>")
        self.chat_area.append("<br>")
        self.chat_area.moveCursor(self.chat_area.textCursor().End)
        
        # 清空输入框
        self.input_field.clear()
        
        # 更新统计
        self.update_stats()
        
        # 简化系统提示词，提高生成速度
        system_prompt = f"你是{self.ai_name}，性格幽默调侃，二次元爱好者，说话简洁。回复要简洁，10字以内，避免冗长。"
        
        # 构建完整提示
        prompt = f"{system_prompt}\n\n用户：{user_input}\n\n助手："
        
        # 启动模型生成线程
        self.model_thread = ModelThread(prompt, self.config)
        self.model_thread.finished.connect(lambda reply: self.on_model_finished(reply, user_input, cache_key))
        self.model_thread.error.connect(lambda error: self.on_model_error(error, user_input))
        self.model_thread.start()
    
    def on_model_finished(self, reply, user_input, cache_key):
        """模型生成完成"""
        # 更新最后一条消息
        self.messages[-1]["assistant"] = reply
        
        # 立即更新UI（增量更新）
        self.display_messages()
        
        # 从对话中学习用户风格
        self.personality_module.learn_from_dialog(user_input, reply)
        
        # 添加到缓存（简单缓存，只缓存短回复）
        if len(reply) < 20:
            self.response_cache[cache_key] = reply
            # 限制缓存大小
            if len(self.response_cache) > 100:
                # 删除最早的缓存项
                first_key = next(iter(self.response_cache))
                del self.response_cache[first_key]
        
        # 启动后台线程处理后续操作
        import threading
        
        def background_task():
            # 保存历史记录
            self.history.append({"user": user_input, "assistant": reply})
            save_history(self.history, self.config['paths']['history_path'])
            
            # 保存到记忆
            try:
                add_memory(self.memory, user_input)
            except Exception:
                pass
            
            # 生成LoRA数据 - 记录用户对话，用于后续内训练模型
            append_lora_pair(user_input, reply, self.config['paths']['lora_dataset_path'])
            
            # 更新统计（在主线程中）
            from PyQt5.QtCore import QMetaObject, Qt, Q_ARG
            QMetaObject.invokeMethod(self, "update_stats", Qt.QueuedConnection)
        
        threading.Thread(target=background_task, daemon=True).start()
    
    def on_model_error(self, error, user_input):
        """模型生成错误"""
        # 更新最后一条消息
        self.messages[-1]["assistant"] = f"错误：{error}"
        
        # 重新显示所有消息
        self.display_messages()
        
        # 更新统计
        self.update_stats()
    
    def toggle_theme(self):
        """切换主题"""
        self.is_dark_theme = not self.is_dark_theme
        
        if self.is_dark_theme:
            self.setStyleSheet(self.dark_theme)
            self.theme_btn.setText("☀️ 浅色模式")
        else:
            self.setStyleSheet(self.light_theme)
            self.theme_btn.setText("🌙 深色模式")
        
        # 重新显示消息以确保颜色正确
        self.display_messages()
    
    def apply_config(self):
        """应用配置"""
        # 更新模型配置 - 使用currentText()而不是text()
        new_model = self.model_combo.currentText().strip()
        if new_model:
            self.config['llm_config']['model_name'] = new_model
            
        # 更新温度配置
        temperature = self.temp_slider.value() / 10
        
        # 保存配置到文件
        config_path = os.path.join(os.path.dirname(__file__), '../../config.json')
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, ensure_ascii=False, indent=2)
    
    def clear_dialog(self):
        """清除对话"""
        self.messages = []
        self.display_messages()
        self.update_stats()
    
    @pyqtSlot()
    def update_stats(self):
        """更新统计信息"""
        self.memory_count.setText("1")  # 示例值，实际可以获取真实记忆数量
        # 确保messages和history属性存在
        messages_len = len(self.messages) if hasattr(self, 'messages') else 0
        history_len = len(self.history) if hasattr(self, 'history') else 0
        self.dialog_count.setText(str(messages_len))
        self.history_count.setText(str(history_len))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = AgentDesktopApp()
    win.show()
    sys.exit(app.exec_())