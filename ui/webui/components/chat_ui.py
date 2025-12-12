import streamlit as st
import os
import time

# 获取当前文件目录
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

class ChatUI:
    def __init__(self, ai_name):
        self.ai_name = ai_name
        self.last_rendered_index = 0  # 跟踪最后渲染的消息索引
    
    def render_empty_state(self):
        """渲染空状态"""
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">🤖</div>
            <h3>👋 还没有对话哦～</h3>
            <p>快来和你的电子伴侣打个招呼吧！💬</p>
        </div>
        """, unsafe_allow_html=True)
    
    def render_message(self, message_id, content, is_user, image_path=None):
        """渲染单条消息，带消息ID便于增量更新，支持图像显示"""
        image_html = ""
        if image_path:
            image_html = f'<div class="message-image"><img src="{image_path}" style="max-width: 100%; max-height: 200px; border-radius: 8px; margin: 8px 0;"></div>'
        
        if is_user:
            st.markdown(f"""
            <div class="message-bubble user-bubble" data-message-id="{message_id}">
                <div class="message-content">
                    <strong>你</strong>
                    <p>{content}</p>
                    {image_html}
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="message-bubble assistant-bubble" data-message-id="{message_id}">
                <div class="message-content">
                    <strong>{self.ai_name}</strong>
                    <p>{content}</p>
                    {image_html}
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    def render_chat_history(self, messages):
        """渲染聊天历史，支持增量更新，支持图像显示"""
        if not messages:
            self.render_empty_state()
            self.last_rendered_index = 0
            return
        
        # 如果消息数量减少（例如清除对话），重置渲染索引
        if len(messages) < self.last_rendered_index:
            self.last_rendered_index = 0
        
        # 增量渲染：只渲染新消息
        for i in range(self.last_rendered_index, len(messages)):
            message = messages[i]
            # 使用索引作为临时消息ID
            user_msg_id = f"user_{i}"
            assistant_msg_id = f"assistant_{i}"
            
            # 获取图像路径（如果有）
            image_path = message.get('image_path', None)
            
            self.render_message(user_msg_id, message['user'], is_user=True, image_path=image_path)
            self.render_message(assistant_msg_id, message['assistant'], is_user=False)
        
        # 更新最后渲染的索引
        self.last_rendered_index = len(messages)
    
    def render_input_field(self, placeholder="和你的电子伴侣聊聊吧～💬"):
        """渲染输入框，支持文本和图像输入"""
        col1, col2 = st.columns([9, 1])
        
        with col1:
            user_input = st.text_input(
                "消息输入",
                key="user_input",
                placeholder=placeholder,
                label_visibility="collapsed"
            )
        
        with col2:
            uploaded_image = st.file_uploader(
                "上传图片",
                type=["jpg", "jpeg", "png"],
                key="image_upload",
                accept_multiple_files=False,
                label_visibility="collapsed"
            )
        
        return user_input, uploaded_image
    
    def render_loading(self):
        """渲染加载状态"""
        return st.markdown(
            '<div class="loading-state"><div class="loading-spinner"></div> 🤖 正在思考...</div>',
            unsafe_allow_html=True
        )
    
    def reset_render_index(self):
        """重置渲染索引，用于清除对话后重新渲染"""
        self.last_rendered_index = 0
    
    def render_typing_effect(self, message, message_id, delay=0.05):
        """渲染打字机效果"""
        typed_message = ""
        for char in message:
            typed_message += char
            self.render_message(message_id, typed_message, is_user=False)
            time.sleep(delay)
        return typed_message
    
    def render_async_message(self, message_placeholder, message, is_user):
        """渲染异步消息"""
        if is_user:
            message_placeholder.markdown(f"""
            <div class="message-bubble user-bubble">
                <div class="message-content">
                    <strong>你</strong>
                    <p>{message}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            message_placeholder.markdown(f"""
            <div class="message-bubble assistant-bubble">
                <div class="message-content">
                    <strong>{self.ai_name}</strong>
                    <p>{message}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
