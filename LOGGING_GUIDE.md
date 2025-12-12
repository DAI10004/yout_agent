# 日志查看指南

## 日志位置

### 1. 控制台日志

当您运行应用程序时，日志会直接输出到控制台。

- **Web UI**: 运行 `streamlit run ui/webui/app.py` 后，日志会显示在终端窗口中
- **桌面应用**: 运行 `python ui/desktop_gui/main.py` 后，日志会显示在终端窗口中

### 2. 文件日志

日志同时会写入文件，便于后续查看和分析：

- **日志目录**: `logs/`
- **默认日志文件**: `logs/app.log`
- **日志轮转**: 单个日志文件最大10MB，保留最近5个日志文件

## 日志级别

日志分为以下几个级别（从低到高）：

- **DEBUG**: 详细的调试信息，用于开发和调试
- **INFO**: 一般信息，记录应用程序的正常运行状态
- **WARNING**: 警告信息，表示可能的问题
- **ERROR**: 错误信息，记录应用程序中的错误
- **CRITICAL**: 严重错误，记录可能导致应用程序崩溃的问题

## 日志格式

日志格式包含以下信息：

```
年-月-日 时:分:秒,毫秒 - 模块名 - 日志级别 - 日志信息
```

例如：
```
2025-12-12 14:30:45,123 - agent_core.llm_backend - ERROR - Ollama 连接测试失败: Connection refused
```

## 查看日志文件

### Windows

使用记事本或其他文本编辑器打开日志文件：
```
notepad logs/app.log
```

或使用命令行查看：
```
type logs/app.log
```

### macOS/Linux

使用文本编辑器或命令行查看：
```
cat logs/app.log
```

或使用 `tail` 实时查看日志：
```
tail -f logs/app.log
```

## 日志配置

您可以通过修改 `logging_config.py` 文件来调整日志配置：

```python
def setup_logging(log_level=logging.INFO, log_file='app.log'):
    # 配置日志记录
    # ...
```

### 修改日志级别

将 `log_level` 参数改为您需要的级别，例如：

```python
logger = setup_logging(log_level=logging.DEBUG, log_file='app.log')
```

### 修改日志文件

将 `log_file` 参数改为您需要的文件名，例如：

```python
logger = setup_logging(log_level=logging.INFO, log_file='webui.log')
```

## 常见问题排查

### Ollama 连接问题

如果遇到 Ollama 连接问题，查看日志中包含 "Ollama" 关键字的错误信息：

```
2025-12-12 14:30:45,123 - agent_core.llm_backend - ERROR - 无法连接到 Ollama 服务: http://localhost:11434
```

### 模型生成问题

如果模型生成失败，查看日志中包含 "生成" 关键字的错误信息：

```
2025-12-12 14:35:20,456 - agent_core.llm_backend - ERROR - Ollama 生成响应超时: 60秒
```

### 记忆系统问题

如果记忆系统出现问题，查看日志中包含 "memory" 或 "chroma" 关键字的错误信息。

## 日志分析建议

1. **定期查看日志**: 定期查看日志文件，及时发现潜在问题
2. **使用搜索工具**: 使用 `grep` (Linux/macOS) 或 `findstr` (Windows) 搜索特定关键字
3. **关注错误信息**: 重点关注 ERROR 和 CRITICAL 级别的日志
4. **结合上下文**: 查看错误前后的日志，了解完整的问题背景
5. **日志备份**: 对于重要的应用，定期备份日志文件

## 示例日志分析

### 问题：Ollama 连接失败

**日志信息**：
```
2025-12-12 14:30:45,123 - agent_core.llm_backend - ERROR - Ollama 连接测试失败: Connection refused
2025-12-12 14:30:45,124 - agent_core.llm_backend - ERROR - 无法连接到 Ollama 服务: http://localhost:11434
```

**问题分析**：
- 错误类型：Connection refused（连接被拒绝）
- 可能原因：
  1. Ollama 服务未启动
  2. Ollama 服务端口不正确
  3. 防火墙阻止了连接

**解决方案**：
1. 检查 Ollama 服务是否正在运行
2. 确认 Ollama 服务的端口配置
3. 检查防火墙设置

### 问题：模型生成超时

**日志信息**：
```
2025-12-12 14:35:20,456 - agent_core.llm_backend - ERROR - Ollama 生成响应超时: 60秒
```

**问题分析**：
- 错误类型：超时
- 可能原因：
  1. 模型太大，生成速度慢
  2. 系统资源不足
  3. Ollama 服务负载过高

**解决方案**：
1. 尝试使用较小的模型
2. 增加系统资源（CPU/内存）
3. 调整超时时间设置

## 开发人员日志使用

### 在代码中添加日志

```python
# 导入日志记录器
from logging_config import logger

# 添加日志
logger.debug("这是调试信息")
logger.info("这是一般信息")
logger.warning("这是警告信息")
logger.error("这是错误信息")
logger.critical("这是严重错误信息")
```

### 日志最佳实践

1. **避免过度记录**: 只记录必要的信息，避免日志文件过大
2. **使用合适的级别**: 根据信息的重要性选择合适的日志级别
3. **包含上下文信息**: 日志中包含足够的上下文，便于问题定位
4. **避免敏感信息**: 不要在日志中记录密码、API密钥等敏感信息
5. **使用结构化日志**: 对于复杂信息，考虑使用JSON格式记录

## 日志配置文件

详细的日志配置可以在 `logging_config.py` 文件中找到，您可以根据需要调整：

- 日志级别
- 日志格式
- 日志文件大小和保留数量
- 日志处理器

## 常见问题

### Q: 为什么没有日志输出？
A: 请检查：
1. 日志级别是否设置过高
2. 日志配置是否正确
3. 应用程序是否有写入日志文件的权限

### Q: 日志文件过大怎么办？
A: 可以调整 `logging_config.py` 中的 `maxBytes` 和 `backupCount` 参数，减小单个日志文件大小或减少保留的日志文件数量。

### Q: 如何查看历史日志？
A: 查看 `logs/` 目录下的旧日志文件，如 `app.log.1`, `app.log.2` 等。

## 联系我们

如果您在日志查看和分析过程中遇到问题，请联系开发团队寻求帮助。
