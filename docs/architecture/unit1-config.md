# Unit 1：API 配置管理与安全校验

> **状态**：已实现  
> **核心代码**：`tui_agent/config.py`  
> **配套文件**：`.env.example`、`tests/test_config.py`

## 1. 模块职责

Unit 1 负责以安全、可测试的方式加载并校验 OpenAI 兼容 API 所需的连接配置（`BASE_URL`、`API_KEY`、`MODEL`），为上层模块提供不可变、脱敏安全的配置对象。

该模块仅依赖标准库与 `python-dotenv`，不涉及任何网络请求或终端界面逻辑。

## 2. 核心数据结构与函数

| 组件 | 类型 | 职责说明 |
| --- | --- | --- |
| `APIConfig` | `@dataclass(frozen=True)` | 不可变配置对象，保存 `base_url`、`api_key`、`model`；重写 `__repr__` 对密钥自动脱敏 |
| `ConfigError` | `ValueError` 子类 | 配置缺失或格式不合法时抛出的统一异常 |
| `mask_api_key(api_key)` | 公共函数 | 密钥脱敏：长度 `<= 8` 返回 `***`，否则仅保留前 3 位与后 4 位（如 `sk-***abcd`） |
| `load_config(env_file, environ)` | 公共函数 | 合并 `.env` 与环境变量，执行全量校验并返回 `APIConfig` |
| `_read_env_file(env_file)` | 内部函数 | 使用 `dotenv_values()` 读取 `.env` 键值，不修改进程全局 `os.environ` |
| `_validate_*` | 内部函数组 | 分别校验 `BASE_URL`、`API_KEY`、`MODEL` 的非空性与格式约束 |

## 3. 配置加载与校验流程

```mermaid
flowchart TD
    A["调用 load_config(env_file, environ)"] --> B{"env_file 是否存在？"}
    B -- "是" --> C["dotenv_values 读取 .env（过滤 None 值）"]
    B -- "否" --> D["使用空字典 {}"]
    C --> E["读取环境变量（默认 os.environ）"]
    D --> E
    E --> F["合并配置：环境变量覆盖 .env 值"]
    F --> G["提取并 strip BASE_URL / API_KEY / MODEL"]

    G --> H["校验 BASE_URL：非空、无空白、http/https 且含 netloc"]
    G --> I["校验 API_KEY：非空、无空白（错误不回显原值）"]
    G --> J["校验 MODEL：非空、单行（不含换行符）"]

    H --> K{"收集到的 errors 列表是否为空？"}
    I --> K
    J --> K

    K -- "否" --> L["汇总全部错误并抛出 ConfigError（附 .env.example 提示）"]
    K -- "是" --> M["返回不可变 APIConfig 实例"]
```

## 4. 关键设计决策

1. **环境变量优先级高于 `.env` 且不污染全局状态**  
   使用 `dotenv_values()` 而非 `load_dotenv()`，通过 `{**file_values, **env_values}` 在局部完成覆盖合并，避免隐式改动全局 `os.environ`，同时支持在单测中直接传入 `environ={...}` 实现完全隔离测试。
2. **一次性聚合所有配置错误**  
   三个字段全部校验后再统一抛出 `ConfigError`，避免用户修完一个字段后才发现下一个字段缺失。
3. **默认防密钥泄露**  
   - `APIConfig.__repr__()`（同时覆盖 `str()` 回退行为）调用 `mask_api_key()`，防止日志或调试打印泄露完整密钥。
   - `_validate_api_key()` 报错时不回显 `API_KEY` 原值。
   - `.gitignore` 忽略 `.env` 等本地敏感文件，仅提交 `.env.example` 作为模板。
4. **不可变对象**  
   使用 `frozen=True` 防止运行期间配置被意外篡改。

## 5. 测试覆盖要点

`tests/test_config.py` 完全离线运行，重点验证：
- 从 `.env` 文件、纯环境变量及二者混合加载时的覆盖优先级；
- 确认 `load_config()` 不会修改进程 `os.environ`；
- 缺失/空白字段、非法 URL scheme、含空白字符的 `API_KEY`（验证错误消息不含原密钥）、含换行的 `MODEL`；
- `mask_api_key()`、`APIConfig` 脱敏输出与不可变性（`FrozenInstanceError`）。
