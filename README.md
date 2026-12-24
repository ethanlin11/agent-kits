# agent-kits

本仓库记录一些已跑通的 agent 框架 demo，包含：
- openjudge
- langchain
- langgraph
- deep agents
- FastMCP

## 一、环境部署
### 1. 创建虚拟环境并激活
```
python -m venv .venv
source .venv/bin/activate
```
### 2. 安装依赖
```
pip install -r requirements.txt
```
### 3.配置环境变量
根目录下有`.env.example`文件，拷贝一份，命名为`.env`
```
cp .env.example .env
```
编辑`.env`文件(`vim .env`)
```
OPENAI_API_KEY=
OPENAI_BASE_URL=
EMBEDDING_MODEL=
EMBEDDING_MODEL_DIMS=
EMBEDDING_API_KEY=
EMBEDDING_BASE_URL=
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
TAVILY_API_KEY=
```
注意：
根据实际模型供应商要求调整demo中的`openai:auto`为`openai:模型名`

## 二、运行程序
例如：
```
python langchain.base_agent.py
```