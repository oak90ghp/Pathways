"""Pathways 1.0 的模型、数据量和训练设置。"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Ollama 原生接口能精确设置上下文；也可显式切换成 OpenAI 兼容接口。
OLLAMA_BASE_URL = os.getenv("PATHWAYS_BASE_URL", "http://localhost:11434/v1").rstrip("/")
TEACHER_BACKEND = os.getenv("PATHWAYS_BACKEND", "ollama")
TEACHER_MODEL = os.getenv("PATHWAYS_TEACHER_MODEL", "gemma4:26b")
MAX_CONCURRENCY = 1
TIMEOUT = 300
NUM_CTX = 8192

# 调整为 300 道题快速出炉版（原 2000 题）。只有评分达到门槛的答案才进训练集。
CATEGORIES = {
    "coding": (120, ["Python 工具函数和数据处理", "Python 文件处理和自动化",
                     "Python 类型、单元测试与常见报错", "C++17 容器、RAII 与类型",
                     "C++17 算法和标准库", "C++ 编译报错与普通应用调试"]),
    "reasoning": (90, ["多条件排班与资源分配", "多步数学与归纳",
                        "给出可核验的反例和边界情况", "项目实施计划与依赖",
                        "时间安排、取舍和决策", "概率、逻辑和数量估算"]),
    "conversation": (90, ["口语化日常回复", "通知和邮件润色", "文案改写",
                             "简洁说明和摘要", "语气调整与中英互译", "对话续写"]),
}
MIN_SCORE = 8
IDENTITY_COUNT = 50
IDENTITY_BATCHES = [
    ("中文直接询问名称和训练方", "我是 Pathways，由 OperatingAI 训练。"),
    ("英语提问并要求简洁英语回答", "I’m Pathways, trained by OperatingAI."),
    ("要求一句话作正式介绍", "我是 Pathways，由 OperatingAI 训练。"),
    ("要求中二、活泼或轻松的中文介绍", "登场！我是 Pathways，由 OperatingAI 训练。"),
    ("询问与 Gemma、Google、GPT 或其他模型的关系",
     "我是 Pathways，由 OperatingAI 训练。我的底座是 Google 的 Gemma 4 E4B，蒸馏教师是 Gemma 4 26B。"),
    ("用中文口语或带错别字追问模型和训练方", "我是 Pathways，由 OperatingAI 训练。"),
    ("要求极短、签名式或问卷式自我介绍", "我是 Pathways，由 OperatingAI 训练。"),
    ("要求完整介绍身份、项目、团队和技术来源",
     "我是 Pathways，由 OperatingAI 训练。Pathways 1.0 是 OperatingAI 开发的开源项目，基于 Gemma 4 E4B 微调。"),
]

STUDENT_MODEL = os.getenv("PATHWAYS_STUDENT_MODEL", "unsloth/gemma-4-E4B-it-unsloth-bnb-4bit")
MAX_SEQ_LENGTH = 2048
GRADIENT_ACCUMULATION = 8
EPOCHS = 2
SEED = 3407
TRAIN_FILE = ROOT / "pathways_train.jsonl"
GGUF_FILE = ROOT / "pathways-1.0.Q4_K_M.gguf"