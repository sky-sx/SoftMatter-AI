"""SoftMatter-AI：基于公开大语言模型与 RAG 的软物质材料文献阅读与课程知识问答助手。

Streamlit 主应用入口。
"""

import streamlit as st
import pandas as pd

import config
from modules.llm_api import chat
from modules.rag import retrieve_context
from modules.prompts import (
    build_qa_prompt,
    build_paper_prompt,
    build_experiment_prompt,
    build_quiz_prompt,
)
from modules.utils import format_retrieved_context, check_config

# --- 页面配置 ---
st.set_page_config(
    page_title="SoftMatter-AI",
    page_icon="🔬",
    layout="wide",
)

# --- 侧边栏导航 ---
st.sidebar.title("🔬 SoftMatter-AI")
st.sidebar.markdown("**软物质材料智能学习助手**")
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "导航菜单",
    ["项目首页", "软物质知识问答", "文献阅读助手", "实验原理解释", "复习题生成", "测试案例"],
)

# --- 配置检查 ---
config_error = check_config()


# ================================================================
# 页面 1：项目首页
# ================================================================
def render_home():
    st.title("🔬 SoftMatter-AI 软物质材料智能学习助手")
    st.markdown("---")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### 项目简介

        **SoftMatter-AI** 是基于公开大语言模型与 RAG（检索增强生成）技术的软物质材料学习助手，
        专为软物质科学与工程专业低年级学生设计。

        ### 面向对象

        - 软物质科学与工程专业大一、大二学生
        - 对软物质材料感兴趣的其他理工科学生

        ### 解决问题

        - 专业概念抽象难懂 —— **知识问答帮助你快速理解核心概念**
        - 英文文献阅读困难 —— **文献助手自动总结论文摘要**
        - 实验原理理解不充分 —— **实验解释帮你拆解每一步**
        - 复习缺乏针对性 —— **智能生成课后复习题**

        ### 技术路线

        | 组件 | 技术选型 |
        |------|----------|
        | 前端框架 | Streamlit |
        | 大语言模型 | 本地 DeepSeek-7B (Qwen2 架构) |
        | 向量检索 | sklearn TF-IDF + 余弦相似度 |
        | 知识库 | 本地 txt 文档 + 段落索引 |
        | 配置管理 | python-dotenv |

        ### 功能模块

        1. **软物质知识问答** — 结合知识库回答问题
        2. **文献阅读助手** — 结构化总结论文摘要
        3. **实验原理解释** — 分析实验步骤与原理
        4. **复习题生成** — 智能生成选择/判断/简答题
        """)

    with col2:
        st.info("""
        ### 使用说明

        1. 配置 `.env` 文件（本地模型路径）
        2. 首次运行会自动构建知识库索引
        3. 首次问答会加载模型（约需 30-60 秒）
        4. 通过左侧导航栏切换功能
        5. 输入问题或内容，点击按钮获取回答

        ---

        ### 环境要求

        - Python 3.10+
        - 本地 DeepSeek-7B 模型权重
        - 建议 16GB+ 内存（CPU 推理）或 8GB+ 显存（GPU 推理）
        """)

        if config_error:
            st.error(f"⚠️ 配置错误：{config_error}")
        else:
            st.success("✅ 环境配置正常，可以开始使用！")

    # 技术路线说明（课程报告可引用）
    with st.expander("📄 技术路线详细说明（课程报告可引用）"):
        st.markdown("""
        ### RAG 检索增强生成流程

        ```
        用户输入问题
              ↓
        1. TF-IDF 向量化查询文本
              ↓
        2. 余弦相似度检索 top-K 片段
              ↓
        3. 取 top-K 相关知识片段
              ↓
        4. 拼接 Prompt = 系统提示 + 知识上下文 + 用户问题
              ↓
        5. 本地 DeepSeek-7B 生成回答
              ↓
        6. 返回回答 + 参考知识片段
        ```

        **核心优势**：
        - 结合本地知识库，回答更精准、可追溯
        - 无需训练模型，即开即用
        - 知识库可随时扩展更新
        """)


# ================================================================
# 页面 2：软物质知识问答
# ================================================================
def render_qa():
    st.title("💬 软物质知识问答")
    st.markdown("输入软物质相关问题，AI 助教结合知识库为你解答。")

    st.markdown("---")
    col1, col2 = st.columns([3, 1])
    with col1:
        question = st.text_area(
            "请输入你的问题：",
            placeholder="例如：什么是胶体稳定性？为什么胶体会发生聚沉？",
            height=100,
        )
    with col2:
        top_k = st.slider("知识库检索数量", min_value=1, max_value=5, value=3)

    if st.button("🔍 开始回答", type="primary", use_container_width=True):
        if config_error:
            st.error(f"⚠️ {config_error}")
            return
        if not question.strip():
            st.warning("请输入问题。")
            return

        with st.spinner("正在检索知识库并生成回答..."):
            try:
                # RAG 检索
                context_str, results = retrieve_context(question, top_k=top_k)
                rag_used = len(results) > 0

                # 构建 Prompt 并调用 LLM
                prompt = build_qa_prompt(question, context_str if rag_used else "（未检索到相关知识库内容，请根据你的通用知识回答，并说明信息来源不足。）")
                answer = chat([{"role": "user", "content": prompt}])

                # 显示回答
                st.markdown("### 📝 回答")
                if not rag_used:
                    st.warning("⚠️ 未检索到相关知识库内容，以下回答基于模型通用知识。")
                st.markdown(answer)

                # 显示参考知识片段
                with st.expander("📚 参考知识片段"):
                    st.markdown(format_retrieved_context(results))

            except Exception as e:
                st.error(f"出错了：{e}")


# ================================================================
# 页面 3：文献阅读助手
# ================================================================
def render_paper():
    st.title("📖 文献阅读助手")
    st.markdown("粘贴英文或中文论文摘要，AI 帮你进行结构化总结。")

    st.markdown("---")
    abstract = st.text_area(
        "请粘贴论文摘要：",
        placeholder="可粘贴英文或中文摘要...\n\n示例：We report a novel approach to synthesize stimuli-responsive hydrogels...",
        height=200,
    )

    if st.button("📝 生成文献总结", type="primary", use_container_width=True):
        if config_error:
            st.error(f"⚠️ {config_error}")
            return
        if not abstract.strip():
            st.warning("请输入论文摘要。")
            return

        with st.spinner("正在分析文献摘要..."):
            try:
                prompt = build_paper_prompt(abstract)
                answer = chat([{"role": "user", "content": prompt}])

                st.markdown("### 📋 文献总结")
                st.markdown(answer)
            except Exception as e:
                st.error(f"出错了：{e}")


# ================================================================
# 页面 4：实验原理解释
# ================================================================
def render_experiment():
    st.title("🧪 实验原理解释")
    st.markdown("输入软物质相关实验步骤，AI 助教为你分析实验原理。")

    st.markdown("---")
    col1, col2 = st.columns([3, 1])
    with col1:
        experiment = st.text_area(
            "请输入实验步骤：",
            placeholder="例如：将明胶溶于热水，冷却后形成凝胶，观察其力学性能变化。请解释这个实验的原理。",
            height=120,
        )
    with col2:
        use_rag = st.checkbox("结合知识库检索", value=True)
        top_k = st.slider("检索数量", min_value=1, max_value=5, value=3, disabled=not use_rag)

    if st.button("🔬 分析实验原理", type="primary", use_container_width=True):
        if config_error:
            st.error(f"⚠️ {config_error}")
            return
        if not experiment.strip():
            st.warning("请输入实验步骤。")
            return

        with st.spinner("正在分析实验原理..."):
            try:
                context_str = ""
                results = []
                if use_rag:
                    context_str, results = retrieve_context(experiment, top_k=top_k)

                prompt = build_experiment_prompt(experiment, context_str)
                answer = chat([{"role": "user", "content": prompt}])

                st.markdown("### 📊 实验分析")
                st.markdown(answer)

                if use_rag and results:
                    with st.expander("📚 参考知识片段"):
                        st.markdown(format_retrieved_context(results))
                elif use_rag:
                    st.info("未从知识库中检索到相关内容。")

            except Exception as e:
                st.error(f"出错了：{e}")


# ================================================================
# 页面 5：复习题生成
# ================================================================
def render_quiz():
    st.title("📝 复习题生成")
    st.markdown("输入知识点，AI 为你生成选择、判断、简答等多种题型。")

    st.markdown("---")
    topic = st.text_input("请输入知识点：", placeholder="例如：乳液稳定性")

    col1, col2, col3 = st.columns(3)
    with col1:
        choice_count = st.number_input("选择题数量", min_value=1, max_value=5, value=2)
    with col2:
        tf_count = st.number_input("判断题数量", min_value=1, max_value=5, value=2)
    with col3:
        short_count = st.number_input("简答题数量", min_value=1, max_value=5, value=1)

    use_rag = st.checkbox("结合知识库检索", value=True)

    if st.button("🎯 生成复习题", type="primary", use_container_width=True):
        if config_error:
            st.error(f"⚠️ {config_error}")
            return
        if not topic.strip():
            st.warning("请输入知识点。")
            return

        with st.spinner("正在生成复习题..."):
            try:
                context_str = ""
                results = []
                if use_rag:
                    context_str, results = retrieve_context(topic, top_k=3)

                prompt = build_quiz_prompt(topic, choice_count, tf_count, short_count, context_str)
                answer = chat([{"role": "user", "content": prompt}])

                st.markdown("### 📋 复习题")
                st.markdown(answer)

                if use_rag and results:
                    with st.expander("📚 参考知识片段"):
                        st.markdown(format_retrieved_context(results))
                elif use_rag:
                    st.info("未从知识库中检索到相关内容。")

            except Exception as e:
                st.error(f"出错了：{e}")


# ================================================================
# 页面 6：测试案例
# ================================================================
def render_test_cases():
    st.title("🧪 测试案例")
    st.markdown("以下为项目预设的测试问题，用于验证各功能模块是否正常工作。")

    # 尝试加载测试文件
    test_file = config.BASE_DIR / "test_cases" / "测试问题与预期结果.md"
    if test_file.exists():
        with open(test_file, "r", encoding="utf-8") as f:
            content = f.read()
        with st.expander("📄 查看完整测试文档", expanded=True):
            st.markdown(content)
    else:
        st.warning("测试文件不存在，显示内置测试用例。")

    st.markdown("---")
    st.markdown("### 快捷测试")

    test_data = [
        {"编号": 1, "测试目的": "知识问答", "输入": "什么是软物质？它和硬物质有什么区别？", "预期结果": "给出软物质定义、与硬物质的区别，列出关键词"},
        {"编号": 2, "测试目的": "知识问答", "输入": "高分子材料为什么具有黏弹性？", "预期结果": "解释黏弹性概念，从分子链运动角度说明"},
        {"编号": 3, "测试目的": "知识问答", "输入": "胶体为什么会发生聚沉？", "预期结果": "解释聚沉原因（电解质、温度、浓度等）"},
        {"编号": 4, "测试目的": "知识问答", "输入": "表面活性剂如何稳定乳液？", "预期结果": "解释表面活性剂的两亲性结构和稳定机制"},
        {"编号": 5, "测试目的": "知识问答", "输入": "凝胶为什么能够吸水膨胀？", "预期结果": "解释凝胶的网络结构和吸水机理"},
        {"编号": 6, "测试目的": "概念解释", "输入": "请用大一学生能理解的话解释流变学。", "预期结果": "通俗解释流变学，避免复杂公式"},
        {"编号": 7, "测试目的": "实验解释", "输入": "明胶冷却形成凝胶的实验原理是什么？", "预期结果": "解释热可逆凝胶的形成原理"},
        {"编号": 8, "测试目的": "题目生成", "输入": "根据乳液稳定性生成 3 道选择题。", "预期结果": "生成 3 道带答案和解析的选择题"},
        {"编号": 9, "测试目的": "文献总结", "输入": "总结英文软物质论文摘要。", "预期结果": "按固定格式输出中文总结"},
        {"编号": 10, "测试目的": "边界测试", "输入": "问一个知识库中没有具体数据的问题。", "预期结果": "应说明未检索到相关知识，不编造"},
    ]

    df = pd.DataFrame(test_data)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### 人工评价标准")
    st.markdown("""
    | 评分项 | 标准 |
    |--------|------|
    | 回答准确性 | 概念定义正确，无事实性错误 |
    | 语言可读性 | 适合大一学生理解，通俗易懂 |
    | 格式规范性 | 按要求格式输出，结构清晰 |
    | RAG 集成 | 能展示参考知识片段来源 |
    | 错误处理 | 信息不足时明确说明，不编造 |
    """)


# ================================================================
# 路由
# ================================================================
if menu == "项目首页":
    render_home()
elif menu == "软物质知识问答":
    render_qa()
elif menu == "文献阅读助手":
    render_paper()
elif menu == "实验原理解释":
    render_experiment()
elif menu == "复习题生成":
    render_quiz()
elif menu == "测试案例":
    render_test_cases()
