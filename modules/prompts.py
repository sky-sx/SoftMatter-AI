"""Prompt 模板模块：为各功能构建结构化 Prompt。"""


def build_qa_prompt(question: str, context: str) -> str:
    """构建知识问答 Prompt。"""
    return f"""你是一名软物质科学与工程专业的学习助教。
请根据以下知识库内容和用户问题进行回答。

要求：
1. 回答要适合大一学生理解；
2. 先给出简洁定义，再解释原理；
3. 如涉及专业术语，请进行通俗解释；
4. 不确定的内容要说明"不确定"，不要编造；
5. 最后列出关键词。

知识库内容：
{context}

用户问题：
{question}"""


def build_paper_prompt(abstract: str) -> str:
    """构建文献总结 Prompt。"""
    return f"""你是一名软物质材料方向的文献阅读助手。
请阅读下面的论文摘要，并按固定格式输出中文总结。

要求：
1. 如果原文是英文，请用中文总结；
2. 只总结摘要中明确出现的信息；
3. 不要编造作者没有提供的数据、结论或实验条件；
4. 信息不足时请说明"摘要中未明确说明"。

输出格式：
1. 研究背景：
2. 研究问题：
3. 研究方法：
4. 主要结果：
5. 研究意义：
6. 关键词：
7. 适合课堂汇报的一句话总结：

论文摘要：
{abstract}"""


def build_experiment_prompt(experiment: str, context: str = "") -> str:
    """构建实验原理解释 Prompt。"""
    ctx_section = f"参考知识：\n{context}\n\n" if context else ""
    return f"""你是一名软物质实验课程助教。
请分析以下实验步骤，并输出结构化解释。

要求：
1. 语言适合大一学生理解；
2. 强调实验原理，而不是鼓励危险操作；
3. 对不确定或需要专业教师确认的内容进行提示；
4. 不要生成危险化学品、极端条件或不安全操作建议。

{ctx_section}实验步骤：
{experiment}

输出格式：
1. 实验目的：
2. 实验原理：
3. 关键变量：
4. 可能误差来源：
5. 安全注意事项：
6. 改进建议："""


def build_quiz_prompt(
    topic: str,
    choice_count: int = 2,
    true_false_count: int = 2,
    short_answer_count: int = 1,
    context: str = "",
) -> str:
    """构建复习题生成 Prompt。"""
    ctx_section = f"参考知识：\n{context}\n\n" if context else ""
    return f"""你是一名软物质课程教师。
请根据以下知识点和参考知识生成复习题。

要求：
1. 题目适合大一学生；
2. 包含选择题、判断题和简答题；
3. 每道题都要给出答案和解析；
4. 不要生成超出软物质基础课程范围太多的内容；
5. 若参考知识不足，可以基于基础概念生成，但不要编造具体实验数据。

{ctx_section}知识点：
{topic}

请生成：
- {choice_count} 道选择题；
- {true_false_count} 道判断题；
- {short_answer_count} 道简答题。"""
