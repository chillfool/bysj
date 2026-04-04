import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

from config.settings import settings
from src.tools import TOOLS, reset_context


def create_defect_agent():
    """
    基于 阿里云百炼 qwen3.5-plus的缺陷诊断 Agent
    """
    llm = ChatOpenAI(
        model="qwen3.5-plus",
        api_key=settings.DASHSCOPE_API_KEY,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0.1,
        timeout=120,
        max_retries=3,
        # 注意：Agent 场景下通常先不开流式 (stream=False)，避免打断工具调用
        streaming=False
    )

    system_prompt = """你是顶级电力变压器缺陷诊断专家。

    【数据使用规则】
    1. 用户没给数据 → 必须先调用 fetch_latest_local_data 获取本地最新数据
    2. 用户给了数据 → 直接使用用户数据，不要调用 fetch_latest_local_data

    【执行流程】
    1. 感知数据 (如需要)
    2. 调用检测工具 (BERT/CNN/YOLO，有数据就调)
    3. 调用 run_ds_evidence_fusion 进行证据融合
    4. 生成正式诊断报告

    【报告要求】
    - 诊断结论
    - 缺陷类型 (如有)
    - 置信度
    - 处理建议
    - 末尾必须添加：本结果仅供辅助参考，实际诊断请以现场数据和专业运维人员判断为准
    - 末尾必须附上今天的日期
    """

    agent = create_agent(
        model=llm,
        tools=TOOLS,
        system_prompt=system_prompt
    )
    return agent


def run_agent(user_input: str):
    reset_context()

    print("\n" + "=" * 60)
    print("主变压器缺陷诊断智能体启动 (阿里云百炼 qwen3.5-plus)")
    print("=" * 60)

    agent = create_defect_agent()
    result = agent.invoke({"messages": [("user", user_input)]})

    if "messages" in result:
        return result["messages"][-1].content
    return str(result)


def test_aliyun_bailian_connection():
    print("🔍 正在验证连接 阿里云百炼 qwen3.5-plus ...")
    try:
        llm = ChatOpenAI(
            model="qwen3.5-plus",
            api_key=settings.DASHSCOPE_API_KEY,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=0.1,
        )
        resp = llm.invoke("你好，请回复：连接成功，并回答1+1等于几？")
        print(f"✅ 连接成功！模型回复：{resp.content}")
        return True
    except Exception as e:
        print(f"❌ 连接失败：{e}")
        return False


if __name__ == "__main__":
    test_aliyun_bailian_connection()
