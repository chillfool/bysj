import sys
import warnings
from pathlib import Path

# 忽略不必要的警告
warnings.filterwarnings("ignore")

sys.path.append(str(Path(__file__).parent))

from src.agents.core_agent import run_agent

if __name__ == "__main__":
    # ===================== 测试场景 =====================
    # 场景1：只提需求，自动感知本地数据
    #print("\n>>> 测试：自动感知本地数据")
    #USER_INPUT = "帮我对主变做一个最新的全面检测诊断。"

    # 场景2：提供完整数据 (取消注释切换)
    USER_INPUT = r"""
    请帮我诊断：
    1. 巡检日志："今日巡检发现油位下降，变压器表面有油渍"
    2. 油色谱数据：[95, 50, 28, 85, 1.5, 110, 1200]
    3. 图片路径：D:\bysj\webwxgetmsgimg-4-_jpg.rf.5bd54bb340919af83a1fbed11bba2413.jpg
    """

    # ===================== 运行 =====================
    final_report = run_agent(USER_INPUT)

    print("\n" + "=" * 60)
    print("📋  最终诊断报告")
    print("=" * 60)
    print(final_report)
