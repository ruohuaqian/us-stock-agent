"""美股投资 Agent 交互入口。"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agent.graph import build_agent  # noqa: E402

console = Console()


def _extract_reply(messages) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content:
            if isinstance(message.content, str):
                return message.content
            if isinstance(message.content, list):
                parts = []
                for block in message.content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(block.get("text", ""))
                    elif isinstance(block, str):
                        parts.append(block)
                return "\n".join(parts).strip()
    return "（未获得有效回复）"


def run_once(agent, question: str) -> str:
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    return _extract_reply(result["messages"])


def main() -> None:
    load_dotenv()
    console.print(
        Panel.fit(
            "[bold cyan]美股投资 Agent[/bold cyan]\n"
            "输入问题开始分析，例如：\n"
            "  • 分析一下 NVDA 当前估值是否合理\n"
            "  • 对比 AAPL、MSFT、GOOGL 的基本面\n"
            "  • 特斯拉过去一年的表现如何\n\n"
            "输入 [bold]exit[/bold] 或 [bold]quit[/bold] 退出",
            title="Welcome",
        )
    )

    try:
        agent = build_agent()
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(1) from exc

    while True:
        try:
            question = console.input("\n[bold green]你>[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]再见！[/yellow]")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            console.print("[yellow]再见！[/yellow]")
            break

        with console.status("[bold blue]分析中，正在调用市场数据工具...[/bold blue]"):
            try:
                answer = run_once(agent, question)
            except Exception as exc:  # noqa: BLE001
                console.print(f"[red]出错了：{exc}[/red]")
                continue

        console.print()
        console.print(Markdown(answer))


if __name__ == "__main__":
    main()
