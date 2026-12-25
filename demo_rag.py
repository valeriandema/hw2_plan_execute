"""Демонстрація agentic RAG (Завдання 3).

Агент сам вирішує, коли шукати в базі знань (search_knowledge),
а коли викликати інший інструмент. Для кожного запиту друкується,
які інструменти було викликано. Траєкторії запусків зберігаються
у trajectory_rag.json.

Запуск: python demo_rag.py
"""

from plan_execute import logger, run_agent

QUESTIONS = [
    # довідкові питання: відповідь є лише в базі знань
    "Чи можна переслати готівку або павербанк?",
    "Скільки коштує зберігання посилки після безкоштовного періоду?",
    # дані конкретної посилки та розрахунки: база знань не потрібна
    "Скільки я винен за зберігання посилки 20450000001005?",
    "Скільки коштує доставка посилки 5 кг з Одеси до Харкова?",
    # змішаний запит: і дані посилки, і правила
    "Посилка 20450000001002 чекає у відділенні. Скільки я вже винен "
    "за зберігання і скільки коштує переадресувати її в інше місто?",
]


def used_tools() -> list[str]:
    """Назви інструментів, викликаних в останньому запуску (з логера)."""
    names = []
    for step in logger.runs[-1]["trajectory"]:
        for call in step["tool_calls"]:
            names.append(call["name"])
    return names


if __name__ == "__main__":
    summary = []
    for i, question in enumerate(QUESTIONS, 1):
        run_agent(question, thread_id=f"rag-{i}")
        names = used_tools()
        print(f"[TOOLS_USED] {names}")
        summary.append((question, names))

    print("\n=== Які інструменти обрав агент ===")
    for question, names in summary:
        rag = "RAG" if "search_knowledge" in names else "без RAG"
        print(f"- {question[:60]} -> {', '.join(names)} ({rag})")

    print()
    logger.save("trajectory_rag.json")
