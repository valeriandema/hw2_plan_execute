"""Plan-and-Execute агент служби доставки посилок (Завдання 1 і 2).

Граф: START -> planner -> executor -> replanner -> (executor або END)

planner складає план через structured output (модель Plan), executor
виконує по одному кроку плану, replanner після кожного кроку вирішує,
що робити далі (модель ReplanDecision): продовжити, змінити кроки,
що залишились, або завершити і скласти відповідь клієнту.

Запобіжники із safety.py (ліміт кроків, тайм-аут, зациклення)
зупиняють роботу достроково: агент не падає, а повертає часткову
відповідь із причиною зупинки (stop_reason). Кожен вузол записує
свій крок у траєкторію (logger.py).

Стан графа після кожного вузла зберігає SqliteSaver у файл
agent_state.db. Сесії розрізняються за thread_id.

Запуск:
  python plan_execute.py          # три приклади запитів
  python plan_execute.py start    # виконати 2 кроки плану і зупинитись
  python plan_execute.py state    # показати збережений стан сесії
  python plan_execute.py resume   # продовжити сесію до кінця
  python plan_execute.py run session-002 "запит"   # інша сесія
  python plan_execute.py threads  # усі сесії з agent_state.db
Другим аргументом можна передати thread_id, третім - текст запиту.
"""

import json
import operator
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from knowledge import search_knowledge
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from logger import TrajectoryLogger
from pydantic import BaseModel, Field, ValidationError
from safety import MAX_STEPS, TIMEOUT_SECONDS, LoopDetector, check_limits
from tools import TOOLS

load_dotenv()

DB_PATH = Path(__file__).parent / "agent_state.db"

PLANNER_PROMPT = """Ти планувальник асистента служби доставки посилок.
Склади план виконання запиту клієнта: від 1 до 5 кроків.
Кожен крок - одна конкретна дія, яку можна виконати одним інструментом.
Наприкінці кроку в дужках вкажи назву цього інструмента.
Для простого запиту достатньо одного кроку.
Не додавай кроків, для яких немає інструмента, і окремого кроку для
фінальної відповіді клієнту: її буде складено автоматично.

Доступні інструменти:
{tools}

Запит клієнта: {query}"""

EXECUTOR_PROMPT = """Ти асистент служби доставки посилок.
Виконай ОДИН крок плану. Якщо для кроку потрібні дані, виклич
інструмент і нічого не вигадуй. Інші кроки плану не виконуй.

Запит клієнта: {query}
Крок, який треба виконати: {step}
Результати попередніх кроків:
{results}"""

REPLANNER_PROMPT = """Оціни прогрес виконання плану асистента служби
доставки посилок.

Запит клієнта: {query}
Результати виконаних кроків:
{results}
Кроки, що залишились:
{remaining}

Обери рішення:
- continue: останній крок вдався і кроки, що залишились, ще потрібні;
- replan: результат показав помилку або нові дані, через які кроки,
  що залишились, треба змінити. В updated_steps поверни новий список
  кроків, які ще НЕ виконано (уже виконані не повторюй). Кожен крок
  пиши як у плані: конкретна дія з усіма даними (ТТН, місто тощо),
  наприкінці в дужках назва інструмента;
- finish: запит уже повністю виконано або виконати його неможливо.

Якщо людина відхилила дію або змінила її параметри, не плануй цю
дію повторно: залиш лише ті кроки, які ще мають сенс, або обери
finish.

Доступні інструменти для нових кроків:
{tools}"""

FINAL_PROMPT = """Склади відповідь клієнту служби доставки українською.
Використовуй лише результати виконаних кроків і нічого не вигадуй:
не додавай порад та обіцянок, яких у результатах немає.
Не згадуй назви інструментів і номери кроків.

Запит клієнта: {query}
Результати виконаних кроків:
{results}"""

STOPPED_NOTE = """

Роботу довелося зупинити достроково: {reason}.
На початку відповіді повідом про зупинку та її причину, далі напиши,
що вдалося з'ясувати і чого для повної відповіді бракує."""


class Plan(BaseModel):
    """План виконання задачі."""

    goal: str = Field(description="Головна ціль задачі")
    steps: list[str] = Field(
        description="Список кроків для досягнення цілі, по порядку"
    )


class ReplanDecision(BaseModel):
    """Рішення replanner: продовжити, перепланувати або завершити."""

    action: Literal["continue", "replan", "finish"] = Field(
        description=(
            "continue=виконати наступний крок, replan=змінити план, "
            "finish=завершити"
        )
    )
    updated_steps: list[str] | None = Field(
        default=None,
        description="Оновлені кроки (тільки якщо action=replan)",
    )
    reasoning: str = Field(description="Пояснення рішення")


class PlanExecuteState(TypedDict):
    messages: Annotated[list, operator.add]
    plan: list[str]  # список кроків
    current_step: int  # поточний крок (0-indexed)
    results: list[str]  # результати виконаних кроків
    completed: bool
    max_steps: int  # ліміт кроків для цього запуску
    timeout: float  # ліміт часу для цього запуску в секундах
    stop_reason: str  # причина зупинки запобіжником ("" - не спрацював)


llm = ChatOpenAI(
    model=os.environ["LLM_MODEL"],
    temperature=0,
    timeout=TIMEOUT_SECONDS,
)
planner_llm = llm.with_structured_output(Plan)
replanner_llm = llm.with_structured_output(ReplanDecision)

tools = TOOLS + [search_knowledge]
tools_by_name = {t.name: t for t in tools}

logger = TrajectoryLogger()
loop_detector = LoopDetector()
run_started = time.monotonic()  # початок поточного запуску


def describe_tools() -> str:
    """Короткий перелік інструментів для промптів: назва і призначення."""
    lines = []
    for t in tools:
        first_line = t.description.strip().splitlines()[0]
        lines.append(f"- {t.name}: {first_line}")
    return "\n".join(lines)


def planner_node(state: PlanExecuteState) -> dict:
    """Генерує план виконання задачі."""
    query = state["messages"][0].content
    prompt = PLANNER_PROMPT.format(tools=describe_tools(), query=query)
    plan = planner_llm.invoke(prompt)

    print(f"[GOAL] {plan.goal}")
    for i, step in enumerate(plan.steps, 1):
        print(f"[PLAN] {i}. {step}")
    logger.log_step("planner", query, f"{plan.goal} | План: {plan.steps}")
    return {
        "plan": plan.steps,
        "current_step": 0,
        "results": [],
        "messages": [AIMessage(content=f"План: {plan.steps}")],
    }


def run_tool(name: str, args: dict) -> str:
    """Викликає інструмент і повертає результат текстом.

    Помилка не зупиняє граф: її текст стає результатом кроку, і
    replanner може змінити план.
    """
    print(f"[TOOL_CALL] {name}({args})")
    try:
        output = tools_by_name[name].invoke(args)
        if not isinstance(output, str):
            output = json.dumps(output, ensure_ascii=False)
    except ValidationError as error:
        problems = "; ".join(e["msg"] for e in error.errors())
        output = f"Помилка валідації: {problems}"
    except Exception as error:
        output = f"Помилка: {error}"
    print(f"[TOOL_CALL_RESULT] {output[:200]}")
    return f"{name}: {output}"


def ask_executor_llm(state: PlanExecuteState):
    """Просить LLM виконати поточний крок плану.

    Returns:
        Відповідь моделі (з tool_calls або текстом) і причину зупинки:
        непорожню, якщо модель утретє поспіль просить той самий виклик.
    """
    current_step = state["plan"][state["current_step"]]
    print(f"[STEP {len(state['results']) + 1}] {current_step}")

    llm_with_tools = llm.bind_tools(tools)
    prompt = EXECUTOR_PROMPT.format(
        query=state["messages"][0].content,
        step=current_step,
        results="\n".join(state["results"]) or "(ще немає)",
    )
    response = llm_with_tools.invoke(prompt)

    reason = ""
    looped_tool = loop_detector.check_step(response.tool_calls)
    if looped_tool:
        reason = f"виявлено зациклення на виклику {looped_tool}"
        logger.log_step("executor", current_step, reason, response.tool_calls)
    return response, reason


def step_done(state: PlanExecuteState, response, outputs: list[str]) -> dict:
    """Записує результат кроку і переходить до наступного.

    Args:
        state: Поточний стан графа.
        response: Відповідь моделі на цьому кроці.
        outputs: Результати викликаних інструментів.
    """
    step_idx = state["current_step"]
    current_step = state["plan"][step_idx]
    step_number = len(state["results"]) + 1

    result = "\n".join(outputs) or response.text
    if not outputs:
        print(f"[STEP_RESULT] {result[:200]}")
    logger.log_step("executor", current_step, result, response.tool_calls)

    return {
        "current_step": step_idx + 1,
        "results": [
            *state["results"],
            f"Крок {step_number}: {current_step} -> {result}",
        ],
        "messages": [
            AIMessage(content=f"Виконано крок {step_number}: {result}")
        ],
    }


def executor_node(state: PlanExecuteState) -> dict:
    """Виконує поточний крок плану."""
    if state["current_step"] >= len(state["plan"]):
        return {"completed": True}

    response, stop_reason = ask_executor_llm(state)
    if stop_reason:
        return {"stop_reason": stop_reason}

    # якщо LLM викликав інструменти - виконати всі виклики
    outputs = [run_tool(tc["name"], tc["args"]) for tc in response.tool_calls]
    return step_done(state, response, outputs)


def finish(state: PlanExecuteState, reason: str = "") -> dict:
    """Завершує роботу: складає відповідь клієнту з результатів кроків.

    Якщо спрацював запобіжник (reason), відповідь буде частковою
    і почнеться з причини зупинки.
    """
    prompt = FINAL_PROMPT.format(
        query=state["messages"][0].content,
        results="\n".join(state["results"]) or "(немає)",
    )
    if reason:
        print(f"[STOPPED] {reason}")
        prompt += STOPPED_NOTE.format(reason=reason)
    answer = llm.invoke(prompt).text
    print(f"[FINAL_ANSWER] {answer}")
    logger.log_step("replanner", reason or "складання відповіді", answer)
    return {
        "completed": True,
        "stop_reason": reason,
        "messages": [AIMessage(content=answer)],
    }


def replanner_node(state: PlanExecuteState) -> dict:
    """Вирішує: продовжити, перепланувати або завершити."""
    plan = state["plan"]
    step_idx = state["current_step"]
    results = state["results"]

    # запобіжники: зациклення (його виявив executor), ліміт кроків, час
    reason = state["stop_reason"]
    if not reason and step_idx < len(plan):
        elapsed = time.monotonic() - run_started
        reason = check_limits(
            len(results), elapsed, state["max_steps"], state["timeout"]
        )
    if reason:
        return finish(state, reason)

    if step_idx >= len(plan):
        return finish(state)

    remaining = plan[step_idx:]
    prompt = REPLANNER_PROMPT.format(
        query=state["messages"][0].content,
        results="\n".join(results),
        remaining="\n".join(f"- {step}" for step in remaining),
        tools=describe_tools(),
    )
    decision = replanner_llm.invoke(prompt)
    print(f"[REPLAN] {decision.action}: {decision.reasoning}")
    logger.log_step(
        "replanner",
        f"Залишились кроки: {remaining}",
        f"{decision.action}: {decision.reasoning}",
    )

    if decision.action == "finish":
        return finish(state)
    if decision.action == "replan" and decision.updated_steps:
        for i, step in enumerate(decision.updated_steps, 1):
            print(f"[NEW_PLAN] {i}. {step}")
        return {
            "plan": decision.updated_steps,
            "current_step": 0,
            "messages": [
                AIMessage(content=f"Новий план: {decision.updated_steps}")
            ],
        }

    return {}  # continue - нічого не змінювати


def should_end(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    if state.get("completed"):
        return END
    return "executor"


def build_app(executor=executor_node):
    """Збирає граф і компілює його з checkpointer.

    Args:
        executor: Функція вузла executor (у hitl.py вона інша).
    """
    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges("replanner", should_end)

    # файл, а не :memory: - стан переживає перезапуск процесу
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    saver = SqliteSaver(conn)
    return graph.compile(checkpointer=saver)


app = build_app()


def make_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def run_graph(graph_app, graph_input, thread_id: str, stop_after=None):
    """Виконує граф і повертає стан сесії.

    Граф працює до кінця або поки executor не виконає stop_after
    кроків: тоді виконання обривається, ніби процес упав.

    Args:
        graph_app: Скомпільований граф.
        graph_input: Початковий стан або None, щоб продовжити сесію.
        thread_id: Ідентифікатор сесії.
        stop_after: Після скількох кроків плану обірвати виконання.
    """
    global run_started
    run_started = time.monotonic()
    loop_detector.reset()

    config = make_config(thread_id)
    steps_done = 0
    stream = graph_app.stream(graph_input, config, stream_mode="updates")
    for update in stream:
        if "executor" in update:
            steps_done += 1
            if stop_after and steps_done >= stop_after:
                print(f"[STOP] виконання обірвано після {steps_done} кроків")
                break
    return graph_app.get_state(config).values


def run_agent(
    question: str,
    thread_id: str,
    max_steps: int = MAX_STEPS,
    timeout: float = TIMEOUT_SECONDS,
    stop_after: int | None = None,
    graph_app=None,
) -> dict:
    """Запускає агента на одному запиті користувача.

    Args:
        question: Текст запиту.
        thread_id: Ідентифікатор сесії, під яким зберігається стан.
        max_steps: Скільки кроків плану дозволено виконати.
        timeout: Скільки секунд дозволено на запуск.
        stop_after: Після скількох кроків обірвати виконання.
        graph_app: Скомпільований граф (за замовчуванням app).
    """
    graph_app = graph_app or app
    logger.start_run(question, thread_id)

    # нова задача починає сесію з чистого стану
    graph_app.checkpointer.delete_thread(thread_id)

    print(f"\n[USER] {question}")
    print(f"[THREAD] {thread_id}")
    initial_state = {
        "messages": [HumanMessage(content=question)],
        "plan": [],
        "current_step": 0,
        "results": [],
        "completed": False,
        "max_steps": max_steps,
        "timeout": timeout,
        "stop_reason": "",
    }
    return run_graph(graph_app, initial_state, thread_id, stop_after)


def resume_agent(thread_id: str, graph_app=None, answer=None) -> dict:
    """Продовжує збережену сесію з останнього checkpoint.

    Args:
        thread_id: Ідентифікатор сесії.
        graph_app: Скомпільований граф (за замовчуванням app).
        answer: Відповідь людини, якщо сесія зупинена на interrupt.
    """
    graph_app = graph_app or app
    graph_input = None
    label = "(продовження сесії)"
    if answer is not None:
        graph_input = Command(resume=answer)
        label = f"(відповідь людини: {answer})"
    logger.start_run(label, thread_id)
    print(f"\n[RESUME] продовжуємо сесію {thread_id}")
    return run_graph(graph_app, graph_input, thread_id)


def print_state(thread_id: str, graph_app=None) -> None:
    """Друкує стан сесії, збережений у agent_state.db."""
    graph_app = graph_app or app
    snapshot = graph_app.get_state(make_config(thread_id))
    values = snapshot.values
    if not values:
        print(f"[STATE] сесії {thread_id} немає в {DB_PATH.name}")
        return

    done = len(values["results"])
    print(f"[STATE] thread_id: {thread_id}")
    print(f"[STATE] запит: {values['messages'][0].content}")
    print(f"[STATE] наступний вузол: {snapshot.next or 'немає'}")
    print(f"[STATE] completed: {values['completed']}")
    print(f"[STATE] current_step: {values['current_step']}")
    print(f"[STATE] план ({len(values['plan'])} кроків):")
    for i, step in enumerate(values["plan"]):
        mark = "x" if i < values["current_step"] else " "
        print(f"    [{mark}] {step}")
    print(f"[STATE] результати ({done}):")
    for result in values["results"]:
        print(f"    {result[:150]}")


def print_threads() -> None:
    """Друкує короткий стан усіх сесій, збережених у agent_state.db."""
    thread_ids = []
    for checkpoint in app.checkpointer.list(None):
        thread_id = checkpoint.config["configurable"]["thread_id"]
        if thread_id not in thread_ids:
            thread_ids.append(thread_id)

    for thread_id in sorted(thread_ids):
        values = app.get_state(make_config(thread_id)).values
        status = "завершено" if values["completed"] else "не завершено"
        steps = f"{len(values['results'])} кроків виконано"
        query = values["messages"][0].content[:50]
        print(f"[THREAD] {thread_id}: {status}, {steps} | {query}")


QUESTIONS = [
    # три запити різної складності: 1 крок, 2 кроки, 3 кроки
    "Де зараз моя посилка 20450000001003?",
    "Чи можна відправити павербанк і скільки коштує доставка "
    "посилки 1.5 кг з Києва до Львова?",
    "Які мої посилки у відділенні, скільки я заплачу за їх "
    "зберігання і що буде, якщо не заберу їх ще місяць?",
]

if __name__ == "__main__":
    args = sys.argv[1:]
    command = args[0] if args else "demo"
    thread_id = args[1] if len(args) > 1 else "session-001"
    question = args[2] if len(args) > 2 else QUESTIONS[2]

    if command == "demo":
        print(app.get_graph().draw_mermaid())
        for i, demo_question in enumerate(QUESTIONS, 1):
            run_agent(demo_question, thread_id=f"demo-{i}")

    elif command == "start":
        run_agent(question, thread_id, stop_after=2)
        print(f"\n[CHECKPOINT] стан збережено в {DB_PATH.name}")

    elif command == "run":
        run_agent(question, thread_id)

    elif command == "state":
        print_state(thread_id)

    elif command == "threads":
        print_threads()

    elif command == "resume":
        print_state(thread_id)
        if app.get_state(make_config(thread_id)).next:
            resume_agent(thread_id)
        else:
            print("[RESUME] продовжувати нічого: сесію завершено або її немає")

    if logger.runs:
        print()
        logger.save("trajectory.json")
