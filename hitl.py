"""Human-in-the-Loop для ризикового інструмента (Завдання 4).

redirect_parcel змінює дані й коштує грошей, тому перед його викликом
executor зупиняє граф через interrupt() і показує людині, що саме
буде зроблено. Стан зберігається в agent_state.db (SqliteSaver),
тому відповідь людини може прийти вже в іншому процесі.

Запуск:
  python hitl.py start    # дійти до interrupt і вийти
  python hitl.py state    # що чекає на підтвердження
  python hitl.py approve  # підтвердити дію і продовжити
  python hitl.py reject hitl-demo "задорого"  # відхилити з причиною
  python hitl.py edit hitl-demo new_branch=8  # змінити параметри
  python hitl.py chat     # усе в одному процесі, рішення з клавіатури
Другим аргументом можна передати thread_id, третім - текст запиту
(для reject - причину відмови, для edit - правки параметр=значення).
"""

import sys

from langgraph.types import interrupt
from plan_execute import (
    PlanExecuteState,
    ask_executor_llm,
    build_app,
    logger,
    make_config,
    print_state,
    resume_agent,
    run_agent,
    run_tool,
    step_done,
    tools,
    tools_by_name,
)
from pydantic import ValidationError
from tools import find_parcel, redirect_parcel, redirect_price

RISKY_TOOLS = {"redirect_parcel"}  # набір ризикових tools
EDITABLE = {"new_city", "new_branch"}  # ТТН людина змінити не може

QUESTION = (
    "Посилка 20450000001002 чекає у Львові, а я зараз у Києві. "
    "Дізнайся правила переадресації і переадресуй її на відділення 12 "
    "у Києві."
)

# тепер planner, executor і replanner знають про ризиковий інструмент
tools.append(redirect_parcel)
tools_by_name[redirect_parcel.name] = redirect_parcel


def describe_redirect(args: dict) -> str:
    """Пояснює людині, що саме зробить redirect_parcel і скільки це коштує."""
    ttn = str(args.get("ttn", "")).replace(" ", "")
    new_city = str(args.get("new_city", ""))
    lines = [
        "Підтвердіть ризикову дію: переадресація посилки",
        f"ТТН: {ttn}",
        f"Куди: {new_city}, відділення {args.get('new_branch')}",
    ]
    parcel = find_parcel(ttn)
    if parcel:
        old_city, old_branch = parcel["city"], parcel["branch"]
        price = redirect_price(old_city, new_city)
        lines.insert(2, f"Звідки: {old_city}, відділення {old_branch}")
        lines.append(f"Плата: {price} грн, скасувати переадресацію неможливо")
    return "\n".join(lines)


def executor_with_hitl(state: PlanExecuteState) -> dict:
    """Executor з interrupt для ризикових tools."""
    if state["current_step"] >= len(state["plan"]):
        return {"completed": True}

    response, stop_reason = ask_executor_llm(state)
    if stop_reason:
        return {"stop_reason": stop_reason}

    outputs = []
    for tc in response.tool_calls:
        args = tc["args"]
        note = ""
        if tc["name"] in RISKY_TOOLS:
            # INTERRUPT: граф зупиняється і чекає на рішення людини
            answer = interrupt(
                {
                    "action": tc["name"],
                    "args": args,
                    "message": describe_redirect(args),
                }
            )
            if not answer.get("approved"):
                reason = answer.get("reason") or "без пояснення"
                print(f"[REJECTED] {tc['name']}: {reason}")
                outputs.append(
                    f"{tc['name']}: Людина відхилила дію ({reason}). "
                    "Дію НЕ виконано."
                )
                continue
            # після resume вузол виконується з початку і LLM викликається
            # вдруге, тому беремо аргументи, які бачила людина
            args = answer.get("args", args)
            if answer.get("edited"):
                note = " (параметри змінила людина перед підтвердженням)"
            print(f"[APPROVED] {tc['name']}({args})")
        outputs.append(run_tool(tc["name"], args) + note)

    return step_done(state, response, outputs)


app_hitl = build_app(executor_with_hitl)


def get_interrupt(thread_id: str) -> dict | None:
    """Повертає дані interrupt, на якому зупинилась сесія, або None."""
    snapshot = app_hitl.get_state(make_config(thread_id))
    for task in snapshot.tasks:
        for item in task.interrupts:
            return item.value
    return None


def print_interrupt(thread_id: str) -> None:
    """Друкує, яке підтвердження зараз чекає на людину."""
    pending = get_interrupt(thread_id)
    if pending is None:
        print("[INTERRUPT] немає дій, що чекають на підтвердження")
        return
    print("[INTERRUPT] граф зупинено, потрібне рішення людини:")
    for line in pending["message"].splitlines():
        print(f"    {line}")
    print(f"    tool: {pending['action']}, параметри: {pending['args']}")


def edit_args(args: dict, changes: list[str]) -> dict:
    """Застосовує правки виду new_branch=8 до параметрів дії."""
    new_args = dict(args)
    for change in changes:
        key, _, value = change.partition("=")
        if key not in EDITABLE:
            print(f"[EDIT] параметр {key} змінювати не можна, пропущено")
            continue
        new_args[key] = int(value) if value.isdigit() else value
        print(f"[EDIT] {key}: {args.get(key)} -> {new_args[key]}")
    return new_args


def edit_interrupt(thread_id: str, pending: dict, changes: list[str]) -> None:
    """Підтверджує дію зі зміненими параметрами."""
    new_args = edit_args(pending["args"], changes)
    if new_args == pending["args"]:
        print("[EDIT] нічого не змінено, дія й далі чекає на рішення")
        return
    try:
        # неправильні значення не пропускаємо, сесія лишається на паузі
        tools_by_name[pending["action"]].args_schema(**new_args)
    except ValidationError as error:
        problems = "; ".join(e["msg"] for e in error.errors())
        print(f"[EDIT] помилка в параметрах: {problems}")
        print("[EDIT] дія й далі чекає на рішення")
        return
    for line in describe_redirect(new_args).splitlines()[1:]:
        print(f"    {line}")
    answer_interrupt(
        thread_id, {"approved": True, "args": new_args, "edited": True}
    )


def answer_interrupt(thread_id: str, answer: dict) -> None:
    """Передає рішення людини в граф і продовжує виконання."""
    resume_agent(thread_id, app_hitl, answer)
    if get_interrupt(thread_id):
        # у плані може бути ще одна ризикова дія
        print()
        print_interrupt(thread_id)


def ask_human(thread_id: str) -> None:
    """Питає рішення в терміналі, поки є дії, що чекають на людину."""
    while True:
        pending = get_interrupt(thread_id)
        if pending is None:
            return
        try:
            choice = input(
                "Ваше рішення [y - підтвердити, n - відхилити, e - змінити]: "
            )
            choice = choice.strip().lower()
            if choice == "y":
                answer_interrupt(
                    thread_id, {"approved": True, "args": pending["args"]}
                )
            elif choice == "n":
                reason = input("Причина відмови: ").strip()
                answer_interrupt(
                    thread_id, {"approved": False, "reason": reason}
                )
            elif choice == "e":
                changes = input("Правки (напр. new_branch=8): ").split()
                edit_interrupt(thread_id, pending, changes)
            else:
                print("Введіть y, n або e")
        except (EOFError, KeyboardInterrupt):
            # пауза вже збережена в agent_state.db
            print(f"\n[PAUSED] сесія {thread_id} чекає на рішення")
            print(f"[PAUSED] продовжити: python hitl.py approve {thread_id}")
            return


if __name__ == "__main__":
    cli_args = sys.argv[1:]
    command = cli_args[0] if cli_args else "start"
    default_thread = "hitl-chat" if command == "chat" else "hitl-demo"
    thread_id = cli_args[1] if len(cli_args) > 1 else default_thread
    question = cli_args[2] if len(cli_args) > 2 else QUESTION

    if command == "start":
        run_agent(question, thread_id, graph_app=app_hitl)
        print()
        print_interrupt(thread_id)

    elif command == "state":
        print_state(thread_id, app_hitl)
        print_interrupt(thread_id)

    elif command == "approve":
        pending = get_interrupt(thread_id)
        if pending is None:
            print_interrupt(thread_id)
        else:
            # виконуємо з тими параметрами, які людина бачила
            answer_interrupt(
                thread_id, {"approved": True, "args": pending["args"]}
            )

    elif command == "reject":
        if get_interrupt(thread_id) is None:
            print_interrupt(thread_id)
        else:
            reason = cli_args[2] if len(cli_args) > 2 else ""
            answer_interrupt(thread_id, {"approved": False, "reason": reason})

    elif command == "edit":
        pending = get_interrupt(thread_id)
        if pending is None:
            print_interrupt(thread_id)
        else:
            edit_interrupt(thread_id, pending, cli_args[2:])

    elif command == "chat":
        run_agent(question, thread_id, graph_app=app_hitl)
        print()
        print_interrupt(thread_id)
        ask_human(thread_id)

    if logger.runs:
        print()
        logger.save("trajectory_hitl.json")
