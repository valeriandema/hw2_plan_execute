"""Демонстрація запобіжників агента.

Кожен сценарій запускає справжнього агента в умовах, за яких
спрацьовує один із запобіжників:
  1) max_steps  - плану з трьох кроків дозволено лише один крок;
  2) timeout    - на той самий запит дається 1 секунда замість 120;
  3) зациклення - клієнт просить перевірити посилку чотири рази
                  окремими кроками: третій однаковий виклик поспіль
                  детектор не виконує і зупиняє агента.

У кожному випадку агент не падає, а повертає часткову відповідь
із причиною зупинки. Траєкторії всіх трьох запусків зберігаються
у trajectory_safety.json.

Запуск: python demo_safety.py
"""

from plan_execute import logger, run_agent

QUESTION = (
    "Які мої посилки у відділенні, скільки я заплачу за їх "
    "зберігання і що буде, якщо не заберу їх ще місяць?"
)
LOOP_QUESTION = (
    "Перевір статус посилки 20450000001003 чотири рази поспіль, "
    "кожну перевірку зроби окремим кроком плану."
)

SCENARIOS = [
    ("Ліміт кроків (max_steps=1)", QUESTION, {"max_steps": 1}),
    ("Тайм-аут (timeout=1 с)", QUESTION, {"timeout": 1}),
    ("Зациклення (той самий виклик тричі поспіль)", LOOP_QUESTION, {}),
]

if __name__ == "__main__":
    for i, (title, question, limits) in enumerate(SCENARIOS, 1):
        print(f"\n=== {title} ===")
        state = run_agent(question, thread_id=f"safety-{i}", **limits)
        print(f"[STOP_REASON] {state['stop_reason']}")
        print(f"[STEPS_DONE] {len(state['results'])} з {len(state['plan'])}")

    print()
    logger.save("trajectory_safety.json")
