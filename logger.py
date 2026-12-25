"""Логування траєкторії виконання агента у JSON.

Траєкторія - це послідовність кроків одного запуску агента. Для
кожного кроку зберігаються: номер, вузол графа, вхід, вихід, виклики
інструментів, час запису, тривалість кроку та час від початку запуску.
За цим файлом можна розібрати, що саме агент робив і де помилився.

Запуск тут - це один виклик графа в одному процесі. Якщо сесію
(thread_id) зупинили і продовжили пізніше, у файлі буде два запуски
з однаковим thread_id.
"""

import json
import os
import time
from datetime import datetime, timezone

MAX_FIELD_LENGTH = 500


class TrajectoryLogger:
    """Збирає кроки запусків агента і зберігає їх у JSON-файл.

    Використання: start_run() перед запуском агента, log_step()
    у кожному вузлі графа, save() - після завершення всіх запусків.
    Один логер може зібрати кілька запусків поспіль.
    """

    def __init__(self):
        self.runs: list[dict] = []
        self.start_time = time.monotonic()
        self.last_step_time = self.start_time

    def start_run(self, query: str, thread_id: str = "") -> None:
        """Починає запис траєкторії нового запуску агента.

        Args:
            query: Запит користувача, з якого починається запуск.
            thread_id: Ідентифікатор сесії в checkpointer.
        """
        self.start_time = time.monotonic()
        self.last_step_time = self.start_time
        self.runs.append(
            {
                "query": query,
                "thread_id": thread_id,
                "total_steps": 0,
                "total_time_ms": 0,
                "trajectory": [],
            }
        )

    def log_step(
        self,
        node: str,
        input_data: str,
        output_data: str,
        tool_calls: list | None = None,
    ) -> None:
        """Додає один крок до траєкторії поточного запуску.

        Тривалість кроку (duration_ms) рахується як час від попереднього
        запису, elapsed_ms - як час від початку запуску.

        Args:
            node: Назва вузла графа (planner, executor або replanner).
            input_data: Що вузол отримав на вхід.
            output_data: Що вузол повернув.
            tool_calls: Виклики інструментів на цьому кроці.
        """
        now = time.monotonic()
        run = self.runs[-1]
        elapsed_ms = int((now - self.start_time) * 1000)
        run["trajectory"].append(
            {
                "step": len(run["trajectory"]) + 1,
                "node": node,
                "input": input_data[:MAX_FIELD_LENGTH],
                "output": output_data[:MAX_FIELD_LENGTH],
                "tool_calls": tool_calls or [],
                "timestamp": datetime.now(tz=timezone.utc).isoformat(),
                "duration_ms": int((now - self.last_step_time) * 1000),
                "elapsed_ms": elapsed_ms,
            }
        )
        run["total_steps"] = len(run["trajectory"])
        run["total_time_ms"] = elapsed_ms
        self.last_step_time = now

    def save(self, filepath: str) -> None:
        """Дописує траєкторії запусків у JSON-файл.

        Запуски з попередніх процесів у файлі зберігаються: так видно
        і зупинку сесії, і її продовження після перезапуску.

        Args:
            filepath: Шлях до файлу, напр. "trajectory.json".
        """
        runs = []
        if os.path.exists(filepath):
            with open(filepath, encoding="utf-8") as f:
                runs = json.load(f)
        runs.extend(self.runs)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(runs, f, ensure_ascii=False, indent=2)
        print(f"Траєкторію збережено: {filepath} (запусків: {len(runs)})")
        self.runs = []
