"""Інструменти асистента служби доставки посилок (Завдання 1 і 4).

Чотири інструменти на читання (перенесені з ДЗ1):
  list_parcels            -- список посилок клієнта за статусом;
  track_parcel            -- де зараз одна посилка (за номером ТТН);
  check_storage_fee       -- плата за зберігання у відділенні;
  calculate_delivery_cost -- вартість доставки між містами.

Ризиковий інструмент, який змінює дані:
  redirect_parcel         -- переадресація посилки на інше відділення.

Кожен інструмент має Pydantic-схему параметрів. Якщо модель передасть
некоректні аргументи, виклик буде відхилено зі зрозумілим повідомленням.
"""

import json
from datetime import date, timedelta
from enum import StrEnum

from langchain_core.tools import tool
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

FREE_STORAGE_DAYS = 7
STORAGE_FEE_PER_DAY = 20  # грн за день після безкоштовного періоду
REDIRECT_PRICE_SAME_CITY = 40  # грн, переадресація в межах міста
REDIRECT_PRICE_OTHER_CITY = 70  # грн, переадресація в інше місто
MAX_BRANCH = 50  # у кожному місті відділення з номерами 1..50
TTN_ERROR = "Номер ТТН має складатися з 14 цифр, напр. '20450000001001'"


class Status(StrEnum):
    """Можливі статуси посилки."""

    ON_THE_WAY = "в дорозі"
    IN_BRANCH = "у відділенні"
    RECEIVED = "отримано"


class City(StrEnum):
    """Міста, між якими працює доставка."""

    KYIV = "Київ"
    LVIV = "Львів"
    ODESA = "Одеса"
    KHARKIV = "Харків"
    DNIPRO = "Дніпро"


def days_ago(days: int) -> str:
    """Повертає дату, що була вказану кількість днів тому (формат ISO)."""
    return (date.today() - timedelta(days=days)).isoformat()


# Mock-дані замість справжнього API служби доставки
PARCELS = [
    {
        "ttn": "20450000001001",
        "status": Status.IN_BRANCH,
        "city": City.KYIV,
        "branch": 12,
        "arrived_at": days_ago(3),
    },
    {
        "ttn": "20450000001002",
        "status": Status.IN_BRANCH,
        "city": City.LVIV,
        "branch": 5,
        "arrived_at": days_ago(12),
    },
    {
        "ttn": "20450000001003",
        "status": Status.ON_THE_WAY,
        "city": City.ODESA,
        "branch": 7,
        "arrived_at": None,
    },
    {
        "ttn": "20450000001004",
        "status": Status.RECEIVED,
        "city": City.KYIV,
        "branch": 12,
        "arrived_at": days_ago(20),
    },
    {
        "ttn": "20450000001005",
        "status": Status.IN_BRANCH,
        "city": City.KHARKIV,
        "branch": 3,
        "arrived_at": days_ago(9),
    },
]


def find_parcel(ttn: str) -> dict | None:
    """Шукає посилку за номером ТТН; повертає None, якщо такої немає."""
    return next((p for p in PARCELS if p["ttn"] == ttn), None)


def clean_ttn(v: str) -> str:
    """Прибирає пробіли з номера ТТН і перевіряє, що в ньому 14 цифр."""
    v = v.replace(" ", "")
    if not v.isdigit() or len(v) != 14:
        raise ValueError(TTN_ERROR)
    return v


def clean_city(v: str) -> str:
    """Перевіряє, що місто обслуговується; регістр літер не важливий."""
    v = str(v).strip().title()
    if v not in list(City):
        allowed = ", ".join(City)
        raise ValueError(
            f"Місто '{v}' не обслуговується. Доступні міста: {allowed}"
        )
    return v


def redirect_price(old_city: str, new_city: str) -> int:
    """Повертає плату за переадресацію посилки в гривнях."""
    if old_city == new_city:
        return REDIRECT_PRICE_SAME_CITY
    return REDIRECT_PRICE_OTHER_CITY


class ListParcelsInput(BaseModel):
    """Параметри для пошуку посилок за статусом."""

    status: Status = Field(
        description="Статус: 'в дорозі', 'у відділенні' або 'отримано'"
    )

    @field_validator("status", mode="before")
    @classmethod
    def status_is_known(cls, v: str) -> str:
        """Перевіряє, що такий статус існує; регістр літер не важливий.

        mode="before": рядок нормалізується до перетворення на Status.
        """
        v = str(v).strip().lower()
        if v not in list(Status):
            allowed = ", ".join(Status)
            raise ValueError(f"Невідомий статус '{v}'. Доступні: {allowed}")
        return v


class TrackParcelInput(BaseModel):
    """Параметри для відстеження посилки."""

    model_config = ConfigDict(str_strip_whitespace=True)

    ttn: str = Field(
        description="Номер накладної (ТТН) з 14 цифр, напр. '20450000001001'"
    )

    @field_validator("ttn")
    @classmethod
    def ttn_is_valid(cls, v: str) -> str:
        """Перевіряє, що номер ТТН складається з 14 цифр."""
        return clean_ttn(v)


class StorageFeeInput(BaseModel):
    """Параметри для розрахунку плати за зберігання."""

    model_config = ConfigDict(str_strip_whitespace=True)

    ttn: str = Field(
        description="Номер накладної (ТТН) з 14 цифр, напр. '20450000001002'"
    )

    @field_validator("ttn")
    @classmethod
    def ttn_is_valid(cls, v: str) -> str:
        """Перевіряє, що номер ТТН складається з 14 цифр."""
        return clean_ttn(v)


class DeliveryCostInput(BaseModel):
    """Параметри для розрахунку вартості доставки."""

    city_from: City = Field(
        description="Місто відправлення у називному відмінку, напр. 'Київ'"
    )
    city_to: City = Field(
        description="Місто отримання у називному відмінку, напр. 'Львів'"
    )
    weight_kg: float = Field(
        description="Вага посилки в кілограмах: більше 0 і не більше 30"
    )

    @field_validator("city_from", "city_to", mode="before")
    @classmethod
    def city_is_served(cls, v: str) -> str:
        """Перевіряє, що місто обслуговується.

        mode="before": рядок нормалізується до перетворення на City.
        """
        return clean_city(v)

    @field_validator("weight_kg")
    @classmethod
    def weight_in_range(cls, v: float) -> float:
        """Перевіряє, що вага більша за 0 і не перевищує 30 кг."""
        if not 0 < v <= 30:
            raise ValueError("Вага має бути більше 0 і до 30 кг")
        return v


class RedirectInput(BaseModel):
    """Параметри для переадресації посилки."""

    model_config = ConfigDict(str_strip_whitespace=True)

    ttn: str = Field(
        description="Номер накладної (ТТН) з 14 цифр, напр. '20450000001002'"
    )
    new_city: City = Field(
        description="Місто нового відділення у називному відмінку"
    )
    new_branch: int = Field(
        description="Номер нового відділення: ціле число від 1 до 50"
    )

    @field_validator("ttn")
    @classmethod
    def ttn_is_valid(cls, v: str) -> str:
        """Перевіряє, що номер ТТН складається з 14 цифр."""
        return clean_ttn(v)

    @field_validator("new_city", mode="before")
    @classmethod
    def city_is_served(cls, v: str) -> str:
        """Перевіряє, що місто обслуговується."""
        return clean_city(v)

    @field_validator("new_branch")
    @classmethod
    def branch_in_range(cls, v: int) -> int:
        """Перевіряє, що відділення з таким номером існує."""
        if not 1 <= v <= MAX_BRANCH:
            raise ValueError(
                f"Номер відділення має бути від 1 до {MAX_BRANCH}"
            )
        return v


@tool(args_schema=ListParcelsInput)
def list_parcels(status: Status) -> list[dict]:
    """Отримати список посилок клієнта із заданим статусом.

    Використовуй, коли клієнт питає про свої посилки загалом і не
    називає номер ТТН: що зараз в дорозі, що чекає у відділенні,
    що вже отримано. Якщо статус у запиті не названо, виклич
    інструмент окремо для кожного статусу.
    Якщо номер ТТН уже відомий, використовуй track_parcel.

    Args:
        status: 'в дорозі', 'у відділенні' або 'отримано'.

    Returns:
        Список посилок. Для кожної: ttn (номер накладної), status,
        city і branch (місто та номер відділення призначення),
        arrived_at (дата прибуття у відділення; null, якщо посилка
        ще в дорозі). Порожній список, якщо таких посилок немає.

    Приклад: list_parcels(status='у відділенні')
    """
    return [p for p in PARCELS if p["status"] == status]


@tool(args_schema=TrackParcelInput)
def track_parcel(ttn: str) -> dict:
    """Дізнатися, де зараз одна посилка, за її номером ТТН.

    Використовуй, коли клієнт називає номер накладної і питає про
    статус або місцезнаходження саме цієї посилки.
    Не використовуй для пошуку всіх посилок клієнта (це list_parcels)
    і для розрахунку плати за зберігання (це check_storage_fee).

    Args:
        ttn: Номер накладної з 14 цифр; пробіли дозволені.

    Returns:
        Дані посилки: ttn, status ('в дорозі', 'у відділенні' або
        'отримано'), city і branch (місто та номер відділення
        призначення), arrived_at (дата прибуття у відділення або null).
        Якщо посилки з таким номером немає -- поле error з поясненням.

    Приклад: track_parcel(ttn='20450000001003')
    """
    parcel = find_parcel(ttn)
    if parcel is None:
        return {"error": f"Посилку з ТТН {ttn} не знайдено"}
    return parcel


@tool(args_schema=StorageFeeInput)
def check_storage_fee(ttn: str) -> dict:
    """Порахувати плату за зберігання посилки у відділенні.

    Використовуй, коли питають, скільки треба заплатити за зберігання,
    скільки днів посилка вже лежить у відділенні або чи зберігання
    ще безкоштовне. Тариф відомий лише цьому інструменту, тому не
    рахуй плату самостійно за датами. Для кількох посилок виклич
    інструмент окремо для кожного номера ТТН.

    Args:
        ttn: Номер накладної з 14 цифр; пробіли дозволені.

    Returns:
        ttn, days_in_branch (скільки днів посилка у відділенні),
        free_days (безкоштовний період), paid_days (платні дні),
        fee_uah (сума до сплати в гривнях).
        Поле error, якщо посилки немає або вона не у відділенні.

    Приклад: check_storage_fee(ttn='20450000001002')
    """
    parcel = find_parcel(ttn)
    if parcel is None:
        return {"error": f"Посилку з ТТН {ttn} не знайдено"}
    status = parcel["status"]
    if status != Status.IN_BRANCH:
        return {"error": f"Посилка не у відділенні (статус: {status})"}

    days = (date.today() - date.fromisoformat(parcel["arrived_at"])).days
    paid_days = max(0, days - FREE_STORAGE_DAYS)
    return {
        "ttn": ttn,
        "days_in_branch": days,
        "free_days": FREE_STORAGE_DAYS,
        "paid_days": paid_days,
        "fee_uah": paid_days * STORAGE_FEE_PER_DAY,
    }


@tool(args_schema=DeliveryCostInput)
def calculate_delivery_cost(
    city_from: City,
    city_to: City,
    weight_kg: float,
) -> dict:
    """Порахувати вартість доставки посилки між двома містами.

    Використовуй, коли питають, скільки коштує відправити посилку.
    Ціна залежить від ваги та від того, чи збігаються міста, тому
    не називай її без виклику інструмента. Для кількох посилок
    виклич інструмент окремо для кожної.

    Args:
        city_from: Місто відправлення у називному відмінку.
        city_to: Місто отримання у називному відмінку.
        weight_kg: Вага посилки в кілограмах, більше 0 і до 30.

    Returns:
        city_from, city_to, weight_kg і price_uah (ціна в гривнях).

    Приклад: calculate_delivery_cost(city_from='Київ',
    city_to='Львів', weight_kg=2.5)
    """
    if weight_kg <= 2:
        price = 70
    elif weight_kg <= 10:
        price = 110
    else:
        price = 160
    if city_from == city_to:
        price -= 20  # доставка в межах одного міста дешевша
    return {
        "city_from": city_from,
        "city_to": city_to,
        "weight_kg": weight_kg,
        "price_uah": price,
    }


@tool(args_schema=RedirectInput)
def redirect_parcel(ttn: str, new_city: City, new_branch: int) -> dict:
    """Переадресувати посилку на інше відділення (РИЗИКОВА ДІЯ).

    Дія платна і незворотна: після оформлення скасувати її не можна,
    тому вона виконується лише після підтвердження людиною.
    Використовуй, тільки коли клієнт прямо просить переадресувати
    посилку і назвав місто та номер нового відділення.
    Не використовуй, щоб дізнатися правила чи ціну переадресації.

    Args:
        ttn: Номер накладної з 14 цифр; пробіли дозволені.
        new_city: Місто нового відділення у називному відмінку.
        new_branch: Номер нового відділення, від 1 до 50.

    Returns:
        ttn, old_city і old_branch (звідки переадресовано), new_city
        і new_branch (куди), price_uah (плата за переадресацію),
        status (після переадресації посилка знову 'в дорозі').
        Поле error, якщо посилки немає, її вже отримано або вона
        і так прямує до цього відділення.

    Приклад: redirect_parcel(ttn='20450000001002', new_city='Київ',
    new_branch=12)
    """
    parcel = find_parcel(ttn)
    if parcel is None:
        return {"error": f"Посилку з ТТН {ttn} не знайдено"}
    if parcel["status"] == Status.RECEIVED:
        return {"error": "Посилку вже отримано, переадресація неможлива"}
    old_city, old_branch = parcel["city"], parcel["branch"]
    if (old_city, old_branch) == (new_city, new_branch):
        return {"error": "Посилка і так прямує до цього відділення"}

    parcel["city"] = new_city
    parcel["branch"] = new_branch
    parcel["status"] = Status.ON_THE_WAY
    parcel["arrived_at"] = None
    return {
        "ttn": ttn,
        "old_city": old_city,
        "old_branch": old_branch,
        "new_city": new_city,
        "new_branch": new_branch,
        "price_uah": redirect_price(old_city, new_city),
        "status": parcel["status"],
    }


# redirect_parcel сюди не входить: він підключається окремо в hitl.py
TOOLS = [
    list_parcels,
    track_parcel,
    check_storage_fee,
    calculate_delivery_cost,
]


if __name__ == "__main__":
    # Демонстрація: успішні виклики та виклики, які відхиляє валідація
    calls = [
        (list_parcels, {"status": "у відділенні"}),
        (list_parcels, {"status": "загублено"}),
        (track_parcel, {"ttn": "2045 0000 0010 03"}),
        (track_parcel, {"ttn": "123"}),
        (check_storage_fee, {"ttn": "20450000001002"}),
        (check_storage_fee, {"ttn": "номер"}),
        (
            calculate_delivery_cost,
            {"city_from": "київ", "city_to": "Львів", "weight_kg": 2.5},
        ),
        (
            calculate_delivery_cost,
            {"city_from": "Київ", "city_to": "Париж", "weight_kg": 2.5},
        ),
        (
            calculate_delivery_cost,
            {"city_from": "Київ", "city_to": "Львів", "weight_kg": -1},
        ),
        (
            redirect_parcel,
            {"ttn": "20450000001002", "new_city": "Київ", "new_branch": 12},
        ),
        (track_parcel, {"ttn": "20450000001002"}),
        (
            redirect_parcel,
            {"ttn": "20450000001004", "new_city": "Львів", "new_branch": 5},
        ),
        (
            redirect_parcel,
            {"ttn": "20450000001001", "new_city": "Париж", "new_branch": 1},
        ),
        (
            redirect_parcel,
            {"ttn": "20450000001001", "new_city": "Київ", "new_branch": 99},
        ),
    ]
    for t, args in calls:
        try:
            output = t.invoke(args)
            label = "ERROR" if "error" in output else "OK"
            # json.dumps показує значення Enum як звичайні рядки
            result = json.dumps(output, ensure_ascii=False)
            print(f"[{label}] {t.name}({args}) -> {result}\n\n")
        except ValidationError as error:
            message = error.errors()[0]["msg"]
            print(f"[REJECTED] {t.name}({args}) -> {message}\n")
