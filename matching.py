"""Подбор специалистов по бизнесу, задаче, профилям и кейсам. Ввод и вывод — данные Python."""

from math import hypot, isfinite


RULES = {
    "task_case": {
        "weight": 50,
        "features": {"semantic": 35, "process": 25, "tools": 25, "solution": 15},
    },
    "task_contractor": {
        "weight": 25,
        "features": {"specializations": 50, "tools": 30, "solution": 20},
    },
    "business_case": {
        "weight": 15,
        "features": {"industry": 25, "size": 15, "channels": 15, "systems": 20,
                     "model": 10, "branches": 15, "volume": 15},
    },
    "business_contractor": {
        "weight": 10,
        "features": {"industry": 60, "systems": 40},
    },
}


def cosine(left, right):
    """Отсутствующий вектор означает неизвестное сходство, а не несовпадение."""
    if left is None or right is None:
        return None
    if len(left) != len(right):
        raise ValueError("Размерности эмбеддингов задачи и кейса различаются.")
    for vector in (left, right):
        if not any(vector) or not all(type(x) in (float, int) and isfinite(x) for x in vector):
            raise ValueError("Нужен ненулевой эмбеддинг из конечных чисел.")
    a, b = hypot(*left), hypot(*right)
    score = sum((x / a) * (y / b) for x, y in zip(left, right))
    return max(0.0, min(1.0, score))


def overlap(required, actual):
    if not required or actual is None:
        return None

    def values(x):
        return {str(i).casefold() for i in (x if isinstance(x, list) else [x])}

    targets = values(required)
    return len(targets & values(actual)) / len(targets)


def aggregate(features):
    """Нормализуем сначала признаки внутри группы, затем доступные группы."""
    components = {}
    for name, rules in RULES.items():
        weights = rules["features"]
        known = {k: w for k, w in weights.items() if features[name].get(k) is not None}
        total = sum(known.values())
        score = sum(w * features[name][k] for k, w in known.items()) / total if total else None
        components[name] = dict(score=score, coverage=total / sum(weights.values()),
                                weights={k: w / total for k, w in known.items()}, values=features[name])
    total = sum(RULES[k]["weight"] for k, c in components.items() if c["score"] is not None)
    for key, c in components.items():
        c["weight"] = RULES[key]["weight"] / total if c["score"] is not None else 0
    score = sum(c["weight"] * (c["score"] or 0) for c in components.values()) if total else None
    coverage = sum(RULES[k]["weight"] * c["coverage"] for k, c in components.items())
    return dict(similarity=score, coverage=coverage / sum(r["weight"] for r in RULES.values()),
                components=components)


def ratio(a, b):
    if not all(type(v) in (float, int) and v > 0 for v in (a, b)):
        return None
    return min(a, b) / max(a, b)


def compare(task, business, case, contractor):
    """Оценка одного кейса и его автора, до проверки обязательных условий."""
    semantic = cosine(task.get("embedding"), case.get("embedding"))
    tools = task.get("required_integrations")
    systems = business.get("systems")
    return aggregate({
        "task_case": dict(semantic=semantic, process=overlap(task.get("process_id"), case.get("process_id")),
                          tools=overlap(tools, case.get("integrations")),
                          solution=overlap(task.get("solution_type"), case.get("solution_type"))),
        "task_contractor": dict(specializations=overlap(task.get("specializations"), contractor.get("specializations")),
                                tools=overlap(tools, contractor.get("integrations")),
                                solution=overlap(task.get("solution_type"), contractor.get("solution_types"))),
        "business_case": dict(industry=overlap(business.get("industry"), case.get("industry")),
                              size=overlap(business.get("business_size"), case.get("business_size")),
                              channels=overlap(business.get("channels"), case.get("channels")),
                              model=overlap(business.get("business_model"), case.get("business_model")),
                              branches=ratio(business.get("branch_count"), case.get("branch_count")),
                              volume=ratio(business.get("monthly_leads"), case.get("monthly_leads")),
                              systems=overlap(systems, case.get("integrations"))),
        "business_contractor": dict(industry=overlap(business.get("industry"), contractor.get("industries")),
                                    systems=overlap(systems, contractor.get("integrations"))),
    })


def assess(task, contractor, quote):
    """Цена и срок влияют на допуск, но не на сходство."""
    checks = []

    def check(field, matches, hard, **details):
        status = "unknown" if matches is None else "match" if matches else "conflict"
        checks.append(dict(field=field, status=status, hard=hard, **details))

    for tool in task.get("required_integrations") or []:
        check("integration", overlap(tool, contractor.get("integrations")), True, tool=tool)
    check("availability", contractor.get("available"), True)

    price = quote.get("price_rub")
    budget = task.get("budget_rub")
    if price is None or budget is not None:
        check("budget", None if price is None else price <= budget,
              task.get("budget_hard", False), actual=price, limit=budget)
    deadline = task.get("deadline_days")
    if deadline is not None:
        days = quote.get("lead_days")
        if days is None:
            days = contractor.get("lead_days")
        check("deadline", None if days is None else days <= deadline,
              task.get("deadline_hard", False), actual=days, limit=deadline)
    return checks


def recommend(business, task, contractors, cases, *, quotes=None, limit=5):
    """Вернуть рейтинг уникальных специалистов и отдельно исключённых по условиям."""
    if type(limit) is not int or limit < 1:
        raise ValueError("limit должен быть положительным целым числом.")
    for field, hard in (("budget_rub", "budget_hard"), ("deadline_days", "deadline_hard")):
        if task.get(hard) and task.get(field) is None:
            raise ValueError(f"Для {hard} укажите {field}.")

    people = {}
    for person in contractors:
        if person["id"] in people:
            raise ValueError(f"Повторный идентификатор специалиста: {person['id']}")
        people[person["id"]] = person

    quotes = quotes or {}
    tags = set(task.get("tags") or []) - {"lead", "booking"}
    process = task.get("process_id")
    best = {}
    for case in cases:
        matched_tags = tags.intersection(case.get("tags") or [])
        if not matched_tags and not (process and process == case.get("process_id")):
            continue
        person_id = case["contractor"]
        if person_id not in people:
            raise ValueError(f"Не найден автор кейса {case['id']}: {person_id}")
        result = compare(task, business, case, people[person_id])
        if result["similarity"] is None:
            continue
        verified = case.get("evidence") in ("verified", "verified_demo")
        priority = (verified, result["similarity"])
        if person_id not in best or priority > best[person_id][0]:
            best[person_id] = priority, case, result, not matched_tags

    candidates, excluded = [], []
    for person_id, (priority, case, result, process_only) in best.items():
        person = people[person_id]
        checks = assess(task, person, quotes.get(person_id, {}))
        hard = {c["status"] for c in checks if c["hard"]}
        item = {
            **result, "similarity": round(result["similarity"], 3),
            "id": person_id, "name": person.get("name", person_id),
            "case_id": case["id"], "case_title": case.get("title"),
            "verified": priority[0], "process_match_only": process_only, "checks": checks,
        }
        if "conflict" in hard:
            item["status"] = "excluded"
            excluded.append(item)
        else:
            item["status"] = "needs_confirmation" if "unknown" in hard else "compatible"
            candidates.append(item)

    # Сначала отбираем до limit с учётом условий, затем показываем по сходству.
    candidates.sort(key=lambda c: (
        c["status"] != "compatible", not c["verified"],
        sum(check["status"] == "conflict" for check in c["checks"]), -c["similarity"], c["id"],
    ))
    selected = candidates[:limit]
    selected.sort(key=lambda c: -c["similarity"])
    return {"candidates": selected, "excluded": excluded}
