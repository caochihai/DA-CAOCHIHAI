import re
import copy
from fractions import Fraction

def evaluate_game24(sample: dict, result: dict) -> dict:
    expr = result.get("extracted_answer", "")
    if not expr:
        return {"correct": False, "error_type": "no_answer",
                "model_expression": "", "expected_solution": sample["solution"]}

    nums_in_expr = sorted([int(x) for x in re.findall(r'\d+', expr)])
    if nums_in_expr != sorted(sample["numbers"]):
        return {"correct": False, "error_type": "wrong_numbers",
                "model_expression": expr, "expected_solution": sample["solution"]}

    try:
        val = eval(expr, {"__builtins__": {}})
        correct    = abs(float(val) - 24.0) < 1e-6
        error_type = None if correct else "fraction_error"
        return {"correct": correct, "error_type": error_type,
                "model_expression": expr, "expected_solution": sample["solution"]}
    except Exception as e:
        return {"correct": False, "error_type": f"eval_error:{e}",
                "model_expression": expr, "expected_solution": sample["solution"]}

def evaluate_prontoqa(sample: dict, result: dict) -> dict:
    raw = result.get("extracted_answer", "").lower().strip()
    if not raw:
        return {"correct": False, "error_type": "no_answer",
                "model_answer": raw, "expected_answer": str(sample["answer"])}

    predicted = "true" in raw
    correct   = (predicted == sample["answer"])

    error_type = None
    if not correct:
        resp = result.get("raw_response", "").lower()
        distractor_mentioned = any(
            d.lower()[:20] in resp for d in sample.get("distractor_texts", [])
        )
        error_type = "distractor_confused" if distractor_mentioned else "hallucination"

    return {"correct": correct, "error_type": error_type,
            "model_answer": raw, "expected_answer": str(sample["answer"])}

def _parse_actions(raw: str) -> list:
    raw_no_space = raw.replace(" ", "")
    pattern = r'(pick_up\([^)]+\)|put_down\([^)]+\)|stack\([^)]+\)|unstack\([^)]+\))'
    return re.findall(pattern, raw_no_space)

def _clone_state(state: dict) -> dict:
    return copy.deepcopy(state)

def _simulate_action(action: str, state: dict) -> tuple:
    s = _clone_state(state)
    m = re.match(r'(\w+)\(([^)]+)\)', action)
    if not m: return False, state
    op   = m.group(1)
    args = [a.strip() for a in m.group(2).split(",")]

    if op == "pick_up" and len(args) == 1:
        X = args[0]
        if X in s["clear"] and X in s["on_table"] and s["holding"] is None:
            s["on_table"].remove(X); s["clear"].remove(X); s["holding"] = X
            return True, s

    elif op == "put_down" and len(args) == 1:
        X = args[0]
        if s["holding"] == X:
            s["on_table"].append(X); s["clear"].append(X); s["holding"] = None
            return True, s

    elif op == "stack" and len(args) == 2:
        X, Y = args
        if s["holding"] == X and Y in s["clear"]:
            s["on"].append([X, Y]); s["clear"].remove(Y)
            s["clear"].append(X); s["holding"] = None
            return True, s

    elif op == "unstack" and len(args) == 2:
        X, Y = args
        on_tuples = [tuple(p) for p in s["on"]]
        if (X, Y) in on_tuples and X in s["clear"] and s["holding"] is None:
            s["on"] = [p for p in s["on"] if tuple(p) != (X, Y)]
            s["clear"].append(Y); s["clear"].remove(X); s["holding"] = X
            return True, s

    return False, state

def _check_goal(state: dict, goal: dict) -> bool:
    return (set(map(tuple, state["on"])) == set(map(tuple, goal["on"])) and
            set(state["on_table"])        == set(goal["on_table"]))

def evaluate_blocksworld(sample: dict, result: dict) -> dict:
    raw_plan = result.get("extracted_answer", "")
    if not raw_plan:
        return {"correct": False, "error_type": "no_answer",
                "steps_valid": 0, "total_steps": 0}

    actions = _parse_actions(raw_plan)
    state   = _clone_state(sample["initial_state"])

    steps_valid = 0
    error_type  = None

    for i, action in enumerate(actions):
        if i > 0 and action == actions[i - 1]:
            error_type = "state_lost"
            break
        valid, new_state = _simulate_action(action, state)
        if not valid:
            error_type = "invalid_action"
            break
        state = new_state
        steps_valid += 1

    goal_reached = _check_goal(state, sample["goal_state"])
    if not goal_reached and error_type is None:
        error_type = "incomplete_plan"

    return {
        "correct":      goal_reached,
        "error_type":   error_type,
        "steps_valid":  steps_valid,
        "total_steps":  len(actions),
        "model_plan":   actions,
        "optimal_plan": sample["optimal_plan"]
    }
