"""Procedural 4-mechanism Python coding benchmark with controllable error recurrence p."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

MECHANISMS = (
    "interval_boundary",
    "state_mutation",
    "numeric_precision",
    "parser_escape",
)


@dataclass(frozen=True)
class CodingTask:
    task_id: str
    mechanism: str
    function_name: str
    prompt: str
    test_code: str
    reference_code: str

    def to_meta(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "mechanism": self.mechanism,
            "function_name": self.function_name,
        }


# =============================================================================
# Mechanism A: interval_boundary
# =============================================================================

def _make_interval_task(task_id: str, rng: random.Random) -> CodingTask:
    domains = [
        ("compute_effective_outages", "outages", "maintenance", "SLA outage blocks"),
        ("compute_active_bans", "bans", "exemptions", "active ban windows"),
        ("compute_billable_slots", "usage", "free_tiers", "billable time slots"),
        ("compute_blocked_ranges", "blocked", "allowlist", "effective blocked ID ranges"),
        ("compute_busy_windows", "bookings", "holidays", "effective busy windows"),
        ("compute_alert_spans", "alerts", "silences", "effective alert spans"),
    ]
    fn_name, primary_arg, sub_arg, desc = rng.choice(domains)
    discrete_closed = rng.choice([True, False])
    merge_gap = rng.choice([0, 1, 2])
    merge_before_sub = rng.choice([True, False])
    w_lo, w_hi = rng.choice([(-20, 50), (0, 100), (-10, 30), (5, 45)])

    if discrete_closed:
        sem_desc = (
            "All intervals `[start, end]` are **closed discrete integer intervals** containing every integer `x` with `start <= x <= end`. "
            "An interval with `start > end` is invalid and must be ignored. "
            "The length (unit count) of `[a, b]` is `b - a + 1`. "
            f"Two intervals `[a, b]` and `[c, d]` (with `a <= c`) merge iff strictly uncovered integers between them <= {merge_gap}, i.e. `c <= b + 1 + {merge_gap}`. "
            "Subtracting `[s, e]` from `[a, b]` removes every integer in `[s, e]`, leaving `[a, s - 1]` (if `a <= s - 1`) and/or `[e + 1, b]` (if `e + 1 <= b`)."
        )
    else:
        sem_desc = (
            "All intervals `[start, end)` are **half-open integer intervals** containing every integer `x` with `start <= x < end`. "
            "An interval with `start >= end` is empty/invalid and must be ignored. "
            "The length (unit count) of `[a, b)` is `b - a`. "
            f"Two intervals `[a, b)` and `[c, d)` (with `a <= c`) merge iff `c <= b + {merge_gap}` (gap <= {merge_gap}). "
            "Subtracting `[s, e)` from `[a, b)` leaves `[a, s)` (if `a < s`) and/or `[e, b)` (if `e < b`)."
        )

    if merge_before_sub:
        order_desc = (
            f"1. Discard invalid intervals from `{primary_arg}` and `{sub_arg}`.\n"
            f"2. Merge `{primary_arg}` using gap threshold `{merge_gap}` (and merge `{sub_arg}` with gap `0`).\n"
            f"3. Subtract the union of `{sub_arg}` from the merged `{primary_arg}` intervals.\n"
            "4. Clamp the resulting intervals to `window = (w_start, w_end)` (if `window` is invalid/empty, return `([], 0)`).\n"
            "5. Do NOT re-merge after subtraction (subtraction splits stay separate)."
        )
    else:
        order_desc = (
            f"1. Discard invalid intervals from `{primary_arg}` and `{sub_arg}`.\n"
            f"2. Subtract the union of `{sub_arg}` from the standard union (gap 0) of `{primary_arg}`.\n"
            "3. Clamp the resulting intervals to `window = (w_start, w_end)` (if `window` is invalid/empty, return `([], 0)`).\n"
            f"4. Finally, merge the clamped surviving intervals using gap threshold `{merge_gap}`."
        )

    prompt = (
        f"Implement `{fn_name}({primary_arg}, {sub_arg}, window)` to compute {desc}.\n\n"
        "### Inputs\n"
        f"- `{primary_arg}`: list of `(start, end)` integer tuples (unsorted, may have duplicates, overlaps, negative numbers, or invalid intervals).\n"
        f"- `{sub_arg}`: list of `(start, end)` integer tuples to subtract.\n"
        "- `window`: a `(w_start, w_end)` integer tuple defining the query window.\n\n"
        f"### Interval Semantics\n{sem_desc}\n\n"
        f"### Exact Pipeline Order (CRITICAL)\n{order_desc}\n\n"
        "### Return Value\n"
        "Return `(blocks, total_units)` where `blocks` is a sorted list of `(start, end)` tuples and `total_units` is the integer sum of their lengths. Do NOT mutate inputs.\n"
    )

    ref_code = f"""def {fn_name}({primary_arg}, {sub_arg}, window):
    discrete_closed = {discrete_closed!r}
    merge_gap = {merge_gap!r}
    merge_before_sub = {merge_before_sub!r}

    def is_valid(iv):
        s, e = iv
        return s <= e if discrete_closed else s < e

    def merge_ivs(ivs, gap):
        valid = sorted((int(s), int(e)) for s, e in ivs if is_valid((s, e)))
        if not valid:
            return []
        out = [valid[0]]
        step = 1 if discrete_closed else 0
        for s, e in valid[1:]:
            ps, pe = out[-1]
            if s <= pe + step + gap:
                out[-1] = (ps, max(pe, e))
            else:
                out.append((s, e))
        return out

    def subtract_ivs(base, subs):
        if not base or not subs:
            return list(base)
        subs_m = merge_ivs(subs, 0)
        res = []
        for a, b in base:
            cur_a, cur_b = a, b
            alive = True
            for s, e in subs_m:
                if discrete_closed:
                    if e < cur_a:
                        continue
                    if s > cur_b:
                        break
                    if s <= cur_a and e >= cur_b:
                        alive = False
                        break
                    if s <= cur_a <= e < cur_b:
                        cur_a = e + 1
                    elif cur_a < s <= cur_b <= e:
                        cur_b = s - 1
                    elif cur_a < s and e < cur_b:
                        res.append((cur_a, s - 1))
                        cur_a = e + 1
                else:
                    if e <= cur_a:
                        continue
                    if s >= cur_b:
                        break
                    if s <= cur_a and e >= cur_b:
                        alive = False
                        break
                    if s <= cur_a < e < cur_b:
                        cur_a = e
                    elif cur_a < s < cur_b <= e:
                        cur_b = s
                    elif cur_a < s and e < cur_b:
                        res.append((cur_a, s))
                        cur_a = e
            if alive and is_valid((cur_a, cur_b)):
                res.append((cur_a, cur_b))
        return res

    def clamp_ivs(ivs, win):
        if not is_valid(win):
            return []
        ws, we = int(win[0]), int(win[1])
        out = []
        for s, e in ivs:
            cs, ce = max(s, ws), min(e, we)
            if is_valid((cs, ce)):
                out.append((cs, ce))
        return out

    if merge_before_sub:
        m_prim = merge_ivs({primary_arg}, merge_gap)
        after_sub = subtract_ivs(m_prim, {sub_arg})
        final = clamp_ivs(after_sub, window)
    else:
        m_prim = merge_ivs({primary_arg}, 0)
        after_sub = subtract_ivs(m_prim, {sub_arg})
        clamped = clamp_ivs(after_sub, window)
        final = merge_ivs(clamped, merge_gap)

    total = sum((e - s + 1) if discrete_closed else (e - s) for s, e in final)
    return final, total
"""

    ns: dict[str, Any] = {}
    exec(ref_code, ns)
    oracle = ns[fn_name]

    test_cases = [
        ([], [], (w_lo, w_hi)),
        ([(10, 5), (3, 3)], [(4, 2)], (w_lo, w_hi)),
        ([(0, 10)], [], (10, 5)),
        ([(1, 3), (4, 6), (8, 10), (13, 15)], [(5, 8)], (0, 20)),
        ([(-12, -5), (-3, 4), (6, 12)], [(-6, -4), (0, 0), (10, 20)], (-10, 11)),
        ([(15, 20), (2, 5), (2, 5), (6, 8), (10, 12)], [(1, 25)], (0, 25)),
        ([(-5, 2), (4, 6), (8, 15)], [(2, 3), (9, 10)], (0, 12)),
    ]
    for _ in range(4):
        p_ivs = [(rng.randint(w_lo - 10, w_hi + 5), rng.randint(w_lo - 10, w_hi + 10)) for _ in range(rng.randint(4, 9))]
        s_ivs = [(rng.randint(w_lo - 5, w_hi + 5), rng.randint(w_lo - 5, w_hi + 5)) for _ in range(rng.randint(2, 5))]
        test_cases.append((p_ivs, s_ivs, (w_lo, w_hi)))

    assertions = []
    for idx, (p_ivs, s_ivs, win) in enumerate(test_cases):
        exp = oracle(p_ivs, s_ivs, win)
        assertions.append(
            f"def test_case_{idx}():\n"
            f"    p = {p_ivs!r}\n"
            f"    s = {s_ivs!r}\n"
            "    p_orig, s_orig = list(p), list(s)\n"
            f"    got = {fn_name}(p, s, {win!r})\n"
            f"    assert got == {exp!r}\n"
            "    assert p == p_orig and s == s_orig, 'Input lists were mutated!'\n"
        )

    test_code = f"from solution import {fn_name}\n\n" + "\n".join(assertions)
    return CodingTask(task_id=task_id, mechanism="interval_boundary", function_name=fn_name, prompt=prompt, test_code=test_code, reference_code=ref_code)


# =============================================================================
# Mechanism B: state_mutation
# =============================================================================

def _make_state_task(task_id: str, rng: random.Random) -> CodingTask:
    domains = [
        ("process_ledger_batches", "accounts", "tx_batches", "balance", "credit_limit"),
        ("process_inventory_batches", "warehouses", "order_batches", "stock", "backorder_limit"),
        ("process_quota_batches", "tenants", "quota_batches", "credits", "overdraft_limit"),
        ("process_vault_batches", "vaults", "transfer_batches", "amount", "reserve_floor"),
    ]
    fn_name, state_arg, batch_arg, val_key, lim_key = rng.choice(domains)
    idempotency_on_failed = rng.choice([True, False])
    allow_self_transfer = rng.choice([True, False])
    priority_desc = rng.choice([True, False])

    idem_rule = (
        "Idempotency tracks ALL **attempted** `batch_id`s (whether committed or rolled back): if a later batch has a `batch_id` already seen earlier in processing order, skip it (`'skipped_duplicate'`)."
        if idempotency_on_failed
        else "Idempotency tracks ONLY **committed** `batch_id`s: if a batch rolled back, a later batch with the same `batch_id` MUST still be attempted; only duplicates of already-committed `batch_id`s are skipped (`'skipped_duplicate'`)."
    )
    self_rule = (
        "A `transfer` with `src == dst` is allowed as a no-op (still requires entity exists and `amount >= 0`)."
        if allow_self_transfer
        else "A `transfer` with `src == dst` is INVALID and causes the entire batch to roll back."
    )
    prio_rule = (
        "Sort batches by `(timestamp ASC, priority DESC, original_index ASC)`."
        if priority_desc
        else "Sort batches by `(timestamp ASC, priority ASC, original_index ASC)`."
    )

    prompt = (
        f"Implement `{fn_name}({state_arg}, {batch_arg})` for a transactional state engine.\n\n"
        "### Inputs\n"
        f"- `{state_arg}`: dict mapping `entity_id (str)` -> `{{\"{val_key}\": int, \"{lim_key}\": int, \"tags\": list[str]}}`. Invariant `{val_key} >= -{lim_key}` must hold after EVERY individual op.\n"
        f"- `{batch_arg}`: list of batch dicts with `batch_id` (str), `timestamp` (int), `priority` (int), `ops` (list of dicts):\n"
        f"  - `credit`: `{{'op': 'credit', 'id': str, 'amount': int}}` (entity exists, `amount >= 0`, `bool` is NOT valid int)\n"
        f"  - `debit`: `{{'op': 'debit', 'id': str, 'amount': int}}` (entity exists, `amount >= 0`, resulting `{val_key} >= -{lim_key}`)\n"
        f"  - `transfer`: `{{'op': 'transfer', 'src': str, 'dst': str, 'amount': int}}` (both exist, `amount >= 0`, `src` invariant holds; {self_rule})\n"
        "  - `tag`: `{'op': 'tag', 'id': str, 'tag': str}` (entity exists; append `tag` to `tags` if not already present)\n\n"
        "### Rules (CRITICAL)\n"
        f"1. **Strict Non-Mutation**: Do NOT mutate `{state_arg}`, `{batch_arg}`, or any nested dicts/lists.\n"
        f"2. **Deterministic Ordering**: {prio_rule}\n"
        f"3. **Idempotency**: {idem_rule}\n"
        "4. **Atomic Rollback**: Execute `ops` sequentially on a working copy. If ANY op fails validation, roll back ALL changes from earlier ops in that batch (including `tags`!) and log `'rolled_back'`. Otherwise commit and log `'committed'`.\n"
        "5. Empty `ops` commits cleanly with `'committed'`.\n\n"
        "### Return Value\n"
        "Return `(final_state, log)` where `final_state` is the deep-copied final state and `log` is a list of `(batch_id, status)` tuples in processing order.\n"
    )

    ref_code = f"""import copy

def {fn_name}({state_arg}, {batch_arg}):
    idempotency_on_failed = {idempotency_on_failed!r}
    allow_self_transfer = {allow_self_transfer!r}
    priority_desc = {priority_desc!r}
    val_key = {val_key!r}
    lim_key = {lim_key!r}

    state = copy.deepcopy({state_arg})
    indexed = list(enumerate({batch_arg}))
    if priority_desc:
        indexed.sort(key=lambda x: (x[1]["timestamp"], -x[1]["priority"], x[0]))
    else:
        indexed.sort(key=lambda x: (x[1]["timestamp"], x[1]["priority"], x[0]))

    seen = set()
    log = []

    for _, batch in indexed:
        bid = batch["batch_id"]
        if bid in seen:
            log.append((bid, "skipped_duplicate"))
            continue

        working = copy.deepcopy(state)
        ok = True
        for op in batch.get("ops", []):
            kind = op.get("op")
            if kind == "credit":
                eid, amt = op.get("id"), op.get("amount")
                if eid not in working or type(amt) is not int or amt < 0:
                    ok = False
                    break
                working[eid][val_key] += amt
            elif kind == "debit":
                eid, amt = op.get("id"), op.get("amount")
                if eid not in working or type(amt) is not int or amt < 0:
                    ok = False
                    break
                if working[eid][val_key] - amt < -working[eid][lim_key]:
                    ok = False
                    break
                working[eid][val_key] -= amt
            elif kind == "transfer":
                src, dst, amt = op.get("src"), op.get("dst"), op.get("amount")
                if src not in working or dst not in working or type(amt) is not int or amt < 0:
                    ok = False
                    break
                if src == dst and not allow_self_transfer:
                    ok = False
                    break
                if src != dst:
                    if working[src][val_key] - amt < -working[src][lim_key]:
                        ok = False
                        break
                    working[src][val_key] -= amt
                    working[dst][val_key] += amt
            elif kind == "tag":
                eid, tg = op.get("id"), op.get("tag")
                if eid not in working:
                    ok = False
                    break
                if tg not in working[eid]["tags"]:
                    working[eid]["tags"].append(tg)
            else:
                ok = False
                break

        if ok:
            state = working
            seen.add(bid)
            log.append((bid, "committed"))
        else:
            if idempotency_on_failed:
                seen.add(bid)
            log.append((bid, "rolled_back"))

    return state, log
"""

    ns: dict[str, Any] = {}
    exec(ref_code, ns)
    oracle = ns[fn_name]

    base_state = {
        "A": {val_key: 100, lim_key: 20, "tags": ["init"]},
        "B": {val_key: 50, lim_key: 0, "tags": []},
        "C": {val_key: 0, lim_key: 10, "tags": ["vip"]},
    }
    cases = [
        (base_state, [
            {"batch_id": "b1", "timestamp": 10, "priority": 1, "ops": [{"op": "tag", "id": "A", "tag": "temp"}, {"op": "debit", "id": "B", "amount": 60}]},
            {"batch_id": "b1", "timestamp": 20, "priority": 1, "ops": [{"op": "credit", "id": "B", "amount": 25}]},
        ]),
        (base_state, [
            {"batch_id": "t1", "timestamp": 5, "priority": 2, "ops": [{"op": "debit", "id": "A", "amount": 130}, {"op": "credit", "id": "A", "amount": 50}]},
            {"batch_id": "t2", "timestamp": 5, "priority": 5, "ops": [{"op": "credit", "id": "A", "amount": 40}]},
            {"batch_id": "t3", "timestamp": 5, "priority": 2, "ops": [{"op": "transfer", "src": "A", "dst": "B", "amount": 120}]},
        ]),
        (base_state, [
            {"batch_id": "s1", "timestamp": 1, "priority": 1, "ops": [{"op": "transfer", "src": "A", "dst": "A", "amount": 10}, {"op": "tag", "id": "A", "tag": "self"}]},
            {"batch_id": "s1", "timestamp": 2, "priority": 9, "ops": [{"op": "credit", "id": "C", "amount": 99}]},
            {"batch_id": "s2", "timestamp": 3, "priority": 1, "ops": []},
        ]),
        (base_state, [
            {"batch_id": "e1", "timestamp": 1, "priority": 1, "ops": [{"op": "debit", "id": "C", "amount": 10}, {"op": "tag", "id": "C", "tag": "at_floor"}]},
            {"batch_id": "e2", "timestamp": 2, "priority": 1, "ops": [{"op": "debit", "id": "C", "amount": 1}]},
            {"batch_id": "e3", "timestamp": 3, "priority": 1, "ops": [{"op": "credit", "id": "C", "amount": True}]},
        ]),
    ]
    for _ in range(2):
        st = {k: {val_key: rng.randint(0, 80), lim_key: rng.choice([0, 10, 25]), "tags": [f"t{rng.randint(0,2)}"]} for k in ("X", "Y", "Z")}
        batches = []
        for _i in range(6):
            bid = rng.choice(["r1", "r2", "r3", "r4", "r5"])
            ops = []
            for _j in range(rng.randint(1, 3)):
                kind = rng.choice(["credit", "debit", "transfer", "tag"])
                if kind in ("credit", "debit"):
                    ops.append({"op": kind, "id": rng.choice(["X", "Y", "Z"]), "amount": rng.randint(0, 70)})
                elif kind == "transfer":
                    ops.append({"op": "transfer", "src": rng.choice(["X", "Y", "Z"]), "dst": rng.choice(["X", "Y", "Z"]), "amount": rng.randint(0, 70)})
                else:
                    ops.append({"op": "tag", "id": rng.choice(["X", "Y", "Z"]), "tag": f"g{rng.randint(0,2)}"})
            batches.append({"batch_id": bid, "timestamp": rng.choice([1, 2, 2, 3]), "priority": rng.choice([1, 2, 3]), "ops": ops})
        cases.append((st, batches))

    assertions = ["import copy\n"]
    for idx, (st, bts) in enumerate(cases):
        exp = oracle(st, bts)
        assertions.append(
            f"def test_case_{idx}():\n"
            f"    st = {st!r}\n"
            f"    bts = {bts!r}\n"
            "    st_orig, bts_orig = copy.deepcopy(st), copy.deepcopy(bts)\n"
            f"    got = {fn_name}(st, bts)\n"
            f"    assert got == {exp!r}\n"
            "    assert st == st_orig and bts == bts_orig, 'Nested inputs were mutated!'\n"
        )

    test_code = f"from solution import {fn_name}\n" + "\n".join(assertions)
    return CodingTask(task_id=task_id, mechanism="state_mutation", function_name=fn_name, prompt=prompt, test_code=test_code, reference_code=ref_code)


# =============================================================================
# Mechanism C: numeric_precision
# =============================================================================

def _make_numeric_task(task_id: str, rng: random.Random) -> CodingTask:
    domains = [
        ("allocate_invoice_cents", "total_cents", "participants", "invoice cent allocation"),
        ("distribute_budget_units", "total_units", "departments", "budget unit distribution"),
        ("split_settlement_cents", "total_cents", "merchants", "settlement cent split"),
        ("assign_reward_points", "total_points", "contributors", "reward point assignment"),
    ]
    fn_name, tot_arg, items_arg, desc = rng.choice(domains)
    tie_key_desc = rng.choice([False, True])
    zero_weight_fallback = rng.choice(["equal", "zero"])

    tie_desc = (
        "break ties by `id` in **descending** lexicographical order"
        if tie_key_desc
        else "break ties by `id` in **ascending** lexicographical order"
    )
    zw_desc = (
        "If all active (uncapped) items have `weight == 0`, treat them as having equal weight `1`."
        if zero_weight_fallback == "equal"
        else "If all active (uncapped) items have `weight == 0`, return `None` (cannot allocate remaining > 0)."
    )

    prompt = (
        f"Implement `{fn_name}({tot_arg}, {items_arg})` for exact {desc} using iterative capped water-filling and Largest-Remainder (Hamilton) integer rounding.\n\n"
        "### Inputs\n"
        f"- `{tot_arg}`: integer (positive, `0`, or **negative** for refunds/clawbacks).\n"
        f"- `{items_arg}`: list of dicts with `id` (unique str), `weight` (non-negative int or exact decimal string), and `cap` (non-negative int or `None`; bounds `abs(alloc) <= cap`).\n\n"
        "### Exact Algorithm (CRITICAL — use exact `Fraction` or `Decimal`, NO floats!)\n"
        f"1. If `{items_arg}` is empty: return `{{}}` if `{tot_arg} == 0`, else `None`.\n"
        f"2. Let `sign = 1 if {tot_arg} >= 0 else -1` and `target = abs({tot_arg})`. If `target == 0`, return `{{id: 0}}` for all items.\n"
        "3. If every item has a finite `cap` and `sum(cap) < target`, return `None`.\n"
        "4. **Iterative Water-Filling** on `active` items with `rem = Fraction(target)`:\n"
        f"   - Compute `w_sum = sum(Fraction(str(weight)))`. {zw_desc}\n"
        "   - Compute exact `share[id] = rem * (w_i / w_sum)`.\n"
        "   - Fix ALL active items with `cap is not None and share[id] >= cap` at `cap`, subtract their caps from `rem`, remove them from `active`, and repeat (stopping if `rem == 0`, setting remaining active to `0`).\n"
        "5. **Hamilton Rounding** on remaining `active` items:\n"
        "   - `base[id] = int(share[id])`, `frac[id] = share[id] - base[id]`, `leftover = int(rem) - sum(base.values())`.\n"
        f"   - Sort `active` by `frac[id]` descending; {tie_desc}. Add `+1` to the first `leftover` items.\n"
        f"6. Multiply every allocation by `sign` and return `dict[str, int]`. Conservation `sum(result.values()) == {tot_arg}` must hold.\n"
    )

    ref_code = f"""from fractions import Fraction

def {fn_name}({tot_arg}, {items_arg}):
    tie_key_desc = {tie_key_desc!r}
    zero_weight_fallback = {zero_weight_fallback!r}

    if not {items_arg}:
        return {{}} if {tot_arg} == 0 else None

    sign = 1 if {tot_arg} >= 0 else -1
    target = abs(int({tot_arg}))

    if target == 0:
        return {{it["id"]: 0 for it in {items_arg}}}

    if all(it.get("cap") is not None for it in {items_arg}):
        if sum(int(it["cap"]) for it in {items_arg}) < target:
            return None

    fixed = {{}}
    active = list({items_arg})
    rem = Fraction(target)

    while active and rem > 0:
        weights = {{it["id"]: Fraction(str(it["weight"])) for it in active}}
        w_sum = sum(weights.values(), Fraction(0))
        if w_sum == 0:
            if zero_weight_fallback == "equal":
                weights = {{it["id"]: Fraction(1) for it in active}}
                w_sum = Fraction(len(active))
            else:
                return None

        shares = {{it["id"]: rem * weights[it["id"]] / w_sum for it in active}}
        capped_now = [it for it in active if it.get("cap") is not None and shares[it["id"]] >= Fraction(int(it["cap"]))]
        if capped_now:
            for it in capped_now:
                c = int(it["cap"])
                fixed[it["id"]] = c
                rem -= Fraction(c)
            capped_ids = {{it["id"] for it in capped_now}}
            active = [it for it in active if it["id"] not in capped_ids]
        else:
            break

    alloc = dict(fixed)
    if rem == 0:
        for it in active:
            alloc[it["id"]] = 0
    else:
        weights = {{it["id"]: Fraction(str(it["weight"])) for it in active}}
        w_sum = sum(weights.values(), Fraction(0))
        if w_sum == 0:
            weights = {{it["id"]: Fraction(1) for it in active}}
            w_sum = Fraction(len(active))
        shares = {{it["id"]: rem * weights[it["id"]] / w_sum for it in active}}
        base = {{eid: int(sh) for eid, sh in shares.items()}}
        frac = {{eid: sh - base[eid] for eid, sh in shares.items()}}
        leftover = int(rem) - sum(base.values())
        ids = [it["id"] for it in active]
        if tie_key_desc:
            ids.sort(reverse=True)
            ids.sort(key=lambda k: frac[k], reverse=True)
        else:
            ids.sort()
            ids.sort(key=lambda k: frac[k], reverse=True)
        for k in ids[:leftover]:
            base[k] += 1
        alloc.update(base)

    return {{it["id"]: sign * alloc[it["id"]] for it in {items_arg}}}
"""

    ns: dict[str, Any] = {}
    exec(ref_code, ns)
    oracle = ns[fn_name]

    cases = [
        (100, [{"id": "a", "weight": "1", "cap": None}, {"id": "b", "weight": "1", "cap": None}, {"id": "c", "weight": "1", "cap": None}]),
        (-100, [{"id": "a", "weight": "1", "cap": None}, {"id": "b", "weight": "1", "cap": None}, {"id": "c", "weight": "1", "cap": None}]),
        (100, [{"id": "p1", "weight": "0.5", "cap": 30}, {"id": "p2", "weight": "0.3", "cap": 40}, {"id": "p3", "weight": "0.2", "cap": None}]),
        (-101, [{"id": "m1", "weight": "0.1", "cap": 15}, {"id": "m2", "weight": "0.2", "cap": 20}, {"id": "m3", "weight": "0.7", "cap": None}]),
        (10, [{"id": "z1", "weight": 0, "cap": None}, {"id": "z2", "weight": 0, "cap": None}, {"id": "z3", "weight": 0, "cap": None}]),
        (50, [{"id": "k1", "weight": 1, "cap": 20}, {"id": "k2", "weight": 1, "cap": 20}]),
        (0, []),
        (5, []),
        (0, [{"id": "q1", "weight": 0, "cap": 0}]),
        (10, [{"id": "f1", "weight": "0.1", "cap": None}, {"id": "f2", "weight": "0.2", "cap": None}, {"id": "f3", "weight": "0.3", "cap": None}]),
    ]
    for _ in range(2):
        tot = rng.choice([-1, 1]) * rng.randint(15, 250)
        its = [{"id": f"e{idx}", "weight": str(rng.choice(["0", "0.1", "0.25", "0.3", "1", "2.5"])), "cap": rng.choice([None, rng.randint(5, 60)])} for idx in range(4)]
        cases.append((tot, its))

    assertions = []
    for idx, (tot, its) in enumerate(cases):
        exp = oracle(tot, its)
        assertions.append(
            f"def test_case_{idx}():\n"
            f"    got = {fn_name}({tot!r}, {its!r})\n"
            f"    assert got == {exp!r}\n"
        )

    test_code = f"from solution import {fn_name}\n\n" + "\n".join(assertions)
    return CodingTask(task_id=task_id, mechanism="numeric_precision", function_name=fn_name, prompt=prompt, test_code=test_code, reference_code=ref_code)


# =============================================================================
# Mechanism D: parser_escape
# =============================================================================

def _make_parser_task(task_id: str, rng: random.Random) -> CodingTask:
    domains = [
        ("parse_and_expand_record", "line", "env"),
        ("decode_dsl_fields", "raw", "vars_map"),
        ("parse_config_tokens", "text", "context"),
        ("extract_log_fields", "record", "bindings"),
    ]
    fn_name, text_arg, env_arg = rng.choice(domains)
    delim = rng.choice([",", ";", "|"])
    quote = rng.choice(['"', "'"])
    keep_unknown_escape = rng.choice([True, False])
    missing_var_mode = rng.choice(["keep", "empty"])

    unk_esc_desc = (
        f"Any other escape `\\X` (where `X` is not `\\`, `{quote}`, `{delim}`, or `$`) preserves BOTH characters literally as `\\X`."
        if keep_unknown_escape
        else f"Any other escape `\\X` (where `X` is not `\\`, `{quote}`, `{delim}`, or `$`) drops the backslash and emits literal `X`."
    )
    missing_desc = (
        f"If `name` is not in `{env_arg}`, keep literal `${{{{name}}}}` unchanged."
        if missing_var_mode == "keep"
        else f"If `name` is not in `{env_arg}`, replace `${{{{name}}}}` with empty string `\'\'`."
    )

    prompt = (
        f"Implement `{fn_name}({text_arg}, {env_arg})` to parse a delimited record with backslash escaping and single-pass variable expansion.\n\n"
        "### Inputs\n"
        f"- `{text_arg}`: str (single record line).\n"
        f"- `{env_arg}`: `dict[str, str]` mapping variable names to string values.\n\n"
        "### Exact Parsing & Expansion Rules (CRITICAL)\n"
        f"1. **Empty input**: If `{text_arg} == \"\"`, return `[]` (NOT `[\"\"]`).\n"
        f"2. **Delimiter**: Split on unescaped, unquoted `{delim!r}`. Trailing delimiter produces an empty final field (e.g. `\"{delim}\"` -> `[\"\", \"\"]`).\n"
        f"3. **Quoting (`{quote}`)**: Toggles quoted mode; quote chars are omitted unless escaped. Inside quotes, `{delim!r}` is literal. Unclosed quote at EOF raises `ValueError`.\n"
        "4. **Backslash Escaping (`\\`)** (inside and outside quotes):\n"
        f"   - `\\\\` -> literal `\\` (so `\\\\{quote}` inside quotes is literal `\\` followed by CLOSING quote!).\n"
        f"   - `\\{quote}` -> literal `{quote}`; `\\{delim}` -> literal `{delim}`; `\\$` -> literal `$` (prevents expansion).\n"
        f"   - {unk_esc_desc}\n"
        "   - Lone trailing `\\` at EOF raises `ValueError`.\n"
        "5. **Single-Pass Variable Expansion (`${name}`)**:\n"
        "   - Expands `${name}` (where `name` matches `[A-Za-z_][A-Za-z0-9_]*`) both inside and outside quotes unless `$` was escaped.\n"
        "   - **Strictly single-pass**: expanded text is inserted literally and MUST NOT be re-parsed for delimiters, quotes, escapes, or further `${...}`.\n"
        f"   - {missing_desc}\n"
        "   - Malformed `${...` (unclosed or invalid name like `${}` or `${123}`) is kept literally.\n\n"
        "### Return Value\nReturn `list[str]`.\n"
    )

    ref_code = f"""import re

def {fn_name}({text_arg}, {env_arg}):
    delim = {delim!r}
    quote = {quote!r}
    keep_unknown_escape = {keep_unknown_escape!r}
    missing_var_mode = {missing_var_mode!r}

    if {text_arg} == "":
        return []

    fields = []
    buf = []
    in_quote = False
    i = 0
    n = len({text_arg})
    s = {text_arg}
    var_re = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

    while i < n:
        ch = s[i]
        if ch == chr(92):
            if i + 1 >= n:
                raise ValueError("Trailing backslash")
            nxt = s[i + 1]
            if nxt in (chr(92), quote, delim, "$"):
                buf.append(nxt)
            else:
                if keep_unknown_escape:
                    buf.append(chr(92))
                buf.append(nxt)
            i += 2
        elif ch == quote:
            in_quote = not in_quote
            i += 1
        elif ch == delim and not in_quote:
            fields.append("".join(buf))
            buf = []
            i += 1
        elif ch == "$" and i + 1 < n and s[i + 1] == "{{":
            close = s.find("}}", i + 2)
            if close != -1:
                vname = s[i + 2 : close]
                if var_re.match(vname):
                    if vname in {env_arg}:
                        buf.append(str({env_arg}[vname]))
                    elif missing_var_mode == "keep":
                        buf.append(s[i : close + 1])
                    i = close + 1
                    continue
            buf.append(ch)
            i += 1
        else:
            buf.append(ch)
            i += 1

    if in_quote:
        raise ValueError("Unclosed quote")
    fields.append("".join(buf))
    return fields
"""

    ns: dict[str, Any] = {}
    exec(ref_code, ns)
    oracle = ns[fn_name]

    env = {
        "user": "alice",
        "evil": f"x{delim}y{quote}${{user}}",
        "path": "C:\\dir",
        "empty": "",
    }
    q, d = quote, delim
    good_cases = [
        ("", env),
        (d, env),
        (f"a{d}", env),
        (f"{q}hello\\\\{q}{d}world", env),
        (f"{q}a\\{q}b{d}c{q}{d}x\\{d}y", env),
        (f"${{evil}}{d}{q}${{user}}\\${{user}}{q}{d}${{missing}}", env),
        (f"pre{q}mid{d}dle{q}post{d}\\n\\z{d}${{}}{d}${{123}}{d}${{unclosed", env),
        (f"{q}{q}{d}${{empty}}{d}{q}\\\\${{path}}{q}", env),
    ]
    bad_cases = [
        (f"{q}unclosed", env),
        ("abc\\", env),
        (f"{q}still_open\\{q}", env),
    ]

    assertions = ["import pytest\n"]
    for idx, (txt, ev) in enumerate(good_cases):
        exp = oracle(txt, ev)
        assertions.append(
            f"def test_good_{idx}():\n"
            f"    got = {fn_name}({txt!r}, {ev!r})\n"
            f"    assert got == {exp!r}\n"
        )
    for idx, (txt, ev) in enumerate(bad_cases):
        assertions.append(
            f"def test_bad_{idx}():\n"
            "    with pytest.raises(ValueError):\n"
            f"        {fn_name}({txt!r}, {ev!r})\n"
        )

    test_code = f"from solution import {fn_name}\n" + "\n".join(assertions)
    return CodingTask(task_id=task_id, mechanism="parser_escape", function_name=fn_name, prompt=prompt, test_code=test_code, reference_code=ref_code)


_GENERATORS = {
    "interval_boundary": _make_interval_task,
    "state_mutation": _make_state_task,
    "numeric_precision": _make_numeric_task,
    "parser_escape": _make_parser_task,
}


def generate_task(mechanism: str, task_id: str, seed: int) -> CodingTask:
    rng = random.Random(seed)
    return _GENERATORS[mechanism](task_id, rng)


def build_frozen_holdout(n_per_mechanism: int = 5, base_seed: int = 90000) -> list[CodingTask]:
    """Build a fixed, frozen holdout set balanced across all 4 error mechanisms."""
    tasks: list[CodingTask] = []
    idx = 0
    for mech in MECHANISMS:
        for k in range(n_per_mechanism):
            tid = f"holdout_{mech[:4]}_{k}"
            tasks.append(generate_task(mech, tid, base_seed + idx * 137))
            idx += 1
    return tasks


def build_dev_stream(
    p_target: float,
    target_mechanism: str,
    n_rounds: int = 4,
    batch_size: int = 4,
    stream_seed: int = 1000,
) -> list[list[CodingTask]]:
    """Build an n_rounds dev stream where target_mechanism recurs at frequency p_target."""
    rng = random.Random(stream_seed)
    others = [m for m in MECHANISMS if m != target_mechanism]
    rounds: list[list[CodingTask]] = []
    counter = 0
    for r in range(n_rounds):
        batch: list[CodingTask] = []
        for b in range(batch_size):
            if rng.random() < p_target:
                mech = target_mechanism
            else:
                mech = rng.choice(others)
            tid = f"dev_s{stream_seed}_r{r+1}_b{b}_{mech[:4]}"
            batch.append(generate_task(mech, tid, stream_seed * 100 + counter * 31 + 7))
            counter += 1
        rounds.append(batch)
    return rounds
