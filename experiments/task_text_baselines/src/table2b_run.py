"""Run the fixed five-budget DeepSeek comparison and keep a resumable cost ledger."""

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import random
import sqlite3
import time
import urllib.error
import urllib.request

from grounded_llm.core.files import atomic_json, file_sha256
from .run import call
from .table2b import ACTION_LIMIT, BUDGETS, TASKS, judge, prepare, select_proportional_subset


BEIJING = timezone(timedelta(hours=8))
NANO = 1_000_000_000
INPUT_MARGIN = 256
OUTPUT_MARGIN = 1024
REJECTED = {401, 402, 403, 429}
FATAL = {400, 401, 403, 404}


class OffPeakClosed(OSError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@contextmanager
def exclusive_run(path):
    with path.open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def json_file(path):
    return json.loads(path.read_bytes())


def freeze(args):
    body = json_file(args.config)
    if body["api"]["base_url"] != "https://api.deepseek.com":
        raise ValueError("Expected the authorized official DeepSeek endpoint")
    if body["action_limit"] != ACTION_LIMIT or tuple(body["output_budgets"]) != BUDGETS:
        raise ValueError("Scoring cap or requested output budgets changed")
    cases = prepare(args.source, args.preview)
    if "questions_per_task" in body:
        cases = select_proportional_subset(cases, args.source, body["questions_per_task"], body["subset_seed"])
    return dict(config=body, frozen_source_sha256=file_sha256(args.source),
                approved_preview_sha256=file_sha256(args.preview),
                source_commit=args.commit, cases=cases)


def peak_free(now, config):
    remaining = config["peak_guard_seconds"]
    if now.weekday() >= 5:
        return True
    current = now.hour * 3600 + now.minute * 60 + now.second
    for start, end in config["peak_beijing_weekday_hours"]:
        if start * 3600 - remaining <= current < end * 3600:
            return False
    return True


def before_send(config):
    if not peak_free(datetime.now(BEIJING), config):
        raise OffPeakClosed("Waiting for the next off-peak window")


def balance(base_url, key):
    request = urllib.request.Request(base_url + "/user/balance",
                                     headers={"Authorization": "Bearer " + key})
    with urllib.request.build_opener(NoRedirect).open(request, timeout=12) as response:
        data = json.load(response)
    return {row["currency"]: int(Decimal(row["total_balance"]) * NANO)
            for row in data["balance_infos"]}


def rates(config, currency):
    raw = config[f"off_peak_{currency.lower()}_per_million"]
    return tuple(int(Decimal(str(raw[key])) * 1000) for key in ("uncached_input", "cached_input", "output"))


def cost(rate, input_tokens, cached_tokens, output_tokens):
    uncached, cached, output = rate
    return (input_tokens - cached_tokens) * uncached + cached_tokens * cached + output_tokens * output


def reported_usage(record):
    usage = record.get("usage") or {}
    inp, out = usage.get("input_tokens"), usage.get("output_tokens")
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
    if all(type(x) is int and x >= 0 for x in (inp, out, cached)) and cached <= inp:
        return inp, cached, out
    return None


def cost_bound(rate, case, cap):
    return cost(rate, len(case["prompt"].encode("utf-8")) + INPUT_MARGIN, 0, cap + OUTPUT_MARGIN)


def check_response(record, api):
    if record.get("service_error"):
        return
    echoed = record.get("response") or {}
    reason = (record.get("returned_reasoning") or {}).get("effort")
    if (record.get("returned_model"), reason, echoed.get("max_output_tokens")) != (
        api["model"], api["reasoning_effort"], api["max_output_tokens"]
    ):
        record["service_error"] = "unexpected_response_contract"
    elif reported_usage(record) is None:
        record["service_error"] = "missing_usage"


def assess(case, cap, attempt, config, key):
    api = dict(config["api"], max_output_tokens=cap, scoring_output_limit=cap)
    record = call(case, api, key, attempt, judge_answer=judge, before_send=lambda: before_send(config))
    check_response(record, api)
    return record


def connect(path):
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("""CREATE TABLE IF NOT EXISTS attempts (
        cap INTEGER NOT NULL, case_id TEXT NOT NULL, attempt INTEGER NOT NULL,
        usd INTEGER NOT NULL, cny INTEGER NOT NULL,
        status TEXT NOT NULL, record TEXT, PRIMARY KEY(cap, case_id, attempt)
    )""")
    return db


def pending_cases(config, cases, existing, stage_budgets):
    queue = deque()
    for cap in stage_budgets:
        order = list(cases)
        random.Random(config["seed"]).shuffle(order)
        for case in order:
            previous = existing.get((cap, case["id"]))
            if previous is None or (previous[1] != "valid" and previous[0] < config["max_attempts_per_case"]):
                queue.append((cap, case))
    return queue


def summarize(cases, valid):
    task_by_id = {case["id"]: case["task"] for case in cases}
    counts = Counter(task_by_id.values())
    result = {}
    for cap in BUDGETS:
        group = {t: {"planned": counts[t], "valid": 0, "solved": 0, "output_tokens": 0,
                     "reasoning_tokens": 0, "truncated": 0, "over_budget": 0} for t in TASKS if counts[t]}
        for case_id, output, reasoning, passed, truncated, exceeded in valid[cap]:
            row = group[task_by_id[case_id]]
            row["valid"] += 1
            row["solved"] += passed
            row["output_tokens"] += output
            row["reasoning_tokens"] += reasoning
            row["truncated"] += truncated
            row["over_budget"] += exceeded
        result[cap] = group
    return result


def result_fields(record):
    response = record.get("response") or {}
    usage = record["usage"]
    return (record["case_id"], usage["output_tokens"],
            (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0,
            bool(record["verdict"]["contract_pass"]),
            (response.get("incomplete_details") or {}).get("reason") == "max_output_tokens",
            bool(record.get("exceeds_requested_budget")))


def run(out, suite, credential, through_budget=BUDGETS[-1]):
    config = suite["config"]
    key_config = json_file(credential)
    if key_config["url"].rstrip("/") != config["api"]["base_url"]:
        raise ValueError("Credential belongs to another endpoint")
    with closing(connect(out / "answers.sqlite3")) as db:
        run_ledger(out, suite, key_config["key"], db, through_budget)


def run_ledger(out, suite, key, db, through_budget):
    cases, config = suite["cases"], suite["config"]
    selected_ids = {case["id"] for case in cases}
    usd_rate, cny_rate = rates(config, "USD"), rates(config, "CNY")
    usd_limit = config["usd_limit"] * NANO
    allowed_budgets = tuple(config.get("dispatch_budgets", BUDGETS))
    if allowed_budgets != tuple(cap for cap in BUDGETS if cap in allowed_budgets):
        raise ValueError("Invalid dispatch budget list")
    stage_budgets = tuple(cap for cap in allowed_budgets if cap <= through_budget)
    if not stage_budgets:
        raise ValueError("No authorized budgets within the dispatch ceiling")
    first_budget = stage_budgets[0]
    with db:
        db.execute("UPDATE attempts SET status='interrupted' WHERE status='reserved'")
    previous = {}
    results = {cap: [] for cap in BUDGETS}
    for cap, case_id, attempt, state, record in db.execute(
        "SELECT cap, case_id, attempt, status, record FROM attempts ORDER BY attempt"
    ):
        previous[cap, case_id] = (attempt, state)
        if state == "valid" and case_id in selected_ids:
            results[cap].append(result_fields(json.loads(record)))
    queue = pending_cases(config, cases, previous, stage_budgets)
    usd, cny = db.execute("SELECT coalesce(sum(usd),0),coalesce(sum(cny),0) FROM attempts").fetchone()
    settled = usd
    actual_usage_usd = sum(
        cost(usd_rate, *info) for (payload,) in db.execute("SELECT record FROM attempts WHERE record IS NOT NULL")
        if (info := reported_usage(json.loads(payload))) is not None
    )
    funds, checked_at = {}, 0
    basis_usd, basis_cny = usd, cny
    active = {}
    attempts_count = db.execute("SELECT count(*) FROM attempts").fetchone()[0]
    status, fatal = "starting", None
    request_cooldown = 0

    def progress():
        task_summary = summarize(cases, results)
        complete = sum(len(rows) for rows in results.values())
        atomic_json(out / "progress.json", {
            "status": status, "error": fatal, "updated_at_beijing": datetime.now(BEIJING).isoformat(),
            "complete": complete, "planned": len(cases) * len(allowed_budgets),
            "dispatch_ceiling": through_budget, "dispatch_budgets": stage_budgets,
            "requests_recorded": attempts_count, "inflight": len(active),
            "usd_accounted": round(settled / NANO, 6), "usd_reserved_or_accounted": round(usd / NANO, 6),
            "usd_reconstructed_from_usage": round(actual_usage_usd / NANO, 6),
            "currency_balance_at_last_check": {k: v / NANO for k, v in funds.items()},
            "fixed_source_sha256": suite["frozen_source_sha256"], "summary": task_summary,
        })

    progress()
    with ThreadPoolExecutor(max_workers=config["api"]["concurrency"]) as pool:
        while queue or active:
            if (out / "stop_requested").exists():
                status = "stopped_by_operator"
            elif fatal:
                status = "api_blocked"
            elif not peak_free(datetime.now(BEIJING), config):
                status = "waiting_off_peak"
            else:
                status = "running"
            while queue and status == "running" and time.monotonic() >= request_cooldown:
                canary = min(8, len(cases))
                stage_count = canary if len(results[first_budget]) < canary else config["api"]["concurrency"]
                if len(active) >= stage_count:
                    break
                if time.monotonic() - checked_at > 60:
                    try:
                        funds = balance(config["api"]["base_url"], key)
                    except urllib.error.HTTPError as exc:
                        if exc.code in FATAL:
                            fatal = f"balance_http_{exc.code}"
                            status = "api_blocked"
                            break
                        status = "waiting_balance_endpoint"
                        request_cooldown = time.monotonic() + 30
                        break
                    except (OSError, ValueError):
                        status = "waiting_balance_endpoint"
                        request_cooldown = time.monotonic() + 30
                        break
                    basis_usd = usd - sum(item[3] for item in active.values())
                    basis_cny = cny - sum(item[4] for item in active.values())
                    checked_at = time.monotonic()
                cap, case = queue[0]
                reserve_usd, reserve_cny = cost_bound(usd_rate, case, cap), cost_bound(cny_rate, case, cap)
                if usd + reserve_usd > usd_limit:
                    status = "waiting_usd_budget"
                    break
                room_usd = funds.get("USD", 0) - (usd - basis_usd)
                room_cny = funds.get("CNY", 0) - (cny - basis_cny)
                if room_usd < reserve_usd and room_cny < reserve_cny:
                    status = "waiting_account_balance"
                    break
                queue.popleft()
                attempt = previous.get((cap, case["id"]), (0, ""))[0] + 1
                with db:
                    db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,'reserved',NULL)",
                               (cap, case["id"], attempt, reserve_usd, reserve_cny))
                usd += reserve_usd
                cny += reserve_cny
                attempts_count += 1
                future = pool.submit(assess, case, cap, attempt, config, key)
                active[future] = cap, case, attempt, reserve_usd, reserve_cny
            progress()
            if not active:
                if status in ("stopped_by_operator", "api_blocked", "waiting_usd_budget"):
                    break
                time.sleep(30)
                continue
            completed, _ = wait(active, timeout=10, return_when=FIRST_COMPLETED)
            for future in completed:
                cap, case, attempt, reserve_usd, reserve_cny = active.pop(future)
                record = future.result()
                error = record.get("service_error")
                usage = reported_usage(record)
                charged_usd, charged_cny = reserve_usd, reserve_cny
                if usage is not None:
                    charged_usd, charged_cny = cost(usd_rate, *usage), cost(cny_rate, *usage)
                    actual_usage_usd += charged_usd
                    if charged_usd > reserve_usd:
                        fatal = "usage_exceeded_cost_reservation"
                elif record.get("http_status") in REJECTED or error == "OffPeakClosed":
                    charged_usd = charged_cny = 0
                if record.get("http_status") in FATAL or error == "unexpected_response_contract":
                    fatal = f'{error} (HTTP {record.get("http_status")})'
                if record.get("http_status") in (402, 429):
                    request_cooldown = time.monotonic() + 60
                    checked_at = 0
                state = "service_error" if error else "valid"
                with db:
                    db.execute("UPDATE attempts SET status=?,usd=?,cny=?,record=? WHERE cap=? AND case_id=? AND attempt=?",
                               (state, charged_usd, charged_cny, json.dumps(record, ensure_ascii=False),
                                cap, case["id"], attempt))
                usd += charged_usd - reserve_usd
                cny += charged_cny - reserve_cny
                settled += charged_usd
                previous[cap, case["id"]] = attempt, state
                if state == "valid":
                    results[cap].append(result_fields(record))
                elif attempt < config["max_attempts_per_case"]:
                    queue.append((cap, case))
    if not queue and not active:
        if all(len(results[b]) == len(cases) for b in BUDGETS):
            status = "completed"
        elif all(len(results[b]) == len(cases) for b in stage_budgets):
            status = "stage_completed"
        else:
            status = "incomplete_service_errors"
    progress()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--commit")
    parser.add_argument("--credential", type=Path)
    parser.add_argument("--through-budget", type=int, choices=BUDGETS, default=BUDGETS[-1])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare":
        suite_path = args.out / "suite.json"
        if suite_path.exists():
            raise ValueError("Use a new output directory to freeze another suite")
        atomic_json(suite_path, freeze(args))
    else:
        with exclusive_run(args.out / "run.lock"):
            run(args.out, json_file(args.out / "suite.json"), args.credential, args.through_budget)


if __name__ == "__main__":
    main()
