#!/usr/bin/env python3
"""AA-LCR v1.1 评测：生成 → 判分 → 汇总 / 配对对比。

四个子命令：
  run      调 sglang 的 /v1/chat/completions（对话模板 + 思考模式）生成答案，每题采样 k 次
  judge    用 README v1.1 的判分提示词（system + user）做 LLM 等价判断
  report   汇总一个或多个判分结果：平均正确率、各次运行的正确率、截断率、分类别正确率
  compare  两组判分结果按题配对：Δ = test − base，并用 bootstrap 给出 95% 置信区间

与官方 v1.1 对齐的地方：
  - prompt 模板与 README 一致，文档按 data_source_filenames 的顺序拼接
  - 判分只看最终答案（</think> 之后的正文），截断（finish_reason=length）、空答案、报错一律算错
  - 判分提示词使用 v1.1 的 system + user 版本，要求模型以 JSON 返回 verdict

典型流程：
  # 1) baseline 与离线方案分别起服务（两边只差 INDEXER_QK_CENTER_FILE），各跑一遍
  python run_aa_lcr_bench.py run --data  /home/user1/.cache/modelscope/datasets/evalscope--AA-LCR/snapshots/master    --repeats 4 --out fuck128k.jsonl
  python run_aa_lcr_bench.py run --data  /home/user1/.cache/modelscope/datasets/evalscope--AA-LCR/snapshots/master    --repeats 1 --out hf16.jsonl

  # 2) 判分（任意 OpenAI 兼容接口，密钥从环境变量读取）
  export JUDGE_API_KEY=...
  python run_aa_lcr_bench.py judge --results base.jsonl    --judge-base-url <url>/v1 --judge-model <judge>
  python run_aa_lcr_bench.py judge --results offline.jsonl --judge-base-url <url>/v1 --judge-model <judge>

  # 3) 汇总与配对对比
 
  python run_aa_lcr_bench.py compare --base offline1.judged.jsonl --test iceindexer.judged.jsonl

  噪声底线：baseline 再跑一遍（base2），用 compare --base base --test base2 看同配置的波动有多大。

说明：
  - run 支持断点续跑：输出文件里已经成功的 (qid, sample) 会被跳过，报错的记录会重跑。
  - 每题的 max_tokens = min(--max-new-tokens, --context-len − prompt_tokens − --margin)；
    剩余预算小于 --min-budget 的题直接记为 budget_exceeded，判分时算错（两组口径一致）。
  - 服务端建议：两组都加 --disable-radix-cache，--reasoning-parser 两组相同，
    并发数（--workers）两组相同。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import statistics
import sys
import threading
import time
import unicodedata
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

# --------------------------------------------------------------------------- 模板
PROMPT_TEMPLATE = """BEGIN INPUT DOCUMENTS

{documents_text}

END INPUT DOCUMENTS

Answer the following question using the input documents provided above.

START QUESTION

{question}

END QUESTION
"""

JUDGE_SYSTEM = """Decide whether the CANDIDATE ANSWER is correct or incorrect against the OFFICIAL ANSWER.
Note the following points when assessing correctness:

- Numbers should still match when they are the same value written differently, e.g., a
  percentage, a count of percentage points, and the equivalent decimal fraction are the same
  value: 0.675, "67.5%" and "67.5 percentage points" all match. So do different scales
  (thousand, million, bn) and different notations (thousands separators, currency symbols,
  LaTeX markup, and numbers written as words).
- Where the question asks for a particular format (e.g., a percentage, a number of decimal
  places, a unit, a rounding, or an ordering) the CANDIDATE ANSWER must meet it. If the
  question asks for no particular format, accept any equivalent form.
- In cases where the question asks for an ordered list, a title, honorific or article added
  to an entry in the CANDIDATE ANSWER can change where that entry sorts. Accept the ordering
  if it is correct either with those additions or without them.
- Grade the value the CANDIDATE ANSWER finally commits to, and it must commit to one. Values
  reached while working, and alternatives it considers and sets aside, do not count. If it
  offers several values without selecting one, it is incorrect even if one of them is right.
  Hedging is fine as long as one clearly definitive answer is given."""

JUDGE_USER = """Assess whether the following CANDIDATE ANSWER is CORRECT or INCORRECT.
For the CANDIDATE ANSWER to be correct, it must be consistent with the OFFICIAL ANSWER.

The question, for reference only: START QUESTION {question}

END QUESTION

The OFFICIAL ANSWER: {official_answer}

END OFFICIAL ANSWER

BEGIN CANDIDATE ANSWER TO ASSESS

{candidate_answer}

END CANDIDATE ANSWER TO ASSESS

Reply as JSON, with a verdict of CORRECT or INCORRECT."""


# --------------------------------------------------------------------------- 通用
def log(msg):
    print(msg, flush=True)


def qid_sort_key(qid):
    try:
        return (0, int(qid))
    except (TypeError, ValueError):
        return (1, str(qid))


def record_key(rec):
    return (str(rec["qid"]), int(rec["sample"]))


def load_latest(path):
    """读 jsonl，同一个 (qid, sample) 以最后一条为准。"""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # 中途被杀时最后一行可能不完整
            out[record_key(rec)] = rec
    return out


class JsonlWriter:
    def __init__(self, path):
        self._fh = open(path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, rec):
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self):
        self._fh.close()


def restore_newlines(text):
    """CSV 里的换行常是字面量 \\n，还原成真实换行。"""
    return (text or "").replace("\\n", "\n").replace("\\t", "\t")


# --------------------------------------------------------------------------- 数据
def normalize_name(name):
    """修复 zip 文件名编码：部分打包工具未设 UTF-8 标志，zipfile 会把 UTF-8 名按 cp437
    解码成 'ΓÇÖ' 之类的乱码；再统一 NFC，避免与 CSV 里的 NFD 写法（如 Başev）不一致。"""
    try:
        name = name.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return unicodedata.normalize("NFC", name)


class DocStore:
    """从 zip 或已解压目录里按 (category, set_id, filename) 取文档。"""

    def __init__(self, dataset_dir, docs_path=None):
        self._zip = None
        self._name_map = {}  # 规范化路径 -> zip 里的原始路径
        self._root = None
        candidates = (
            [docs_path]
            if docs_path
            else [
                os.path.join(dataset_dir, "extracted_text", "AA-LCR_extracted-text.zip"),
                os.path.join(dataset_dir, "AA-LCR_extracted-text.zip"),
                os.path.join(dataset_dir, "extracted_text"),
                os.path.join(dataset_dir, "lcr"),
            ]
        )
        for cand in candidates:
            if cand and os.path.isdir(cand):
                self._root = cand
                break
            if cand and cand.endswith(".zip") and os.path.exists(cand):
                self._zip = zipfile.ZipFile(cand)
                self._name_map = {normalize_name(n): n for n in self._zip.namelist()}
                break
        if self._zip is None and self._root is None:
            raise SystemExit(f"找不到文档包，请用 --docs 指定（试过: {candidates}）")
        self._cache = {}
        self._lock = threading.Lock()

    def _read(self, category, set_id, filename):
        key = (category, set_id, filename)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            text = None
            filename = unicodedata.normalize("NFC", filename)
            if self._zip is not None:
                for path in (
                    f"lcr/lcr/{category}/{set_id}/{filename}",
                    f"lcr/{category}/{set_id}/{filename}",
                    f"{category}/{set_id}/{filename}",
                ):
                    if path in self._name_map:
                        text = self._zip.read(self._name_map[path]).decode("utf-8", "replace")
                        break
                if text is None:
                    suffix = f"/{category}/{set_id}/{filename}"
                    for name in self._name_map:
                        if name.endswith(suffix):
                            text = self._zip.read(self._name_map[name]).decode("utf-8", "replace")
                            break
            else:
                for path in (
                    os.path.join(self._root, "lcr", "lcr", category, set_id, filename),
                    os.path.join(self._root, "lcr", category, set_id, filename),
                    os.path.join(self._root, category, set_id, filename),
                ):
                    if os.path.exists(path):
                        with open(path, encoding="utf-8", errors="replace") as f:
                            text = f.read()
                        break
            if text is None:
                raise KeyError(f"{category}/{set_id}/{filename}")
            self._cache[key] = text
            return text

    def read_set(self, row):
        category = row["document_category"].strip()
        set_id = row["document_set_id"].strip()
        filenames = [
            n.strip() for n in (row.get("data_source_filenames") or "").split(";") if n.strip()
        ]
        docs, missing = [], []
        for name in filenames:  # 顺序很重要：按 data_source_filenames 的顺序
            try:
                docs.append(self._read(category, set_id, name))
            except KeyError:
                missing.append(name)
        return docs, missing


def load_questions(dataset_dir):
    csv_path = os.path.join(dataset_dir, "AA-LCR_Dataset.csv")
    if not os.path.exists(csv_path):
        raise SystemExit(f"找不到 {csv_path}")
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    log(f"[data] {csv_path}: {len(rows)} 条问题")
    return rows


def build_prompt(docs, question):
    documents_text = "\n\n".join(
        f"BEGIN DOCUMENT {i + 1}:\n{doc}\nEND DOCUMENT {i + 1}" for i, doc in enumerate(docs)
    )
    return PROMPT_TEMPLATE.format(documents_text=documents_text, question=question)


# --------------------------------------------------------------------------- 分词
_TOKENIZER = None
_TOKENIZER_LOCK = threading.Lock()


def count_tokens(base_url, text, tokenizer_path=None):
    """优先用服务端 /tokenize（请求体 {"prompt": text}），失败再用本地分词器。返回 (n, 来源)。"""
    try:
        resp = requests.post(base_url.rstrip("/") + "/tokenize", json={"prompt": text}, timeout=600)
        if resp.ok:
            data = resp.json()
            for key in ("tokens", "input_ids", "token_ids"):
                if isinstance(data.get(key), list):
                    return len(data[key]), "server"
            if isinstance(data.get("count"), int):
                return data["count"], "server"
    except Exception:
        pass
    if tokenizer_path:
        global _TOKENIZER
        with _TOKENIZER_LOCK:
            if _TOKENIZER is None:
                from transformers import AutoTokenizer

                _TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        return len(_TOKENIZER.encode(text, add_special_tokens=True)), "local"
    return None, None


# --------------------------------------------------------------------------- 服务端
def health(base_url):
    for path in ("/health", "/health_generate", "/v1/models"):
        try:
            if requests.get(base_url.rstrip("/") + path, timeout=10).ok:
                return True
        except Exception:
            continue
    return False


def detect_model(base_url):
    try:
        resp = requests.get(base_url.rstrip("/") + "/v1/models", timeout=10)
        data = resp.json().get("data") or []
        if data:
            return data[0].get("id")
    except Exception:
        pass
    return "default"


def server_info(base_url):
    for path in ("/get_server_info", "/server_info"):
        try:
            resp = requests.get(base_url.rstrip("/") + path, timeout=10)
            if resp.ok:
                return resp.json()
        except Exception:
            continue
    return None


def split_answer(message):
    """返回 (reasoning, final)。有 reasoning parser 时直接取字段，否则按 </think> 切。"""
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content")
    if reasoning is None and "</think>" in content:
        reasoning, content = content.split("</think>", 1)
        reasoning = reasoning.replace("<think>", "", 1)
    return (reasoning or "").strip(), content.strip()


def chat_once(args, prompt, max_tokens):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": max_tokens,
    }
    if args.thinking is not None:
        body["chat_template_kwargs"] = {"thinking": bool(args.thinking)}
    url = args.base_url.rstrip("/") + "/v1/chat/completions"

    last_exc = None
    for attempt in range(args.retries + 1):
        t0 = time.time()
        try:
            resp = requests.post(url, json=body, timeout=args.timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            time.sleep(min(60, 5 * (attempt + 1)))
            continue
        elapsed = time.time() - t0
        if resp.status_code >= 500:
            last_exc = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            time.sleep(min(60, 5 * (attempt + 1)))
            continue
        if not resp.ok:  # 4xx（例如超出上下文）不重试
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:1000]}")
        return elapsed, resp.json()
    raise RuntimeError(f"请求失败（已重试 {args.retries} 次）: {last_exc!r}")


# --------------------------------------------------------------------------- run
def prepare_rows(args, rows, store):
    """预先拼 prompt、数 token；缺文档时直接报错退出（避免悄悄改变题目）。"""
    prepared = []
    missing_all = []
    for row in rows:
        docs, missing = store.read_set(row)
        if missing:
            missing_all.append((row.get("question_id"), missing))
            continue
        prompt = build_prompt(docs, row["question"])
        prepared.append((row, prompt))
    if missing_all and not args.allow_missing:
        for qid, names in missing_all[:10]:
            log(f"[error] qid={qid} 缺文档: {names}")
        raise SystemExit(f"{len(missing_all)} 道题缺文档；确认文档包路径，或加 --allow-missing 跳过这些题")

    log(f"[tok] 统计 {len(prepared)} 道题的 prompt token 数 ...")
    counts = {}

    def _count(item):
        row, prompt = item
        n, src = count_tokens(args.base_url, prompt, args.tokenizer_path)
        if n is None:
            n = int(row.get("input_tokens") or 0)
            src = "official_cl100k"
        return str(row["question_id"]).strip(), n, src

    with ThreadPoolExecutor(max_workers=max(1, min(8, args.workers * 2))) as pool:
        for qid, n, src in pool.map(_count, prepared):
            counts[qid] = (n, src)
    srcs = {src for _, src in counts.values()}
    if "official_cl100k" in srcs:
        log("[warn] /tokenize 不可用且未给 --tokenizer-path，用官方 cl100k token 数估算预算（会有偏差）")
    return prepared, counts


def run_task(args, row, prompt, sample, prompt_tokens, writer, progress):
    qid = str(row["question_id"]).strip()
    rec = {
        "qid": qid,
        "sample": sample,
        "category": row.get("document_category", "").strip(),
        "set": f"{row['document_category'].strip()}/{row['document_set_id'].strip()}",
        "question": row["question"],
        "answer_ref": restore_newlines(row.get("answer", "")),
        "official_tokens": row.get("input_tokens"),
        "prompt_tokens_est": prompt_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "thinking": args.thinking,
    }
    budget = args.context_len - prompt_tokens - args.margin
    if args.max_new_tokens:
        budget = min(budget, args.max_new_tokens)
    rec["max_tokens"] = budget

    if budget < args.min_budget:
        rec.update(error="budget_exceeded", final="", finish_reason=None)
        writer.write(rec)
        progress(rec)
        return rec

    try:
        elapsed, data = chat_once(args, prompt, budget)
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        reasoning, final = split_answer(message)
        usage = data.get("usage") or {}
        rec.update(
            latency_s=round(elapsed, 2),
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            final=final,
            reasoning_chars=len(reasoning),
        )
        if args.save_reasoning:
            rec["reasoning"] = reasoning
    except Exception as exc:
        rec.update(error=str(exc)[:2000], final="", finish_reason=None)

    writer.write(rec)
    progress(rec)
    return rec


def cmd_run(args):
    if not health(args.base_url):
        raise SystemExit(f"服务端 {args.base_url} 不可用，先确认 server 已启动")
    if not args.model:
        args.model = detect_model(args.base_url)
    log(f"[server] {args.base_url} model={args.model}")

    rows = load_questions(args.data)
    if args.qids:
        wanted = {q.strip() for q in args.qids.split(",")}
        rows = [r for r in rows if str(r.get("question_id")).strip() in wanted]
    else:
        end = args.start + args.num if args.num else len(rows)
        rows = rows[args.start : end]

    store = DocStore(args.data, args.docs)
    prepared, counts = prepare_rows(args, rows, store)

    out_path = args.out
    done = {k for k, r in load_latest(out_path).items() if not r.get("error")}
    # sample 在外层：中途中断时，已完成的都是完整的一轮
    tasks = []
    for sample in range(args.repeats):
        for row, prompt in prepared:
            qid = str(row["question_id"]).strip()
            if (qid, sample) in done:
                continue
            tasks.append((row, prompt, sample, counts[qid][0]))
    total = len(prepared) * args.repeats
    log(
        f"[run] {len(prepared)} 题 × {args.repeats} 次 = {total}，已完成 {total - len(tasks)}，"
        f"待跑 {len(tasks)}；workers={args.workers} T={args.temperature} top_p={args.top_p} "
        f"thinking={args.thinking} context_len={args.context_len}"
    )

    meta = {
        "argv": sys.argv,
        "args": {k: v for k, v in vars(args).items() if k != "func"},
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "server_info": server_info(args.base_url),
        "env": {k: os.environ.get(k) for k in ("INDEXER_QK_CENTER_FILE", "SGLANG_DISABLE_DSA_INDEXER_FUSION")},
    }
    with open(out_path + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)

    writer = JsonlWriter(out_path)
    counter = {"n": total - len(tasks)}
    lock = threading.Lock()

    def progress(rec):
        with lock:
            counter["n"] += 1
            n = counter["n"]
        if rec.get("error"):
            flag = f"ERROR {rec['error'][:120]}"
        else:
            flag = f"{rec.get('finish_reason')} out={rec.get('completion_tokens')} {rec.get('latency_s')}s"
        log(f"[{n}/{total}] qid={rec['qid']} s={rec['sample']} prompt≈{rec['prompt_tokens_est']} {flag}")

    started = time.time()
    try:
        if args.workers <= 1:
            for row, prompt, sample, ptok in tasks:
                run_task(args, row, prompt, sample, ptok, writer, progress)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [
                    pool.submit(run_task, args, row, prompt, sample, ptok, writer, progress)
                    for row, prompt, sample, ptok in tasks
                ]
                for fut in as_completed(futures):
                    fut.result()
    finally:
        writer.close()

    recs = load_latest(out_path)
    n_err = sum(1 for r in recs.values() if r.get("error"))
    n_len = sum(1 for r in recs.values() if r.get("finish_reason") == "length")
    log(
        f"\n[done] {len(recs)} 条记录，报错 {n_err}，截断 {n_len}，耗时 {time.time() - started:.0f}s\n"
        f"下一步：python {os.path.basename(__file__)} judge --results {out_path} ..."
    )


# --------------------------------------------------------------------------- judge
def parse_verdict(text):
    if not text:
        return None
    t = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    candidates = [t]
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict):
            v = str(obj.get("verdict", "")).strip().upper()
            if v in ("CORRECT", "INCORRECT"):
                return v
    if re.search(r"\bINCORRECT\b", t, re.I):
        return "INCORRECT"
    if re.search(r"\bCORRECT\b", t, re.I):
        return "CORRECT"
    return None


def judge_once(args, rec, api_key):
    user = JUDGE_USER.format(
        question=rec["question"],
        official_answer=rec["answer_ref"],
        candidate_answer=rec["final"],
    )
    body = {
        "model": args.judge_model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user},
        ],
    }
    if args.judge_temperature is not None:
        body["temperature"] = args.judge_temperature
    if args.judge_reasoning_effort:
        body["reasoning_effort"] = args.judge_reasoning_effort
    if args.judge_max_tokens:
        body["max_tokens"] = args.judge_max_tokens
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = args.judge_base_url.rstrip("/") + "/chat/completions"

    last = None
    for attempt in range(args.retries + 1):
        try:
            resp = requests.post(url, json=body, headers=headers, timeout=args.timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                last = f"HTTP {resp.status_code}: {resp.text[:300]}"
                time.sleep(min(120, 5 * 2**attempt))
                continue
            if not resp.ok:
                return None, f"HTTP {resp.status_code}: {resp.text[:500]}"
            msg = (resp.json().get("choices") or [{}])[0].get("message") or {}
            raw = msg.get("content") or ""
            verdict = parse_verdict(raw)
            if verdict is not None:
                return verdict, raw
            last = f"unparsable: {raw[:300]}"
        except Exception as exc:
            last = repr(exc)
            time.sleep(min(120, 5 * 2**attempt))
    return None, last


def cmd_judge(args):
    records = load_latest(args.results)
    if not records:
        raise SystemExit(f"{args.results} 里没有记录")
    out_path = args.out or re.sub(r"\.jsonl$", "", args.results) + ".judged.jsonl"
    judged = load_latest(out_path)
    api_key = os.environ.get(args.judge_api_key_env) if args.judge_api_key_env else None

    todo = [
        r
        for k, r in records.items()
        if k not in judged or judged[k].get("verdict") is None
    ]
    log(f"[judge] {len(records)} 条记录，已判 {len(records) - len(todo)}，待判 {len(todo)} → {out_path}")
    if todo and not args.judge_base_url:
        raise SystemExit("需要 --judge-base-url 和 --judge-model")

    writer = JsonlWriter(out_path)
    stats = defaultdict(int)
    lock = threading.Lock()

    def _one(rec):
        out = dict(rec)
        out.pop("reasoning", None)  # 判分结果里不带思考过程，文件小很多
        if rec.get("error"):
            out.update(verdict="INCORRECT", judge_skipped=f"error:{str(rec['error'])[:80]}")
        elif rec.get("finish_reason") == "length":
            out.update(verdict="INCORRECT", judge_skipped="truncated")
        elif not (rec.get("final") or "").strip():
            out.update(verdict="INCORRECT", judge_skipped="empty_answer")
        else:
            verdict, raw = judge_once(args, rec, api_key)
            out.update(verdict=verdict, judge_raw=raw, judge_model=args.judge_model)
        writer.write(out)
        with lock:
            stats[out.get("verdict") or "NONE"] += 1
            if out.get("judge_skipped"):
                stats["skipped"] += 1
        return out

    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            for i, _ in enumerate(as_completed([pool.submit(_one, r) for r in todo]), 1):
                if i % 20 == 0 or i == len(todo):
                    log(f"  {i}/{len(todo)} {dict(stats)}")
    finally:
        writer.close()

    if stats.get("NONE"):
        log(f"[warn] {stats['NONE']} 条判分失败（verdict=None），重跑 judge 会只补这些")
    summarize(out_path)


# --------------------------------------------------------------------------- report / compare
def per_question_acc(recs):
    """{qid: [0/1, ...]}；verdict 为 None 的按错计。"""
    by_q = defaultdict(list)
    for (qid, _s), r in recs.items():
        by_q[qid].append(1 if r.get("verdict") == "CORRECT" else 0)
    return by_q


def summarize(path):
    recs = load_latest(path)
    if not recs:
        log(f"{path}: 空")
        return
    by_q = per_question_acc(recs)
    by_s = defaultdict(list)
    by_cat = defaultdict(list)
    for (qid, s), r in recs.items():
        c = 1 if r.get("verdict") == "CORRECT" else 0
        by_s[s].append(c)
        by_cat[r.get("category") or "?"].append(c)

    n_q = len(by_q)
    q_means = [statistics.mean(v) for v in by_q.values()]
    acc = statistics.mean(q_means)
    full_runs = {s: v for s, v in by_s.items() if len(v) == n_q}
    run_accs = [statistics.mean(v) for _, v in sorted(full_runs.items())]

    n = len(recs)
    n_len = sum(1 for r in recs.values() if r.get("finish_reason") == "length")
    n_err = sum(1 for r in recs.values() if r.get("error"))
    n_budget = sum(1 for r in recs.values() if r.get("error") == "budget_exceeded")
    n_none = sum(1 for r in recs.values() if r.get("verdict") is None)
    comp = [r["completion_tokens"] for r in recs.values() if r.get("completion_tokens")]

    log("=" * 70)
    log(f"{path}")
    log(f"  题数 {n_q}，记录 {n}，平均每题 {n / max(1, n_q):.2f} 次")
    log(f"  accuracy（每题先平均，再对题平均）: {acc:.2%}")
    if run_accs:
        sd = statistics.stdev(run_accs) if len(run_accs) > 1 else 0.0
        log(
            f"  完整轮次 {len(run_accs)}: "
            + ", ".join(f"{a:.1%}" for a in run_accs)
            + f"  (mean {statistics.mean(run_accs):.2%}, sd {sd:.2%})"
        )
    log(
        f"  截断 {n_len} ({n_len / n:.1%})，报错 {n_err}（其中 budget_exceeded {n_budget}），"
        f"判分失败 {n_none}"
    )
    if comp:
        log(f"  completion tokens: median {statistics.median(comp):.0f}, max {max(comp)}")
    log("  分类别: " + ", ".join(
        f"{c} {statistics.mean(v):.0%}({len(v)})" for c, v in sorted(by_cat.items())
    ))


def cmd_report(args):
    for path in args.files:
        summarize(path)


def bootstrap_ci(values, n_boot, seed, alpha=0.05):
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def cmd_compare(args):
    base = per_question_acc(load_latest(args.base))
    test = per_question_acc(load_latest(args.test))
    common = sorted(set(base) & set(test), key=qid_sort_key)
    if not common:
        raise SystemExit("两组没有共同的题目")
    only_b = set(base) - set(test)
    only_t = set(test) - set(base)

    a = {q: statistics.mean(base[q]) for q in common}
    b = {q: statistics.mean(test[q]) for q in common}
    deltas = [b[q] - a[q] for q in common]
    mean_a = statistics.mean(a.values())
    mean_b = statistics.mean(b.values())
    d = statistics.mean(deltas)
    lo, hi = bootstrap_ci(deltas, args.bootstrap, args.seed)

    log("=" * 70)
    log(f"base: {args.base}  (平均每题 {statistics.mean(len(base[q]) for q in common):.2f} 次)")
    log(f"test: {args.test}  (平均每题 {statistics.mean(len(test[q]) for q in common):.2f} 次)")
    log(f"共同题目 {len(common)}" + (f"（只在 base: {len(only_b)}，只在 test: {len(only_t)}）" if only_b or only_t else ""))
    log(f"  base acc {mean_a:.2%}")
    log(f"  test acc {mean_b:.2%}")
    log(f"  Δ = test − base = {d * 100:+.2f} pt   95% CI [{lo * 100:+.2f}, {hi * 100:+.2f}] (bootstrap over questions, B={args.bootstrap})")
    n_down = sum(1 for x in deltas if x < 0)
    n_up = sum(1 for x in deltas if x > 0)
    log(f"  变差 {n_down} 题，变好 {n_up} 题，不变 {len(deltas) - n_down - n_up} 题")

    worst = sorted(common, key=lambda q: b[q] - a[q])[: args.show]
    worst = [q for q in worst if b[q] - a[q] < 0]
    if worst:
        log(f"  掉得最多的题（qid: base → test）:")
        for q in worst:
            log(f"    {q}: {a[q]:.2f} → {b[q]:.2f}")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="生成答案")
    p.add_argument("--data", required=True, help="含 AA-LCR_Dataset.csv 的目录（用 v1.1）")
    p.add_argument("--docs", default=None, help="文档 zip 或已解压目录，默认自动探测")
    p.add_argument("--base-url", default="http://127.0.0.1:30000")
    p.add_argument("--model", default=None, help="默认从 /v1/models 自动获取")
    p.add_argument("--num", type=int, default=0, help="跑几题，0 = 全部")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--qids", default=None, help="按 question_id 选，如 3,7,12")
    p.add_argument("--repeats", type=int, default=4, help="每题采样次数")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True,
                   help="思考模式（chat_template_kwargs.thinking），--no-thinking 关闭")
    p.add_argument("--context-len", type=int, default=131072, help="服务端上下文长度")
    p.add_argument("--margin", type=int, default=256, help="对话模板等开销的预留 token")
    p.add_argument("--max-new-tokens", type=int, default=0, help="输出上限，0 = 只受上下文限制")
    p.add_argument("--min-budget", type=int, default=1024, help="剩余预算低于此值的题记为 budget_exceeded")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--timeout", type=float, default=7200)
    p.add_argument("--retries", type=int, default=2, help="连接错误 / 5xx 的重试次数")
    p.add_argument("--tokenizer-path", default=None, help="/tokenize 不可用时用的本地分词器")
    p.add_argument("--allow-missing", action="store_true", help="跳过缺文档的题（默认直接报错）")
    p.add_argument("--save-reasoning", action=argparse.BooleanOptionalAction, default=True,
                   help="保存思考过程（排查复读等问题用）")
    p.add_argument("--out", default="aa_lcr_results.jsonl")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("judge", help="LLM 判分（v1.1 提示词）")
    p.add_argument("--results", required=True)
    p.add_argument("--out", default=None, help="默认 <results>.judged.jsonl")
    p.add_argument("--judge-base-url", default=None, help="OpenAI 兼容接口，如 https://xxx/v1")
    p.add_argument("--judge-model", default=None)
    p.add_argument("--judge-api-key-env", default="JUDGE_API_KEY", help="存放密钥的环境变量名")
    p.add_argument("--judge-temperature", type=float, default=None, help="默认不传（部分推理模型不接受）")
    p.add_argument("--judge-reasoning-effort", default=None, help="如 medium（对应官方 GPT-5.6 Luna medium）")
    p.add_argument("--judge-max-tokens", type=int, default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--timeout", type=float, default=600)
    p.set_defaults(func=cmd_judge)

    p = sub.add_parser("report", help="汇总判分结果")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("compare", help="两组配对对比")
    p.add_argument("--base", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--show", type=int, default=10, help="列出掉得最多的前 N 题")
    p.set_defaults(func=cmd_compare)

    args = ap.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())