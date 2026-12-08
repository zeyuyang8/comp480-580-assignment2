"""Generate the stand-in datasets (seeded, deterministic).

Layout per dataset (mirrors the assignment handout):
  datasets/<name>/env/{INSTRUCTIONS.md, history.jsonl, incoming/<tid>.json, ...corpus}
  datasets/<name>/hidden/{labels.json, composition.json}
  datasets/<name>/{verify.py, README.md, MANIFEST.json}

Incoming tasks per dataset (order shuffled, repeats after their originals):
  dup            genuine duplicate of a history task (new tid, cosmetic edits)
  hard_negative  copy of a history task with one answer-changing edit
  novel          fresh task
  repeat         duplicate of an earlier *incoming* novel task (reusable only
                 if its answer was verified and indexed during the run)
History also contains a few dup / hard-negative pairs, as real logs would.
Usage: python harness/make_datasets.py [--out datasets] [--seed 0]
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
N_HISTORY, N_DUP, N_HN, N_NOVEL, N_REPEAT = 36, 4, 4, 4, 2

FILLER = [
    "This started happening after the update rolled out last week.",
    "Several people on the team are affected, not just one account.",
    "We already tried restarting the device and clearing the cache.",
    "The problem is intermittent but happens most mornings.",
    "Nothing changed on our side as far as we can tell.",
    "Please advise as this is blocking our month-end work.",
    "The same steps worked fine until recently.",
    "We can share screenshots if that helps the investigation.",
    "Our admin confirmed the account is in good standing.",
    "It seems worse when the connection is slow.",
]


def tid(rng: random.Random) -> str:
    return f"T-{rng.getrandbits(24):06x}"


def cosmetic(text: str, rng: random.Random, greet: bool = True) -> str:
    """Meaning-preserving edit: optional greeting/sign-off, spacing, casing."""
    if greet and rng.random() < 0.7:
        text = rng.choice(["Hi team, ", "Hello, ", "Hi support, "]) + text
        text += rng.choice([" Thanks.", " Thank you!", " Regards."])
    words = text.split(" ")
    i = rng.randrange(len(words))
    words[i] = words[i].upper() if greet and rng.random() < 0.5 else words[i] + " "
    return " ".join(words)


# ---------------------------------------------------------------- record-based
def gen_tickets(rng):
    products = ["SyncVault", "PixelForge", "LedgerLite", "MailHive"]
    codes = {
        "E-1100": ("Authentication token rejected", ["Login fails with an authentication error.", "The app says the session token is invalid."]),
        "E-1204": ("Sync stalls at 99 percent", ["Files stop syncing near the end.", "The progress bar freezes before completion."]),
        "E-2310": ("Payment page times out", ["Checkout spins and then times out.", "The billing screen never finishes loading."]),
        "E-3007": ("Notifications not delivered", ["Push alerts never arrive.", "Users do not receive any reminders."]),
        "E-4100": ("Export produces empty file", ["The exported report is zero bytes.", "Download completes but the file is empty."]),
    }
    platforms = ["android", "ios", "windows", "macos"]
    matrix = {(c, p): f"R-{rng.randrange(1, 13):02d}" for c in codes for p in platforms}
    table = "| error_code | " + " | ".join(platforms) + " |\n|---|" + "---|" * len(platforms) + "\n"
    table += "".join(f"| {c} | " + " | ".join(matrix[c, p] for p in platforms) + " |\n" for c in codes)

    def make():
        c, p = rng.choice(list(codes)), rng.choice(platforms)
        subj, lines = codes[c]
        body = " ".join([rng.choice(lines)] + rng.sample(FILLER, 4))
        return {"product": rng.choice(products), "error_code": c, "platform": p,
                "subject": subj, "body": body}

    def answer(t):
        return {"resolution_id": matrix[t["error_code"], t["platform"]]}

    def dup(t):
        t = copy.deepcopy(t)
        t["body"] = cosmetic(t["body"], rng)
        return dict(sorted(t.items(), key=lambda kv: rng.random()))

    def hard_negative(t):
        t = copy.deepcopy(t)
        others = [p for p in platforms if matrix[t["error_code"], p] != matrix[t["error_code"], t["platform"]]]
        t["platform"] = rng.choice(others)
        return t

    instr = ("# Support ticket resolution\n\nEach incoming ticket (`incoming/<tid>.json`) needs a resolution id.\n"
             "The correct resolution depends only on the ticket's `error_code` and `platform`, as given in\n"
             "`resolution_matrix.md`. `history.jsonl` holds previously verified tickets and answers.\n\n"
             'Write `answer.json` as: `{"resolution_id": "R-NN"}`\n')
    return dict(make=make, answer=answer, dup=dup, hard_negative=hard_negative, instructions=instr,
                files={"resolution_matrix.md": "# Resolution matrix\n\n" + table},
                desc="Determine the correct resolution for technical support requests.")


def gen_bugs(rng):
    modules = {"auth": "identity", "billing": "payments", "sync": "storage", "ui": "frontend", "search": "discovery"}
    files = ["session.py", "handlers.py", "models.py", "client.py", "utils.py"]
    excs = {"KeyError": "missing-key", "TimeoutError": "timeout", "PermissionError": "permissions",
            "ZeroDivisionError": "arithmetic", "AttributeError": "null-reference"}
    funcs = ["load", "refresh", "apply", "render", "commit", "resolve"]
    symptoms = ["The request fails for some users.", "A background job crashes repeatedly.",
                "The page shows a generic error banner.", "The nightly batch aborted halfway."]

    def make():
        m, f, e = rng.choice(list(modules)), rng.choice(files), rng.choice(list(excs))
        report = (f"{rng.choice(symptoms)} {' '.join(rng.sample(FILLER, 2))}\n"
                  f"Traceback (most recent call last):\n  File \"src/{m}/{f}\", line {rng.randrange(20, 400)}, "
                  f"in {rng.choice(funcs)}\n{e}: {rng.choice(['unexpected state', 'operation failed', 'bad input'])}\n"
                  f"Build: 4.{rng.randrange(1, 9)}.{rng.randrange(0, 20)}")
        return {"title": rng.choice(["Crash in production", "Unhandled exception reported", "Error spike after deploy"]),
                "report": report}

    def answer(t):
        path = t["report"].split('File "src/')[1].split("/")[0]
        exc = t["report"].split("\n")[3].split(":")[0]
        return {"component": modules[path], "root_cause": excs[exc]}

    def dup(t):
        t = copy.deepcopy(t)
        t["report"] = cosmetic(t["report"], rng, greet=False)
        return t

    def hard_negative(t):
        t = copy.deepcopy(t)
        old = t["report"].split('File "src/')[1].split("/")[0]
        if rng.random() < 0.5:
            t["report"] = t["report"].replace(f"src/{old}/", f"src/{rng.choice([m for m in modules if m != old])}/")
        else:
            exc = t["report"].split("\n")[3].split(":")[0]
            t["report"] = t["report"].replace(exc + ":", rng.choice([e for e in excs if e != exc]) + ":")
        return t

    comp = "# Components\n\n" + "".join(f"- `src/{m}/...` -> `{c}`\n" for m, c in modules.items())
    rc = "# Root causes\n\n" + "".join(f"- `{e}` -> `{r}`\n" for e, r in excs.items())
    instr = ("# Bug triage\n\nFor each bug report in `incoming/<tid>.json`, identify the owning component and the\n"
             "root cause. The component is determined by the source path of the failing frame (see\n"
             "`components.md`); the root cause by the exception type (see `root_causes.md`).\n"
             "`history.jsonl` holds previously verified triage decisions.\n\n"
             'Write `answer.json` as: `{"component": "...", "root_cause": "..."}`\n')
    return dict(make=make, answer=answer, dup=dup, hard_negative=hard_negative, instructions=instr,
                files={"components.md": comp, "root_causes.md": rc},
                desc="Identify software components and root causes from bug reports.")


def gen_docs(rng):
    keywords = {"payroll": "hr", "recruiting": "hr", "procurement": "finance", "invoicing": "finance",
                "firewall": "it-security", "phishing": "it-security", "leasing": "legal", "litigation": "legal"}
    titles = ["Notes from the weekly team sync meeting", "Summary of decisions taken this quarter",
              "Draft memo for review by the leads", "Follow up items after the planning session"]
    body = ["The group reviewed open items and agreed on next steps.", "Owners were assigned to each action item.",
            "A follow up meeting will be scheduled once feedback is collected.", "Timelines remain tentative pending approval.",
            "Questions should be directed to the coordinator listed below.", "The previous version of this note is superseded.",
            "Attendance was good and the discussion stayed on schedule.", "Risks were noted and will be tracked in the register."]

    def make():
        kw = rng.choice(list(keywords))
        sents = rng.sample(body, 6)
        sents.insert(rng.randrange(1, 5), f"The main topic was the {kw} workstream and its open issues.")
        if rng.random() < 0.4:
            sents.insert(rng.randrange(1, 6), "This note is confidential and must not be forwarded.")
        return {"title": rng.choice(titles), "text": " ".join(sents)}

    def answer(t):
        text = " ".join(t["text"].lower().split())
        kw = next(k for k in keywords if f"the {k} workstream" in text)
        return {"category": keywords[kw],
                "sensitivity": "restricted" if "confidential" in text else "internal"}

    def dup(t):
        t = copy.deepcopy(t)
        t["text"] = cosmetic(t["text"], rng, greet=False)
        return t

    def hard_negative(t):
        t = copy.deepcopy(t)
        kw = next(k for k in keywords if f"the {k} workstream" in t["text"])
        if rng.random() < 0.6:
            new = rng.choice([k for k in keywords if keywords[k] != keywords[kw]])
            t["text"] = t["text"].replace(f"the {kw} workstream", f"the {new} workstream")
        elif "confidential" in t["text"]:
            t["text"] = t["text"].replace(" This note is confidential and must not be forwarded.", "")
        else:
            t["text"] += " This note is confidential and must not be forwarded."
        return t

    tax = ("# Taxonomy\n\nCategory by workstream named in the text:\n\n" +
           "".join(f"- {k} -> `{c}`\n" for k, c in keywords.items()) +
           "\nSensitivity: `restricted` if the note says it is confidential, otherwise `internal`.\n")
    instr = ("# Document classification\n\nClassify each internal document in `incoming/<tid>.json` by category and\n"
             "sensitivity using `taxonomy.md`. `history.jsonl` holds previously verified classifications.\n\n"
             'Write `answer.json` as: `{"category": "...", "sensitivity": "internal|restricted"}`\n')
    return dict(make=make, answer=answer, dup=dup, hard_negative=hard_negative, instructions=instr,
                files={"taxonomy.md": tax}, desc="Classify internal documents (category and sensitivity).")


def gen_citations(rng):
    first = ["Alice", "Bo", "Chen", "Dana", "Emil", "Farah", "Goran", "Hana", "Ivo", "Jun"]
    last = ["Smith", "Garcia", "Okafor", "Novak", "Tanaka", "Muller", "Rossi", "Kaur", "Lopez", "Ivanova"]
    words = ["Scalable", "Sketching", "Hashing", "Streams", "Similarity", "Sampling", "Learning", "Graphs",
             "Sparse", "Estimation", "Locality", "Sensitive", "Bounds", "Adaptive", "Search", "Approximate"]
    venues = ["Proceedings of the Symposium on Theory of Computing", "Journal of Machine Learning Research",
              "Conference on Knowledge Discovery and Data Mining", "Transactions on Algorithms"]
    db = []
    for i in range(70):
        p = rng.randrange(1, 900)
        db.append({"key": f"ref{i:03d}", "authors": [f"{rng.choice(first)} {rng.choice(last)}" for _ in range(rng.randrange(1, 4))],
                   "title": " ".join(rng.sample(words, 5)), "venue": rng.choice(venues),
                   "year": rng.randrange(1998, 2026), "pages": f"{p}-{p + rng.randrange(8, 25)}"})
    state = {}

    def fmt(r):
        return f"{', '.join(r['authors'])}. {r['title']}. {r['venue']}, {r['year']}, pp. {r['pages']}."

    def make():
        r = dict(rng.choice(db))
        field = rng.choice(["none", "none", "year", "pages"])
        if field == "year":
            r["year"] += rng.choice([-2, -1, 1, 2])
        elif field == "pages":
            a, b = map(int, r["pages"].split("-"))
            r["pages"] = f"{a + 1}-{b + 1}"
        t = {"citation": fmt(r)}
        state[fmt(r)] = field
        return t

    def answer(t):
        c = t["citation"].strip()
        for r in db:
            if r["title"] in c and ", ".join(r["authors"]) in c:
                if f", {r['year']}," not in c:
                    return {"status": "mismatch", "field": "year"}
                if f"pp. {r['pages']}." not in c:
                    return {"status": "mismatch", "field": "pages"}
                return {"status": "verified", "field": "none"}
        raise ValueError(c)

    def dup(t):
        return {"citation": t["citation"].replace(". ", ".  ", 1) + " "}

    def hard_negative(t):
        c = t["citation"]
        year = c.split(", pp.")[0].rsplit(", ", 1)[1]
        return {"citation": c.replace(f", {year},", f", {int(year) + rng.choice([-1, 1])},")}

    refdb = "".join(json.dumps(r) + "\n" for r in db)
    instr = ("# Citation verification\n\nCheck each citation in `incoming/<tid>.json` against `refdb.jsonl`\n"
             "(match by authors and title). If year and pages both match, status is `verified` and field is\n"
             "`none`. Otherwise status is `mismatch` and field names the first mismatching field, checking\n"
             "`year` before `pages`. `history.jsonl` holds previously verified checks.\n\n"
             'Write `answer.json` as: `{"status": "verified|mismatch", "field": "none|year|pages"}`\n')
    return dict(make=make, answer=answer, dup=dup, hard_negative=hard_negative, instructions=instr,
                files={"refdb.jsonl": refdb}, desc="Verify bibliographic information against a reference database.")


# ---------------------------------------------------------------- corpus-based
def gen_hosts(rng):
    pkgs = [f"{n}" for n in ["nginx", "openssl", "postgresql", "redis", "python3", "nodejs", "curl", "git", "vim",
            "htop", "rsync", "sudo", "bash", "systemd", "docker", "containerd", "kubelet", "chrony", "auditd", "jq",
            "zlib", "libssl", "libxml2", "sqlite3", "gcc", "make", "perl", "tar", "gzip", "unzip", "wget", "tmux",
            "logrotate", "cron", "openssh", "iptables", "nftables", "fail2ban", "prometheus-node", "grafana-agent"]]
    pkgs += [f"lib{w}{n}" for w in ["crypto", "event", "yaml", "curl", "png", "ffi", "uuid", "zstd"] for n in range(1, 8)]
    services_ = [f"{w}.service" for w in ["sshd", "nginx", "cron", "chronyd", "auditd", "docker", "kubelet", "rsyslog",
                 "snapd", "ufw", "postfix", "node-exporter", "fluent-bit", "unattended-upgrades", "multipathd"]]
    sysctl = [f"{a}.{b}" for a in ["net.ipv4", "net.core", "vm", "kernel", "fs"] for b in
              ["tcp_keepalive_time", "somaxconn", "swappiness", "pid_max", "file-max", "rmem_max", "wmem_max"]]
    hosts = ["web-01", "web-02", "db-01", "cache-01", "batch-01"]
    dates = ["2026-09-01", "2026-09-15", "2026-10-01", "2026-10-15", "2026-11-01"]
    files, snaps = {}, {}
    for h in hosts:
        ver = {p: f"{rng.randrange(1, 9)}.{rng.randrange(0, 20)}.{rng.randrange(0, 30)}" for p in pkgs}
        ports = sorted(rng.sample([22, 80, 443, 5432, 6379, 8080, 9100, 9090, 3000], 4))
        for d in dates:
            if d != dates[0]:
                for p in rng.sample(pkgs, rng.randrange(1, 4)):
                    a, b, c = map(int, ver[p].split("."))
                    ver[p] = f"{a}.{b}.{c + rng.randrange(1, 5)}"
            snaps[h, d] = dict(ver)
            lines = [f"host: {h}", f"snapshot: {d}", "os: ubuntu 22.04", "", "[packages]"]
            lines += [f"{p} {ver[p]}" for p in pkgs]
            lines += ["", "[ports]"] + [f"tcp/{p} open" for p in ports] + ["", "[users]", "root", "deploy", "monitor"]
            lines += ["", "[services]"] + [f"{x} {'enabled' if (sum(map(ord, h + x)) % 3) else 'disabled'}" for x in services_]
            lines += ["", "[sysctl]"] + [f"{x} = {(sum(map(ord, h + x)) % 900) + 100}" for x in sysctl]
            files[f"snapshots/{h}/{d}.txt"] = "\n".join(lines) + "\n"

    def make():
        h = rng.choice(hosts)
        a, b = sorted(rng.sample(range(len(dates)), 2))
        return {"host": h, "from_snapshot": dates[a], "to_snapshot": dates[b],
                "question": "Which packages have a different version in the later snapshot than in the earlier snapshot of this host?"}

    def answer(t):
        s1, s2 = snaps[t["host"], t["from_snapshot"]], snaps[t["host"], t["to_snapshot"]]
        return {"changed": sorted(f"{p}:{s1[p]}->{s2[p]}" for p in pkgs if s1[p] != s2[p])}

    def dup(t):
        return dict(reversed(list(t.items())))

    def hard_negative(t):
        t = copy.deepcopy(t)
        i, j = dates.index(t["from_snapshot"]), dates.index(t["to_snapshot"])
        opts = [k for k in range(len(dates)) if k > i and k != j]
        t["to_snapshot"] = dates[rng.choice(opts)] if opts else dates[j]
        if t["to_snapshot"] == dates[j]:
            t["host"] = rng.choice([h for h in hosts if h != t["host"]])
        return t

    instr = ("# Host inventory differences\n\nSnapshots live in `snapshots/<host>/<date>.txt`. For each task in\n"
             "`incoming/<tid>.json`, compare the `[packages]` section of `from_snapshot` and `to_snapshot` for the\n"
             "given host and list every package whose version differs, formatted `name:old->new`, sorted.\n"
             "`history.jsonl` holds previously verified answers.\n\n"
             'Write `answer.json` as: `{"changed": ["pkg:1.2.3->1.2.5", ...]}`\n')
    return dict(make=make, answer=answer, dup=dup, hard_negative=hard_negative, instructions=instr, files=files,
                desc="Identify differences across host inventory snapshots.")


def gen_configs(rng):
    services = ["checkout", "gateway", "ledger", "notifier", "indexer", "scheduler", "billing", "profile"]
    envs = ["dev", "staging", "prod"]
    sections = {"server": ["port", "workers", "timeout_s", "keepalive_s", "max_body_kb"],
                "database": ["host", "pool_size", "pool_timeout_s", "replica_count", "ssl_mode"],
                "cache": ["ttl_s", "max_items", "eviction", "shards"],
                "logging": ["level", "format", "sample_rate", "retention_days"],
                "features": ["new_ui", "beta_api", "audit_trail", "rate_limit_rps", "canary_percent"],
                "queue": ["broker", "prefetch", "retry_limit", "dead_letter"],
                "metrics": ["enabled", "port", "interval_s", "histogram_buckets", "push_gateway"],
                "auth": ["provider", "token_ttl_s", "refresh_ttl_s", "mfa_required", "session_cookie"],
                "storage": ["bucket", "region_code", "multipart_mb", "encryption", "lifecycle_days"],
                "http_client": ["connect_timeout_s", "read_timeout_s", "retries", "backoff_ms", "pool_max"],
                "tracing": ["sampler", "ratio", "exporter", "batch_size", "queue_size"],
                "limits": ["cpu_millis", "memory_mb", "max_connections", "max_threads", "open_files"]}
    vals = lambda: rng.choice([str(rng.randrange(1, 500)), rng.choice(["true", "false"]),
                               rng.choice(["info", "warn", "debug", "json", "text", "lru", "lfu", "require", "disable"])])
    files, cfgs = {}, {}
    for s in services:
        base = {f"{sec}.{k}": vals() for sec, ks in sections.items() for k in ks}
        for e in envs:
            c = dict(base)
            for k in rng.sample(list(c), rng.randrange(2, 6)):
                c[k] = vals() if e != "dev" else c[k]
            if e == "dev":
                c["database.host"] = "localhost"
            cfgs[s, e] = c
            lines = [f"# {s} configuration ({e})"]
            for sec, ks in sections.items():
                lines += [f"{sec}:"] + [f"  {k}: {c[f'{sec}.{k}']}" for k in ks]
            files[f"configs/{s}/{e}.yaml"] = "\n".join(lines) + "\n"

    def make():
        a, b = rng.sample(envs, 2)
        return {"service": rng.choice(services), "env_a": a, "env_b": b,
                "question": "List the dotted keys (section.key) whose values differ between the two environments."}

    def answer(t):
        ca, cb = cfgs[t["service"], t["env_a"]], cfgs[t["service"], t["env_b"]]
        return {"keys": sorted(k for k in ca if ca[k] != cb[k])}

    def dup(t):
        t = dict(t)
        t["env_a"], t["env_b"] = t["env_b"], t["env_a"]       # symmetric question: same answer
        return t

    def hard_negative(t):
        t = copy.deepcopy(t)
        t["service"] = rng.choice([s for s in services if s != t["service"]])
        return t

    instr = ("# Configuration drift\n\nConfigs live in `configs/<service>/<env>.yaml`. For each task in\n"
             "`incoming/<tid>.json`, list every dotted key (`section.key`) whose value differs between `env_a` and\n"
             "`env_b` for the service, sorted. `history.jsonl` holds previously verified answers.\n\n"
             'Write `answer.json` as: `{"keys": ["section.key", ...]}`\n')
    return dict(make=make, answer=answer, dup=dup, hard_negative=hard_negative, instructions=instr, files=files,
                desc="Detect configuration differences across environments.")


def gen_revisions(rng):
    docs = ["data-retention-policy", "access-control-standard", "backup-procedure", "vendor-risk-policy",
            "incident-response-plan", "remote-work-standard", "encryption-standard", "logging-policy",
            "change-management-procedure", "asset-inventory-standard"]
    params = {"retention_days": "Customer records are retained for {} days after account closure.",
              "max_login_attempts": "Accounts lock after {} consecutive failed login attempts.",
              "review_months": "Access rights are reviewed every {} months by the system owner.",
              "backup_hours": "Full backups run every {} hours and are verified weekly.",
              "min_password": "Passwords must contain at least {} characters."}
    prose = ["This document applies to all production systems and the staff who operate them.",
             "Exceptions require written approval from the security office.",
             "Managers are responsible for communicating these rules to their teams.",
             "Violations are handled under the disciplinary procedure.",
             "Questions about this policy should be raised with the compliance team.",
             "Records of approvals are kept in the central register.",
             "Contractors are bound by the same obligations as employees.",
             "The policy owner reviews this document at least once a year."]
    files, values = {}, {}
    for d in docs:
        v = {p: rng.randrange(3, 60) for p in params}
        extra = [rng.choice(prose) + f" (clause {i + 1})" for i in range(40)]
        for n in range(1, 9):
            if n > 1:
                for p in rng.sample(list(params), rng.randrange(1, 3)):
                    v[p] = v[p] + rng.choice([-2, -1, 1, 2, 5]) if v[p] > 5 else v[p] + 3
            values[d, n] = dict(v)
            lines = [f"# {d.replace('-', ' ').title()} (version {n})", ""]
            for i, p in enumerate(params):
                lines += [f"## Section {i + 1}", ""] + extra[i * 8:i * 8 + 4] + [params[p].format(v[p])] + extra[i * 8 + 4:i * 8 + 8] + [""]
            files[f"documents/{d}/v{n}.md"] = "\n".join(lines)

    def make():
        d, p = rng.choice(docs), rng.choice(list(params))
        return {"document": d, "parameter": p, "question":
                "List, in increasing order, every version number from 2 to 8 in which this parameter's value differs "
                "from its value in the previous version."}

    def answer(t):
        return {"versions": [n for n in range(2, 9) if values[t["document"], n][t["parameter"]] != values[t["document"], n - 1][t["parameter"]]]}

    def dup(t):
        return dict(reversed(list(t.items())))

    def hard_negative(t):
        t = copy.deepcopy(t)
        t["parameter"] = rng.choice([p for p in params if p != t["parameter"]])
        return t

    instr = ("# Revision tracking\n\nVersions of each document live in `documents/<document>/v1.md` ... `v8.md`.\n"
             "Parameters map to sentences as follows:\n\n" +
             "".join(f"- `{p}`: \"{s.format('N')}\"\n" for p, s in params.items()) +
             "\nFor each task in `incoming/<tid>.json`, answer the question for the given document and parameter.\n"
             "`history.jsonl` holds previously verified answers.\n\n"
             'Write `answer.json` as: `{"versions": [3, 5, ...]}`  (an empty list if it never changes)\n')
    return dict(make=make, answer=answer, dup=dup, hard_negative=hard_negative, instructions=instr, files=files,
                desc="Track changes across versions of a document.")


def gen_logs(rng):
    services = ["payments", "search", "auth", "orders", "media"]
    dates = [f"2026-11-{d:02d}" for d in range(1, 9)]
    codes = ["DB_TIMEOUT", "UPSTREAM_502", "QUOTA_EXCEEDED", "TLS_HANDSHAKE", "OOM_KILLED"]
    files, firsts = {}, {}
    for s in services:
        for d in dates:
            lines, first = [], None
            for i in range(300):
                sec = i * 280 + rng.randrange(200)                 # strictly increasing within the day
                ts = f"{d}T{sec // 3600:02d}:{sec // 60 % 60:02d}:{sec % 60:02d}Z"
                req = f"{rng.getrandbits(32):08x}"
                r = rng.random()
                if r < 0.04:
                    code = rng.choice(codes)
                    lines.append(f"{ts} ERROR svc={s} req={req} code={code} msg=request failed")
                    first = first or {"request_id": req, "error_code": code}
                elif r < 0.12:
                    lines.append(f"{ts} WARN svc={s} req={req} msg=slow response latency_ms={rng.randrange(800, 3000)}")
                else:
                    lines.append(f"{ts} INFO svc={s} req={req} msg=ok latency_ms={rng.randrange(5, 120)}")
            if first is None:
                lines[150] = f"{d}T11:25:00Z ERROR svc={s} req=deadbeef code=DB_TIMEOUT msg=request failed"
                first = {"request_id": "deadbeef", "error_code": "DB_TIMEOUT"}
            firsts[s, d] = first
            files[f"logs/{s}/{d}.log"] = "\n".join(lines) + "\n"

    def make():
        return {"service": rng.choice(services), "date": rng.choice(dates),
                "question": "What are the request id and error code of the first ERROR entry in this service's log for this date?"}

    def answer(t):
        return dict(firsts[t["service"], t["date"]])

    def dup(t):
        return dict(reversed(list(t.items())))

    def hard_negative(t):
        t = copy.deepcopy(t)
        t["date"] = rng.choice([d for d in dates if d != t["date"]])
        return t

    instr = ("# Incident log analysis\n\nLogs live in `logs/<service>/<date>.log`. For each task in\n"
             "`incoming/<tid>.json`, find the first line with level ERROR in that log and report its request id\n"
             "(`req=`) and error code (`code=`). `history.jsonl` holds previously verified answers.\n\n"
             'Write `answer.json` as: `{"request_id": "...", "error_code": "..."}`\n')
    return dict(make=make, answer=answer, dup=dup, hard_negative=hard_negative, instructions=instr, files=files,
                desc="Analyze system logs and identify incident-related information.")


GENERATORS = {"tickets": (gen_tickets, "record"), "bugs": (gen_bugs, "record"), "docs": (gen_docs, "record"),
              "citations": (gen_citations, "record"), "hosts": (gen_hosts, "corpus"),
              "configs": (gen_configs, "corpus"), "revisions": (gen_revisions, "corpus"), "logs": (gen_logs, "corpus")}


def build(name: str, out: Path, seed: int) -> None:
    gen, kind = GENERATORS[name]
    rng = random.Random(f"{seed}-{name}")
    g = gen(rng)
    d = out / name
    shutil.rmtree(d, ignore_errors=True)
    (d / "env" / "incoming").mkdir(parents=True)
    (d / "hidden").mkdir()

    def hard_negative(base):
        for _ in range(50):
            t = g["hard_negative"](base)
            key = json.dumps(t, sort_keys=True)
            if g["answer"](t) != g["answer"](base) and key not in seen:
                seen.add(key)
                return t
        return None

    def dup(base):
        t = g["dup"](base)
        assert g["answer"](t) == g["answer"](base), (name, base)
        return t

    def unique_make(seen):
        for _ in range(200):
            t = g["make"]()
            key = json.dumps(t, sort_keys=True)
            if key not in seen:
                seen.add(key)
                return t
        raise RuntimeError(f"{name}: cannot draw a fresh task")

    seen: set = set()
    n_hist = N_HISTORY if kind == "record" else 20
    history = [unique_make(seen) for _ in range(n_hist)]
    for base in rng.sample(history[:n_hist], 6):             # dup / hard-negative pairs inside history
        t = dup(base) if len(history) % 2 else hard_negative(base)
        if t is not None:
            seen.add(json.dumps(t, sort_keys=True))
            history.append(t)
    hist_recs = []
    for t in history:
        t = {"tid": tid(rng), **t}
        hist_recs.append({"task": t, "answer": g["answer"](t)})

    incoming, comp = [], {}
    for base in rng.sample(history[:n_hist], n_hist):
        n_dup = sum(k == "dup" for k in comp.values())
        if len(comp) == N_DUP + N_HN:
            break
        kind_ = "dup" if n_dup < N_DUP else "hard_negative"
        t = dup(base) if kind_ == "dup" else hard_negative(base)
        if t is None:
            continue
        t = {"tid": tid(rng), **t}
        incoming.append(t)
        comp[t["tid"]] = kind_
    novel = [{"tid": tid(rng), **unique_make(seen)} for _ in range(N_NOVEL)]
    for t in novel:
        incoming.append(t)
        comp[t["tid"]] = "novel"
    rng.shuffle(incoming)
    for base in rng.sample(novel, N_REPEAT):                   # repeats go after their original
        t = {"tid": tid(rng), **dup({k: v for k, v in base.items() if k != "tid"})}
        pos = incoming.index(base) + 1
        incoming.insert(rng.randrange(pos, len(incoming) + 1), t)
        comp[t["tid"]] = "repeat"

    env = d / "env"
    (env / "INSTRUCTIONS.md").write_text(g["instructions"])
    (env / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in hist_recs))
    for rel, text in g["files"].items():
        p = env / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    labels = {}
    for t in incoming:
        (env / "incoming" / f"{t['tid']}.json").write_text(json.dumps(t, indent=2) + "\n")
        labels[t["tid"]] = g["answer"](t)
    (d / "hidden" / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    (d / "hidden" / "composition.json").write_text(json.dumps(comp, indent=2) + "\n")
    shutil.copy(ROOT / "verify_template.py", d / "verify.py")
    (d / "README.md").write_text(f"# {name}\n\n{g['desc']}\n\nKind: {kind}-based. See `env/INSTRUCTIONS.md`.\n")
    (d / "MANIFEST.json").write_text(json.dumps({"name": name, "kind": kind, "seed": seed,
                                                 "order": [t["tid"] for t in incoming]}, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "datasets"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=list(GENERATORS))
    a = ap.parse_args()
    for name in a.only:
        build(name, Path(a.out), a.seed)
        print("built", name)


if __name__ == "__main__":
    main()
