# scripts/build_dataset.py
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.paths import PROCESSED_DIR, RAW_DIR, SPLITS_DIR  

VALID_EVENT_TYPES = {
    "alliance",
    "combat",
    "conspiracy",
    "negotiation",
    "loyalty",
    "betrayal",
    "crisis",
    "military_strategy",
    "political_decision",
    "rescue",
}

RELATION_TAG_POOL = [
    "兄弟忠义", "核心团队", "武将扬名", "战役胜利", "战役惨败",
    "绝境被困", "绝境脱险", "奇谋妙计", "天象谋略", "火攻之计",
    "水攻之计", "联盟组建", "政治定策", "君臣忠义", "谋士矛盾",
    "嫉妒构陷", "诈降计", "背信夺地", "军师归位", "战略抉择",
    "托孤辅主", "军法处置", "挟天子", "兵败逃亡", "战斗挫败",
    "斩将破敌", "救主脱险", "后方安定", "军心涣散", "谋反被杀",
    "求贤访才", "叛首归降", "围点打援", "单骑救主", "疑兵之计",
]

def load_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text[0] == "[":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"{path} is not a JSON array")
        return data
    rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if not line:
            continue
        rows.append(json.loads(line))
    return rows

def load_events(path: Path) -> List[Dict[str, Any]]:
    events = load_json_or_jsonl(path)
    normalized: List[Dict[str, Any]] = []

    for row in events:
        event_id = str(row["event_id"]).strip()
        chapter = int(row["chapter"])
        event_text = str(row["event"]).strip()
        cause = str(row["cause"]).strip()
        result = str(row["result"]).strip()
        event_type = str(row["event_type"]).strip()
        characters = [str(x).strip() for x in row.get("characters", [])]
        relation_tags = [str(x).strip() for x in row.get("relation_tags", [])]

        if event_type not in VALID_EVENT_TYPES:
            raise ValueError(f"Invalid event_type in {event_id}: {event_type}")

        if not event_id.startswith("E") or not event_id[1:].isdigit():
            raise ValueError(f"Invalid event_id format in {event_id}")

        normalized.append({
            "event_id": event_id,
            "chapter": chapter,
            "event": event_text,
            "characters": characters,
            "event_type": event_type,
            "cause": cause,
            "result": result,
            "relation_tags": relation_tags,
        })

    normalized.sort(key=lambda x: (x["chapter"], event_num(x["event_id"])))
    return normalized

def load_evidence_map(path: Path) -> Dict[str, Dict[str, str]]:
    evidence: Dict[str, Dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"event_id", "chapter", "source_name", "evidence_text"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"{path} must contain columns: {sorted(required)}")

        for row in reader:
            event_id = str(row["event_id"]).strip()
            evidence[event_id] = {
                "event_id": event_id,
                "chapter": str(row["chapter"]).strip(),
                "source_name": str(row["source_name"]).strip(),
                "evidence_text": str(row["evidence_text"]).strip(),
            }
    return evidence

def event_num(event_id: str) -> int:
    m = re.match(r"^E(\d{4})$", event_id)
    if not m:
        return 10**9
    return int(m.group(1))

def stable_bucket(key: str) -> int:
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 10000

def difficulty_by_length(text: str) -> str:
    n = len(text)
    if n < 18:
        return "easy"
    if n < 35:
        return "medium"
    return "hard"

def make_sample(
    *,
    sample_id: str,
    task_type: str,
    difficulty: str,
    chapter: Any,
    instruction: str,
    input_text: str,
    output_text: str,
    evidence_ids: List[str],
    source_names: List[str],
    tags: List[str] | None = None,
    rationale: str | None = None,
) -> Dict[str, Any]:
    sample = {
        "id": sample_id,
        "task_type": task_type,
        "difficulty": difficulty,
        "chapter": chapter,
        "instruction": instruction,
        "input": input_text,
        "output": output_text,
        "evidence_ids": evidence_ids,
        "source_names": source_names,
    }
    if tags:
        sample["tags"] = tags
    if rationale:
        sample["rationale"] = rationale
    return sample

def pick_source_names(evidence_map: Dict[str, Dict[str, str]], event_ids: List[str]) -> List[str]:
    names = []
    for eid in event_ids:
        row = evidence_map.get(eid)
        names.append(row["source_name"] if row else f"unknown:{eid}")
    return names

def generate_causal_samples(events: List[Dict[str, Any]], evidence_map: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for ev in events:
        eid = ev["event_id"]
        chapter = ev["chapter"]

        out.append(make_sample(
            sample_id=f"{eid}_CAU_1",
            task_type="causal_reasoning",
            difficulty=difficulty_by_length(ev["cause"]),
            chapter=chapter,
            instruction="请根据事件，回答它发生的直接原因。",
            input_text=f"事件：{ev['event']}",
            output_text=ev["cause"],
            evidence_ids=[eid],
            source_names=pick_source_names(evidence_map, [eid]),
            tags=[ev["event_type"]],
        ))

        out.append(make_sample(
            sample_id=f"{eid}_RES_1",
            task_type="causal_reasoning",
            difficulty=difficulty_by_length(ev["result"]),
            chapter=chapter,
            instruction="请根据事件，回答它造成的直接结果。",
            input_text=f"事件：{ev['event']}",
            output_text=ev["result"],
            evidence_ids=[eid],
            source_names=pick_source_names(evidence_map, [eid]),
            tags=[ev["event_type"]],
        ))
    return out

def generate_relation_samples(events: List[Dict[str, Any]], evidence_map: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for ev in events:
        eid = ev["event_id"]
        relation_tags = ev.get("relation_tags", [])
        if not relation_tags:
            continue

        output_text = "，".join(relation_tags[:2]) if len(relation_tags) >= 2 else relation_tags[0]
        answer_text = f"这条事件主要体现了{output_text}。"
        out.append(make_sample(
            sample_id=f"{eid}_REL_1",
            task_type="relation_reasoning",
            difficulty="medium" if len(relation_tags) >= 2 else "easy",
            chapter=ev["chapter"],
            instruction="请根据事件，概括其最主要的逻辑关系标签。",
            input_text=f"事件：{ev['event']}",
            output_text=answer_text,
            evidence_ids=[eid],
            source_names=pick_source_names(evidence_map, [eid]),
            tags=relation_tags[:2],
            rationale="基于事件内容与关系标签直接对应。",
        ))
    return out

def generate_temporal_samples(events: List[Dict[str, Any]], evidence_map: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    by_chapter: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for ev in events:
        by_chapter[ev["chapter"]].append(ev)

    for chapter, group in by_chapter.items():
        group = sorted(group, key=lambda x: event_num(x["event_id"]))
        for i in range(len(group) - 1):
            a = group[i]
            b = group[i + 1]
            out.append(make_sample(
                sample_id=f"{a['event_id']}_{b['event_id']}_TMP_1",
                task_type="temporal_reasoning",
                difficulty="medium",
                chapter=[a["chapter"], b["chapter"]],
                instruction="请判断下面两个事件谁先发生，并说明先后顺序。",
                input_text=f"事件A：{a['event']}\n事件B：{b['event']}",
                output_text=f"事件A先发生，事件B后发生。先发生的是：{a['event']}。",
                evidence_ids=[a["event_id"], b["event_id"]],
                source_names=pick_source_names(evidence_map, [a["event_id"], b["event_id"]]),
                tags=["时序推理"],
            ))
    return out

def shared_characters(a: Dict[str, Any], b: Dict[str, Any]) -> List[str]:
    set_a = set(a.get("characters", []))
    set_b = set(b.get("characters", []))
    return sorted(list(set_a & set_b))

def generate_multihop_samples(events: List[Dict[str, Any]], evidence_map: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    by_char: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for ev in events:
        for ch in ev.get("characters", []):
            by_char[ch].append(ev)

    used_pairs = set()
    for ch, group in by_char.items():
        group = sorted(group, key=lambda x: (x["chapter"], event_num(x["event_id"])))
        for i in range(len(group) - 1):
            a = group[i]
            b = group[i + 1]
            if a["event_id"] == b["event_id"]:
                continue
            pair_key = tuple(sorted([a["event_id"], b["event_id"]]))
            if pair_key in used_pairs:
                continue
            used_pairs.add(pair_key)

            out.append(make_sample(
                sample_id=f"{pair_key[0]}_{pair_key[1]}_MH_1",
                task_type="multi_hop_reasoning",
                difficulty="hard",
                chapter=[a["chapter"], b["chapter"]],
                instruction="请结合两个事件，概括人物从前一事件到后一事件的行动逻辑。",
                input_text=f"事件A：{a['event']}\n事件B：{b['event']}",
                output_text=f"先有“{a['event']}”，随后因为“{b['cause']}”，所以出现“{b['event']}”。",
                evidence_ids=[a["event_id"], b["event_id"]],
                source_names=pick_source_names(evidence_map, [a["event_id"], b["event_id"]]),
                tags=["多跳推理", "因果链"],
                rationale=f"前后事件共享人物 {ch}，可形成简单因果链。",
            ))
    return out

def deduplicate(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for s in samples:
        key = (s["task_type"], tuple(s["evidence_ids"]), s["instruction"], s["input"], s["output"])
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out

def split_samples(samples: List[Dict[str, Any]], train_ratio: float, valid_ratio: float, seed: int = 42):
    rng = random.Random(seed)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for s in samples:
        key = "|".join(sorted(s["evidence_ids"]))
        grouped[key].append(s)

    keys = list(grouped.keys())
    rng.shuffle(keys)

    train, valid, test = [], [], []
    for key in keys:
        bucket = stable_bucket(key)
        if bucket < int(train_ratio * 10000):
            train.extend(grouped[key])
        elif bucket < int((train_ratio + valid_ratio) * 10000):
            valid.extend(grouped[key])
        else:
            test.extend(grouped[key])

    return train, valid, test

def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=str, default=str(PROCESSED_DIR / "events.jsonl"))
    parser.add_argument("--evidence_map", type=str, default=str(RAW_DIR / "evidence" / "evidence_map.csv"))
    parser.add_argument("--out_dir", type=str, default=str(SPLITS_DIR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--valid_ratio", type=float, default=0.15)
    args = parser.parse_args()

    events_path = Path(args.events)
    evidence_path = Path(args.evidence_map)
    out_dir = Path(args.out_dir)

    events = load_events(events_path)
    evidence_map = load_evidence_map(evidence_path)

    missing = [ev["event_id"] for ev in events if ev["event_id"] not in evidence_map]
    if missing:
        raise ValueError(f"Missing evidence_map rows for: {missing[:10]} ... total={len(missing)}")

    all_samples: List[Dict[str, Any]] = []
    all_samples.extend(generate_causal_samples(events, evidence_map))
    all_samples.extend(generate_relation_samples(events, evidence_map))
    all_samples.extend(generate_temporal_samples(events, evidence_map))
    all_samples.extend(generate_multihop_samples(events, evidence_map))

    all_samples = deduplicate(all_samples)

    train, valid, test = split_samples(
        all_samples,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        seed=args.seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "valid.jsonl", valid)
    write_jsonl(out_dir / "test.jsonl", test)
    write_jsonl(out_dir / "all.jsonl", all_samples)

    print("Done.")
    print(f"events: {len(events)}")
    print(f"all samples: {len(all_samples)}")
    print(f"train: {len(train)}")
    print(f"valid: {len(valid)}")
    print(f"test:  {len(test)}")

if __name__ == "__main__":
    main()