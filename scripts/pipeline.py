from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import feedparser
import httpx
import yaml
from dateutil import parser as date_parser

from notion_client import NotionClient


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    filtered_q = [
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in {"fbclid", "gclid", "ref"}
    ]
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), urlencode(filtered_q), ""))


def article_id(norm_url: str) -> str:
    return hashlib.sha256(norm_url.encode("utf-8")).hexdigest()[:16]


def parse_published(entry: dict) -> dt.datetime | None:
    raw = entry.get("published") or entry.get("updated")
    if not raw:
        return None
    try:
        parsed = date_parser.parse(raw)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)
    except Exception:
        return None


def call_llm_json(model: str, system_prompt: str, user_payload: dict) -> dict:
    api_key = os.environ["LLM_API_KEY"].strip()
    model_name = model.strip().removeprefix("models/")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"

    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [
            {
                "role": "user",
                "parts": [{"text": json.dumps(user_payload, ensure_ascii=False)}],
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    with httpx.Client(timeout=90.0) as client:
        resp = client.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=body,
        )
        if resp.is_error:
            raise RuntimeError(f"Gemini HTTP {resp.status_code} at {url}: {resp.text[:400]}")
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)



def update_profiles_from_feedback(notion: NotionClient, model_strong: str, today_str: str) -> list[dict]:
    profiles = notion.fetch_interest_profiles()
    feedback = notion.fetch_unlearned_interested_articles()
    if not feedback or not profiles:
        return profiles

    system_prompt = (
        "あなたはAI/DS関心プロファイルの更新器です。入力されたフィードバック記事に基づき、"
        "各トピックのWeight更新量（-0.15〜+0.15の範囲）とRecentNotesを提案してください。"
        "出力はJSON: {\"updates\": [{\"topic\": str, \"delta\": float, \"notes\": str}]}"
    )
    res = call_llm_json(model_strong, system_prompt, {"profiles": profiles, "feedback": feedback})
    by_topic = {p["topic"]: p for p in profiles}

    for upd in res.get("updates", []):
        p = by_topic.get(upd.get("topic", ""))
        if not p:
            continue
        delta = max(-0.15, min(0.15, float(upd.get("delta", 0.0))))
        new_weight = p["weight"] + delta
        notes = upd.get("notes") or p["recent_notes"]
        notion.update_interest_profile(p["page_id"], new_weight, notes, today_str)
        p["weight"] = max(0.1, min(1.0, round(new_weight, 3)))
        p["recent_notes"] = notes

    notion.mark_articles_learned([item["page_id"] for item in feedback])
    return profiles


def collect_articles(sources_path: str, days: int, seen: dict[str, str]) -> list[dict]:
    with open(sources_path, "r", encoding="utf-8") as f:
        sources = yaml.safe_load(f).get("sources", [])

    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)
    collected: list[dict] = []

    for src in sources:
        feed = feedparser.parse(src["url"])
        for entry in feed.entries:
            raw_link = entry.get("link", "")
            if not raw_link:
                continue
            norm_url = normalize_url(raw_link)
            aid = article_id(norm_url)
            if aid in seen:
                continue

            pub_dt = parse_published(entry)
            if pub_dt and pub_dt < cutoff:
                continue

            summary = re.sub(r"<[^>]+>", " ", entry.get("summary", "") or "")
            summary = re.sub(r"\s+", " ", summary).strip()[:800]
            collected.append({
                "id": aid,
                "title": (entry.get("title") or "").strip(),
                "url": norm_url,
                "source": src["name"],
                "category": src.get("category", "AI"),
                "published_at": pub_dt.date().isoformat() if pub_dt else "",
                "excerpt": summary,
            })
    return collected


def verify_urls_against_input(items: list[dict], valid_urls: set[str]) -> list[dict]:
    verified = []
    for item in items:
        url = (item.get("url") or "").strip()
        if url not in valid_urls:
            item["url"] = ""
            item["url_status"] = "未確認"
        else:
            item["url_status"] = "verified"
        verified.append(item)
    return verified


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--state", required=True)
    args = parser.parse_args()

    model_fast = os.environ.get("LLM_MODEL_FAST", "gemini-2.5-flash")
    model_strong = os.environ.get("LLM_MODEL_STRONG", "gemini-2.5-pro")

    now_jst = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
    today_str = now_jst.date().isoformat()
    week_label = f"{now_jst.isocalendar().year}-W{now_jst.isocalendar().week:02d}"

    with open(args.state, "r", encoding="utf-8") as f:
        seen: dict[str, str] = json.load(f)

    notion = NotionClient()
    profiles = update_profiles_from_feedback(notion, model_strong, today_str)
    candidates = collect_articles(args.sources, args.days, seen)
    if not candidates:
        print("No new articles in target window.")
        return

    valid_urls = {c["url"] for c in candidates}

    select_prompt = (
        "あなたはAI/DS編集者です。入力記事からPR・まとめを除外し、関心プロファイルに基づき"
        "selected（最大8本、AI 3-5/DS 2-3目安）とcandidates（最大15本）へ分類してください。"
        "入力にないURL・日付は絶対に生成しないでください。"
        "出力JSON: {\"selected\": [{\"id\": str, \"url\": str, \"score\": float, \"topics\": [str]}], "
        "\"candidates\": [{\"id\": str, \"url\": str, \"score\": float, \"topics\": [str]}]}"
    )
    selection = call_llm_json(model_fast, select_prompt, {"profiles": profiles, "articles": candidates[:80]})

    selected_items = verify_urls_against_input(selection.get("selected", []), valid_urls)
    candidate_items = verify_urls_against_input(selection.get("candidates", []), valid_urls)

    draft_prompt = (
        "入力の厳選記事のみを根拠に、各記事の要約（1-2文）、自分にできるようになること、"
        "制約・注意点を日本語JSONで出力してください。URL・日付の捏造禁止。"
        "出力JSON: {\"items\": [{\"id\": str, \"summary\": str, \"action\": str, \"risk\": str}]}"
    )
    by_id = {c["id"]: c for c in candidates}
    selected_payload = [{**by_id[s["id"]], **s} for s in selected_items if s.get("id") in by_id]
    drafts = call_llm_json(model_strong, draft_prompt, {"selected": selected_payload})
    if isinstance(drafts, dict):
        draft_items = drafts.get("items", [])
    elif isinstance(drafts, list):
        draft_items = drafts
    else:
        draft_items = []
    draft_by_id = {d["id"]: d for d in draft_items if isinstance(d, dict) and d.get("id")}


    written_ids: list[str] = []
    for s in selected_items:
        base = by_id.get(s.get("id", ""))
        if not base:
            continue
        d = draft_by_id.get(base["id"], {})
        url_label = s["url"] if s.get("url") else "未確認"
        pub_label = base["published_at"] or "未確認"
        body = (
            f"出典: {base['source']} / 公開日: {pub_label} / URL: {url_label}\n"
            f"要約: {d.get('summary', '未確認')}\n"
            f"自分にできるようになること: {d.get('action', '未確認')}\n"
            f"制約・注意点: {d.get('risk', '未確認')}"
        )
        notion.create_article_page(
            {
                "title": base["title"],
                "week": week_label,
                "category": base["category"],
                "tier": "Selected",
                "published_at": base["published_at"],
                "source": base["source"],
                "url": s.get("url", ""),
                "score": s.get("score", 0.5),
                "topics": s.get("topics", []),
            },
            body,
        )
        written_ids.append(base["id"])

    for c in candidate_items:
        base = by_id.get(c.get("id", ""))
        if not base:
            continue
        body = f"出典: {base['source']} / 公開日: {base['published_at'] or '未確認'} / URL: {c.get('url') or '未確認'}"
        notion.create_article_page(
            {
                "title": base["title"],
                "week": week_label,
                "category": base["category"],
                "tier": "Candidate",
                "published_at": base["published_at"],
                "source": base["source"],
                "url": c.get("url", ""),
                "score": c.get("score", 0.3),
                "topics": c.get("topics", []),
            },
            body,
        )
        written_ids.append(base["id"])

    for aid in written_ids:
        seen[aid] = today_str

    with open(args.state, "w", encoding="utf-8") as f:
        json.dump(seen, f, ensure_ascii=False, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
