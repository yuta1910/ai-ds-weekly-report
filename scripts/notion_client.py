from __future__ import annotations
import os
from typing import Any
import httpx


class NotionClient:
    def __init__(self) -> None:
        self.token = os.environ["NOTION_TOKEN"]
        self.articles_db_id = os.environ["NOTION_ARTICLES_DB_ID"]
        self.profile_db_id = os.environ["NOTION_PROFILE_DB_ID"]
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "Notion-Version": "2022-06-28",
            "Content-Type": "application/json",
        }

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"https://api.notion.com/v1{path}"
        with httpx.Client(timeout=30.0) as client:
            resp = client.request(method, url, headers=self.headers, json=payload)
            resp.raise_for_status()
            return resp.json()

    def fetch_unlearned_interested_articles(self) -> list[dict[str, Any]]:
        payload = {
            "filter": {
                "and": [
                    {"property": "Interested", "checkbox": {"equals": True}},
                    {"property": "Learned", "checkbox": {"equals": False}},
                ]
            },
            "page_size": 50,
        }
        data = self._request("POST", f"/databases/{self.articles_db_id}/query", payload)
        results = []
        for page in data.get("results", []):
            props = page.get("properties", {})
            title_items = props.get("Title", {}).get("title", [])
            title = "".join(t.get("plain_text", "") for t in title_items)
            topics = [t.get("name", "") for t in props.get("Topics", {}).get("multi_select", [])]
            url = props.get("URL", {}).get("url") or ""
            results.append({"page_id": page["id"], "title": title, "topics": topics, "url": url})
        return results

    def mark_articles_learned(self, page_ids: list[str]) -> None:
        for page_id in page_ids:
            self._request(
                "PATCH",
                f"/pages/{page_id}",
                {"properties": {"Learned": {"checkbox": True}}},
            )

    def fetch_interest_profiles(self) -> list[dict[str, Any]]:
        data = self._request("POST", f"/databases/{self.profile_db_id}/query", {"page_size": 100})
        profiles = []
        for page in data.get("results", []):
            props = page.get("properties", {})
            topic_items = props.get("Topic", {}).get("title", [])
            topic = "".join(t.get("plain_text", "") for t in topic_items)
            weight = props.get("Weight", {}).get("number")
            if weight is None:
                weight = 0.5
            notes_items = props.get("RecentNotes", {}).get("rich_text", [])
            notes = "".join(t.get("plain_text", "") for t in notes_items)
            profiles.append({
                "page_id": page["id"],
                "topic": topic,
                "weight": float(weight),
                "recent_notes": notes,
            })
        return profiles

    def update_interest_profile(self, page_id: str, weight: float, notes: str, updated_at: str) -> None:
        clamped = max(0.1, min(1.0, round(weight, 3)))
        payload = {
            "properties": {
                "Weight": {"number": clamped},
                "RecentNotes": {"rich_text": [{"text": {"content": notes[:1900]}}]},
                "UpdatedAt": {"date": {"start": updated_at}},
            }
        }
        self._request("PATCH", f"/pages/{page_id}", payload)

    def create_article_page(self, record: dict[str, Any], markdown_body: str) -> str:
        props: dict[str, Any] = {
            "Title": {"title": [{"text": {"content": record["title"][:200]}}]},
            "Week": {"select": {"name": record["week"]}},
            "Category": {"select": {"name": record["category"]}},
            "Tier": {"select": {"name": record["tier"]}},
            "Source": {"rich_text": [{"text": {"content": record["source"][:200]}}]},
            "Score": {"number": round(float(record["score"]), 3)},
            "Topics": {"multi_select": [{"name": t} for t in record.get("topics", [])[:5]]},
            "Interested": {"checkbox": False},
            "Learned": {"checkbox": False},
            "Status": {"select": {"name": "Unread"}},
        }
        if record.get("url"):
            props["URL"] = {"url": record["url"]}
        if record.get("published_at"):
            props["PublishedAt"] = {"date": {"start": record["published_at"][:10]}}

        chunks = [markdown_body[i : i + 1900] for i in range(0, len(markdown_body), 1900)] or [""]
        children = [
            {
                "object": "block",
                "type": "paragraph",
                "paragraph": {"rich_text": [{"text": {"content": chunk}}]},
            }
            for chunk in chunks[:20]
        ]
        created = self._request(
            "POST",
            "/pages",
            {"parent": {"database_id": self.articles_db_id}, "properties": props, "children": children},
        )
        return created["id"]
