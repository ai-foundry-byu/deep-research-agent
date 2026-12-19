"""Search X with dated results or fall back to Brave.

Set SORSA_API_KEY for metered Sorsa search. Otherwise the legacy
TWITTERAPI_IO_KEY path is used when configured. Both use the same
page budget and fall back to Brave when the selected search fails.
"""
import httpx
import os
import re

_APIIO_URL = "https://api.twitterapi.io/twitter/tweet/advanced_search"


async def twitter_search(
    query: str,
    count: int = 10,
    freshness: str = "pw",
    days: int | None = None,
) -> str:
    """Search X/Twitter for real, dated posts.

    Args:
        query: search keywords (including operators like
            from:user, OR, since_time:/until_time:)
        count: max tweets to return
        freshness: Brave recency window for the fallback path (pd/pw/pm/py/"")
        days: trailing-window in days for API searches (e.g. 90 =
            past ~3 months). Translated to a `since_time:` epoch operator and
            paginated newest-first.

    Returns:
        Formatted tweet results with author, exact date, text, URL, engagement.
    """
    if count <= 0 or not query.strip():
        return "No X/Twitter results found"
    sorsa_key = os.environ.get("SORSA_API_KEY", "").strip()
    if sorsa_key:
        try:
            return await _twitter_via_search(query, count, days, sorsa_key, sorsa=True)
        except Exception:
            brave = await _twitter_via_brave(query, count, freshness)
            return f"(Sorsa search failed — fell back to Brave)\n\n{brave}"

    apiio_key = os.environ.get("TWITTERAPI_IO_KEY")
    if apiio_key:
        try:
            return await _twitter_via_search(query, count, days, apiio_key)
        except Exception as e:
            brave = await _twitter_via_brave(query, count, freshness)
            return f"(twitterapi.io failed: {str(e)[:120]} — fell back to Brave)\n\n{brave}"

    return await _twitter_via_brave(query, count, freshness)


async def _twitter_via_search(
    query: str, count: int, days: int | None, api_key: str, *, sorsa: bool = False
) -> str:
    """Fetch dated posts, keeping provider credentials and cursors separate."""
    import time

    q = query
    if days:
        since_epoch = int(time.time() - days * 86400)
        if "since_time:" not in q:
            q = f"{q} since_time:{since_epoch}"

    tweets = []
    cursor = ""
    pages = 0
    max_pages = min(10, max(1, (count // 20) + 1))  # ~20/page; bound the spend

    seen_ids = set()
    seen_cursors = set()
    async with httpx.AsyncClient(timeout=30.0) as client:
        while len(tweets) < count and pages < max_pages:
            if sorsa:
                payload = {"query": q, "order": "latest"}
                if cursor:
                    payload["next_cursor"] = cursor
                resp = await client.post(
                    "https://api.sorsa.io/v3/search-tweets",
                    headers={"ApiKey": api_key}, json=payload, follow_redirects=False,
                )
            else:
                params = {"query": q, "queryType": "Latest"}
                if cursor:
                    params["cursor"] = cursor
                resp = await client.get(_APIIO_URL, headers={"x-api-key": api_key}, params=params)
            resp.raise_for_status()
            data = resp.json()
            batch = data.get("tweets") or []
            for t in batch:
                post_id = t.get("id")
                if post_id and post_id in seen_ids:
                    continue
                if post_id:
                    seen_ids.add(post_id)
                tweets.append(t)
            pages += 1
            cursor = data.get("next_cursor")
            if not batch or not cursor or cursor in seen_cursors or (not sorsa and not data.get("has_next_page")):
                break
            seen_cursors.add(cursor)

    tweets = tweets[:count]
    if not tweets:
        return "No X/Twitter results found"

    formatted = []
    for t in tweets:
        author = (t.get("author") or {}).get("userName") or (t.get("user") or {}).get("username", "")
        date = _normalize_date(t.get("createdAt") or t.get("created_at", ""))
        likes = t.get("likeCount", t.get("likes_count", 0))
        rts = t.get("retweetCount", t.get("retweet_count", 0))
        url = t.get("url", "") or (f"https://x.com/{author}/status/{t.get('id','')}" if author else "")
        text = (t.get("text") or t.get("full_text") or "").replace("\n", " ").strip()
        entry = f"**@{author}** [{date}] ({likes} likes, {rts} reposts)\n{url}\n{text}"
        formatted.append(entry)
    return "\n\n---\n\n".join(formatted)


def _normalize_date(raw: str) -> str:
    """Normalize twitterapi.io createdAt to YYYY-MM-DD; pass through on failure."""
    if not raw:
        return "unknown date"
    from email.utils import parsedate_to_datetime
    try:
        return parsedate_to_datetime(raw).strftime("%Y-%m-%d")  # "Tue Dec 10 07:00:00 +0000 2024"
    except Exception:
        pass
    import datetime
    for fmt in ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
        except Exception:
            continue
    return raw[:10]


async def _twitter_via_brave(query: str, count: int = 10, freshness: str = "pw") -> str:
    """Zero-cred fallback: X results via Brave site filter (sparse, undated)."""
    api_key = os.environ.get("BRAVE_API_KEY")
    if not api_key:
        return (
            "Error: X/Twitter unavailable — set TWITTERAPI_IO_KEY (twitterapi.io, "
            "real tweets ~$0.15/1k) for the high-fidelity path, or BRAVE_API_KEY "
            "for the sparse fallback."
        )

    # Search both x.com and twitter.com domains
    site_query = f"(site:x.com OR site:twitter.com) {query}"

    async def _fetch(fresh: str):
        params = {"q": site_query, "count": count}
        if fresh:
            params["freshness"] = fresh
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                "https://api.search.brave.com/res/v1/web/search",
                headers={"X-Subscription-Token": api_key},
                params=params,
            )
            response.raise_for_status()
            return response.json().get("web", {}).get("results", [])

    try:
        web_results = await _fetch(freshness)
        # Brave's x.com index is sparse; a tight window can yield nothing.
        # Degrade gracefully to the unfiltered query rather than returning empty.
        if not web_results and freshness:
            web_results = await _fetch("")
        if not web_results:
            return "No X/Twitter results found"

        formatted = []
        for r in web_results:
            url = r.get("url", "")
            title = r.get("title", "No title")
            description = r.get("description", "")
            age = r.get("age", "")

            # Extract author from URL pattern: x.com/<username>/status/...
            author = _extract_author(url)
            # Extract engagement hints from description if available
            engagement = _extract_engagement(description)

            entry = f"**@{author}**" if author else f"**{title}**"
            if age:
                entry += f" ({age})"
            entry += f"\n{url}"
            entry += f"\n{description}"
            if engagement:
                entry += f"\nEngagement: {engagement}"

            formatted.append(entry)

        return "\n\n---\n\n".join(formatted)

    except Exception as e:
        return f"Error searching X/Twitter: {str(e)}"


def _extract_author(url: str) -> str:
    """Extract username from x.com or twitter.com URL."""
    match = re.search(r'(?:x\.com|twitter\.com)/([A-Za-z0-9_]+)(?:/|$)', url)
    if match:
        username = match.group(1)
        # Filter out non-user paths
        non_users = {"search", "explore", "hashtag", "i", "intent", "home", "settings"}
        if username.lower() not in non_users:
            return username
    return ""


def _extract_engagement(description: str) -> str:
    """Try to extract engagement metrics from search snippet."""
    metrics = []

    # Look for common patterns in search snippets
    like_match = re.search(r'(\d+(?:\.\d+)?[KMkm]?)\s*(?:likes?|hearts?)', description, re.IGNORECASE)
    rt_match = re.search(r'(\d+(?:\.\d+)?[KMkm]?)\s*(?:retweets?|reposts?|RTs?)', description, re.IGNORECASE)
    reply_match = re.search(r'(\d+(?:\.\d+)?[KMkm]?)\s*(?:replies|comments?)', description, re.IGNORECASE)

    if like_match:
        metrics.append(f"{like_match.group(1)} likes")
    if rt_match:
        metrics.append(f"{rt_match.group(1)} reposts")
    if reply_match:
        metrics.append(f"{reply_match.group(1)} replies")

    return ", ".join(metrics) if metrics else ""
