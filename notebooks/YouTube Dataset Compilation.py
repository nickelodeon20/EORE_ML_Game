"""Download comments for a YouTube video and save them as a CSV dataset."""

import argparse
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "youtube_comments.csv"
OUTPUT_COLUMNS = ["author", "text", "likes", "published", "is_reply"]


def extract_video_id(url):
    """Extract and validate a YouTube video ID from a supported URL."""
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()

    if hostname == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    elif hostname == "youtube.com" or hostname.endswith(".youtube.com"):
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            path_parts = parsed.path.strip("/").split("/")
            video_id = (
                path_parts[1]
                if len(path_parts) > 1
                and path_parts[0] in {"embed", "shorts", "live"}
                else None
            )
    else:
        video_id = None

    if not video_id or re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id) is None:
        raise ValueError(f"Could not extract a valid YouTube video ID from {url!r}.")
    return video_id


def get_youtube_service():
    """Create the YouTube API client using YOUTUBE_API_KEY from the environment."""
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set the YOUTUBE_API_KEY environment variable before fetching comments."
        )

    try:
        from googleapiclient.discovery import build
    except ImportError as error:
        raise ImportError(
            "YouTube comment retrieval requires google-api-python-client. "
            "Install it in the active Python environment."
        ) from error

    return build("youtube", "v3", developerKey=api_key)


def _comment_record(comment, is_reply):
    snippet = comment["snippet"]
    return {
        "author": snippet["authorDisplayName"],
        "text": snippet.get("textOriginal") or snippet.get("textDisplay", ""),
        "likes": snippet.get("likeCount", 0),
        "published": snippet["publishedAt"],
        "is_reply": is_reply,
    }


def _fetch_all_replies(youtube, parent_id):
    replies = []
    request = youtube.comments().list(
        part="snippet",
        parentId=parent_id,
        maxResults=100,
        textFormat="plainText",
    )
    while request:
        response = request.execute()
        replies.extend(
            _comment_record(reply, is_reply=True)
            for reply in response.get("items", [])
        )
        request = youtube.comments().list_next(request, response)
    return replies


def fetch_all_comments(video_id, youtube=None):
    """Fetch top-level comments and replies, following all API result pages."""
    youtube = youtube or get_youtube_service()
    comments = []
    request = youtube.commentThreads().list(
        part="snippet,replies",
        videoId=video_id,
        maxResults=100,
        textFormat="plainText",
    )
    while request:
        response = request.execute()
        for thread in response.get("items", []):
            snippet = thread["snippet"]
            top_level = snippet["topLevelComment"]
            comments.append(_comment_record(top_level, is_reply=False))

            total_replies = snippet.get("totalReplyCount", 0)
            inline_replies = thread.get("replies", {}).get("comments", [])
            if total_replies > len(inline_replies):
                comments.extend(_fetch_all_replies(youtube, top_level["id"]))
            else:
                comments.extend(
                    _comment_record(reply, is_reply=True)
                    for reply in inline_replies
                )
        request = youtube.commentThreads().list_next(request, response)
    return comments


def fetch_comments_for_video(
    url,
    min_likes=0,
    min_rows=0,
    output_path=DEFAULT_OUTPUT,
    youtube=None,
):
    """Fetch, optionally filter, and export a video's comments."""
    if min_likes < 0:
        raise ValueError("min_likes cannot be negative.")
    if min_rows < 0:
        raise ValueError("min_rows cannot be negative.")

    video_id = extract_video_id(url)
    comments = fetch_all_comments(video_id, youtube=youtube)
    filtered_comments = [
        comment for comment in comments if comment["likes"] >= min_likes
    ]
    if len(filtered_comments) < min_rows:
        raise ValueError(
            f"Only {len(filtered_comments)} comments meet the filters; "
            f"{min_rows} are required. No CSV was written."
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filtered_comments, columns=OUTPUT_COLUMNS).to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )
    print(f"Saved {len(filtered_comments)} comments to {output_path}.")
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("--min-likes", type=int, default=0)
    parser.add_argument("--min-rows", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"CSV destination (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args(argv)
    fetch_comments_for_video(
        args.url,
        min_likes=args.min_likes,
        min_rows=args.min_rows,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    main()
