import os
import re
from typing import Any
from urllib.parse import urlencode

from groq import Groq
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration & Secret Guardrails
# ---------------------------------------------------------------------------

LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_SCOPES = ["openid", "profile", "w_member_social"]
LINKEDIN_API_VERSION = "202610"
GROQ_MODEL = "openai/gpt-oss-120b"
MAX_CHUNK_CHARS = 2950

SYSTEM_PROMPT = """You are an expert LinkedIn SEO and inbound lead-generation copywriter.
Given a topic, write a high-performing LinkedIn post following this structure:
1. A strong 2-line keyword-rich hook designed to stop the scroll before "see more".
2. Scannable, practical insights using short paragraphs or crisp bullet points with clear takeaways.
3. A low-friction comment or DM call to action (CTA) that invites replies without sounding pushy.
4. Exactly 3 to 5 relevant hashtags at the end.

Keep the tone authoritative, practical, and easy to read on mobile. Do not wrap the entire output in code fences."""


def _clean_ascii_secret(value: Any) -> str:
    """Strip accidental non-ASCII characters (ord(ch) < 128) to prevent httpx header errors."""
    if not isinstance(value, str):
        return ""
    return "".join(ch for ch in value.strip() if ord(ch) < 128)


def get_secret(key: str) -> str:
    """Read secrets strictly from st.secrets with os.environ fallback, sanitized to ASCII."""
    raw_value: Any = ""
    try:
        if key in st.secrets:
            raw_value = st.secrets[key]
    except Exception:
        raw_value = ""

    if not raw_value:
        raw_value = os.environ.get(key, "")

    return _clean_ascii_secret(raw_value)


# ---------------------------------------------------------------------------
# Unicode Styling & LinkedIn Formatting Engine
# ---------------------------------------------------------------------------


def _map_unicode_alpha(text: str, upper_start: int, lower_start: int, digit_start: int | None = None) -> str:
    """Convert ASCII letters (and optionally digits) into a Mathematical Unicode block."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 65 <= code <= 90:  # A-Z
            out.append(chr(upper_start + (code - 65)))
        elif 97 <= code <= 122:  # a-z
            out.append(chr(lower_start + (code - 97)))
        elif digit_start is not None and 48 <= code <= 57:  # 0-9
            out.append(chr(digit_start + (code - 48)))
        else:
            out.append(ch)
    return "".join(out)


def to_sans_bold(text: str) -> str:
    # Mathematical Sans-Serif Bold: A-Z=0x1D5D4, a-z=0x1D5EE, 0-9=0x1D7EC
    return _map_unicode_alpha(text, 0x1D5D4, 0x1D5EE, 0x1D7EC)


def to_sans_italic(text: str) -> str:
    # Mathematical Sans-Serif Italic: A-Z=0x1D608, a-z=0x1D622
    return _map_unicode_alpha(text, 0x1D608, 0x1D622, None)


def to_sans_bold_italic(text: str) -> str:
    # Mathematical Sans-Serif Bold Italic: A-Z=0x1D63C, a-z=0x1D656
    return _map_unicode_alpha(text, 0x1D63C, 0x1D656, None)


def format_for_linkedin(raw_text: str) -> str:
    """Convert Markdown formatting into LinkedIn-compatible Unicode text."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove fenced code blocks (```...```) and inline backticks
    text = re.sub(r"```[^\n]*\n([\s\S]*?)```", r"\1", text)
    text = text.replace("`", "")

    # Protect https:// and http:// URLs before processing //highlighted//
    url_placeholders: dict[str, str] = {}

    def _protect_url(match: re.Match[str]) -> str:
        token = f"__LINKEDINURLTOKEN{len(url_placeholders)}__"
        url_placeholders[token] = match.group(0)
        return token

    text = re.sub(r"https?://[^\s<>\"]+", _protect_url, text)

    # Convert horizontal rules (---, ***, ___) to clean blank lines
    text = re.sub(r"(?m)^\s*(?:[-*_]){3,}\s*$", "", text)

    # Convert # headings into bold text
    text = re.sub(r"(?m)^#{1,6}\s+(.+?)\s*$", lambda m: to_sans_bold(m.group(1).strip()), text)

    # Bold italic: ***text***
    text = re.sub(r"\*\*\*([^\*\n]+?)\*\*\*", lambda m: to_sans_bold_italic(m.group(1)), text)

    # Bold: **text**, __text__, and //highlighted// (excluding URLs)
    text = re.sub(r"\*\*([^\*\n]+?)\*\*", lambda m: to_sans_bold(m.group(1)), text)
    text = re.sub(r"__([^_\n]+?)__", lambda m: to_sans_bold(m.group(1)), text)
    text = re.sub(r"(?<!:)//([^/\n]+?)//", lambda m: to_sans_bold(m.group(1)), text)

    # Italic: *text* and _text_
    text = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", lambda m: to_sans_italic(m.group(1)), text)
    text = re.sub(r"(?<!_)_([^_\n]+?)_(?!_)", lambda m: to_sans_italic(m.group(1)), text)

    # Convert Markdown bullet lines (- item or * item) into clean '• ' bullets
    text = re.sub(r"(?m)^[ \t]*[-*][ \t]+", "• ", text)

    # Restore protected URLs
    for token, original_url in url_placeholders.items():
        text = text.replace(token, original_url)

    # Collapse excessive consecutive blank lines (max 2 newlines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ---------------------------------------------------------------------------
# Post Chunking (3,000-Char LinkedIn Limit)
# ---------------------------------------------------------------------------


def _split_long_block(block: str, max_len: int) -> list[str]:
    """Split a single long paragraph along sentence boundaries, then word boundaries."""
    if len(block) <= max_len:
        return [block]

    sentences = re.split(r"(?<=[.!?])\s+", block)
    parts: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) > max_len:
            if current:
                parts.append(current.strip())
                current = ""
            words = sentence.split(" ")
            word_buf = ""
            for word in words:
                candidate = f"{word_buf} {word}".strip() if word_buf else word
                if len(candidate) <= max_len:
                    word_buf = candidate
                else:
                    if word_buf:
                        parts.append(word_buf)
                    word_buf = word[:max_len]
            if word_buf:
                current = word_buf
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_len:
            current = candidate
        else:
            if current:
                parts.append(current.strip())
            current = sentence

    if current:
        parts.append(current.strip())

    return parts


def split_into_linkedin_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Return [text] if within limit, or clean (1/N), (2/N) chunks along boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= 3000:
        return [cleaned]

    # Reserve room for a suffix like "\n\n(10/10)"
    effective_limit = max(200, max_chars - 12)
    paragraphs = cleaned.split("\n\n")
    raw_chunks: list[str] = []
    buffer = ""

    for para in paragraphs:
        sub_parts = _split_long_block(para.strip(), effective_limit)
        for part in sub_parts:
            if not part:
                continue
            candidate = f"{buffer}\n\n{part}" if buffer else part
            if len(candidate) <= effective_limit:
                buffer = candidate
            else:
                if buffer:
                    raw_chunks.append(buffer)
                buffer = part

    if buffer:
        raw_chunks.append(buffer)

    total = len(raw_chunks)
    if total <= 1:
        return raw_chunks

    return [f"{chunk}\n\n({idx}/{total})" for idx, chunk in enumerate(raw_chunks, start=1)]


# ---------------------------------------------------------------------------
# Groq Generation & LinkedIn OAuth / REST API Helpers
# ---------------------------------------------------------------------------


def generate_linkedin_draft(topic: str, groq_api_key: str) -> str:
    client = Groq(api_key=groq_api_key)
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.7,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Write a LinkedIn post about: {topic.strip()}"},
        ],
    )
    content = completion.choices[0].message.content or ""
    return format_for_linkedin(content)


def build_linkedin_auth_url(client_id: str, redirect_uri: str, state: str) -> str:
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "scope": " ".join(LINKEDIN_SCOPES),
    }
    return f"{LINKEDIN_AUTH_URL}?{urlencode(params)}"


def exchange_code_for_profile(
    code: str, client_id: str, client_secret: str, redirect_uri: str
) -> dict[str, str]:
    token_resp = requests.post(
        LINKEDIN_TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": client_id,
            "client_secret": client_secret,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=20,
    )
    if not token_resp.ok:
        raise RuntimeError(
            f"OAuth token exchange failed ({token_resp.status_code}): {token_resp.text}"
        )

    token_data = token_resp.json()
    access_token = _clean_ascii_secret(token_data.get("access_token", ""))
    if not access_token:
        raise RuntimeError(f"OAuth token response missing access_token: {token_data}")

    userinfo_resp = requests.get(
        LINKEDIN_USERINFO_URL,
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=20,
    )
    if not userinfo_resp.ok:
        raise RuntimeError(
            f"UserInfo fetch failed ({userinfo_resp.status_code}): {userinfo_resp.text}"
        )

    userinfo = userinfo_resp.json()
    sub = _clean_ascii_secret(userinfo.get("sub", ""))
    if not sub:
        raise RuntimeError(f"UserInfo response missing 'sub': {userinfo}")

    display_name = (
        userinfo.get("name")
        or " ".join(
            p for p in [userinfo.get("given_name", ""), userinfo.get("family_name", "")] if p
        )
        or "LinkedIn Member"
    )

    return {
        "access_token": access_token,
        "sub": sub,
        "author_urn": f"urn:li:person:{sub}",
        "name": str(display_name),
    }


def publish_to_linkedin(access_token: str, author_urn: str, post_text: str) -> list[dict[str, Any]]:
    chunks = split_into_linkedin_chunks(post_text)
    if not chunks:
        raise ValueError("Post text is empty.")

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Linkedin-Version": LINKEDIN_API_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }

    results: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks, start=1):
        payload = {
            "author": author_urn,
            "commentary": chunk,
            "visibility": "PUBLIC",
            "distribution": {
                "feedDistribution": "MAIN_FEED",
                "targetEntities": [],
                "thirdPartyDistributionChannels": [],
            },
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }

        resp = requests.post(
            LINKEDIN_POSTS_URL,
            headers=headers,
            json=payload,
            timeout=20,
        )
        if not resp.ok:
            raise RuntimeError(
                f"Chunk {index}/{len(chunks)} failed ({resp.status_code}): {resp.text}"
            )

        post_id = resp.headers.get("x-restli-id") or resp.headers.get("X-RestLi-Id") or ""
        results.append(
            {
                "chunk_index": index,
                "total_chunks": len(chunks),
                "status_code": resp.status_code,
                "post_id": post_id,
            }
        )

    return results


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "li_connected": False,
        "li_access_token": "",
        "li_sub": "",
        "li_author_urn": "",
        "li_name": "",
        "oauth_state": "linkedin_post_agent_state",
        "oauth_error": "",
        "draft_text": "",
        "last_topic": "",
        "publish_results": [],
        "publish_error": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def handle_oauth_callback(client_id: str, client_secret: str, redirect_uri: str) -> None:
    params = st.query_params
    if "error" in params:
        err_desc = params.get("error_description", params.get("error", "Authorization denied"))
        st.session_state.oauth_error = f"LinkedIn OAuth error: {err_desc}"
        st.query_params.clear()
        return

    code = params.get("code")
    if code and not st.session_state.li_connected:
        try:
            profile = exchange_code_for_profile(
                code=str(code),
                client_id=client_id,
                client_secret=client_secret,
                redirect_uri=redirect_uri,
            )
            st.session_state.li_access_token = profile["access_token"]
            st.session_state.li_sub = profile["sub"]
            st.session_state.li_author_urn = profile["author_urn"]
            st.session_state.li_name = profile["name"]
            st.session_state.li_connected = True
            st.session_state.oauth_error = ""
        except Exception as exc:
            st.session_state.oauth_error = str(exc)
        finally:
            st.query_params.clear()
            st.rerun()


def render_top_connection_bar(client_id: str, client_secret: str, redirect_uri: str) -> None:
    if st.session_state.li_connected:
        col_status, col_action = st.columns([5, 1], vertical_alignment="center")
        with col_status:
            st.success(f"Connected to LinkedIn as {st.session_state.li_name}")
        with col_action:
            if st.button("Disconnect", use_container_width=True):
                st.session_state.li_connected = False
                st.session_state.li_access_token = ""
                st.session_state.li_sub = ""
                st.session_state.li_author_urn = ""
                st.session_state.li_name = ""
                st.session_state.publish_results = []
                st.session_state.publish_error = ""
                st.rerun()
    else:
        missing = [
            name
            for name, val in [
                ("LINKEDIN_CLIENT_ID", client_id),
                ("LINKEDIN_CLIENT_SECRET", client_secret),
                ("LINKEDIN_REDIRECT_URI", redirect_uri),
            ]
            if not val
        ]
        if missing:
            st.warning(
                "App configuration incomplete. Please set: " + ", ".join(missing)
            )
            return

        auth_url = build_linkedin_auth_url(
            client_id=client_id,
            redirect_uri=redirect_uri,
            state=st.session_state.oauth_state,
        )
        st.link_button(
            "Connect LinkedIn (Sign in with Google)",
            url=auth_url,
            use_container_width=True,
        )
        st.caption(
            'Tip: You can choose **"Sign in with Google"** on LinkedIn\'s login screen.'
        )

    if st.session_state.oauth_error:
        st.error(st.session_state.oauth_error)


def main() -> None:
    st.set_page_config(page_title="LinkedIn Post Agent", page_icon="💼", layout="centered")
    init_session_state()

    groq_api_key = get_secret("GROQ_API_KEY")
    client_id = get_secret("LINKEDIN_CLIENT_ID")
    client_secret = get_secret("LINKEDIN_CLIENT_SECRET")
    redirect_uri = get_secret("LINKEDIN_REDIRECT_URI")

    handle_oauth_callback(
        client_id=client_id,
        client_secret=client_secret,
        redirect_uri=redirect_uri,
    )

    st.title("LinkedIn Post Agent")
    render_top_connection_bar(
        client_id=client_id,
        client_secret=client_secret,
        redirect_uri=redirect_uri,
    )

    st.divider()

    topic = st.text_input("Enter your topic", placeholder="e.g., How B2B teams turn case studies into inbound leads")
    generate_clicked = st.button(
        "Generate LinkedIn Post",
        type="primary",
        use_container_width=True,
    )

    if generate_clicked:
        st.session_state.publish_results = []
        st.session_state.publish_error = ""
        if not topic.strip():
            st.error("Please enter a topic before generating a post.")
        elif not groq_api_key:
            st.error("GROQ_API_KEY is not configured in secrets or environment variables.")
        else:
            with st.spinner("Generating and formatting your LinkedIn post..."):
                try:
                    formatted_post = generate_linkedin_draft(
                        topic=topic,
                        groq_api_key=groq_api_key,
                    )
                    st.session_state.draft_text = formatted_post
                    st.session_state.last_topic = topic.strip()
                except Exception as exc:
                    st.error(f"Failed to generate post: {exc}")

    if st.session_state.draft_text or st.session_state.last_topic:
        edited_text = st.text_area(
            "Formatted LinkedIn Draft",
            value=st.session_state.draft_text,
            height=300,
            key="linkedin_draft_editor",
        )
        st.session_state.draft_text = edited_text

        char_count = len(edited_text)
        planned_chunks = split_into_linkedin_chunks(edited_text)
        chunk_label = (
            f"1 single post (≤ 3,000 chars)"
            if len(planned_chunks) <= 1
            else f"{len(planned_chunks)} sequential posts ((1/{len(planned_chunks)}) …)"
        )
        st.caption(f"Characters: **{char_count:,}** | Publishing mode: **{chunk_label}**")

        publish_clicked = st.button(
            "Publish to LinkedIn",
            type="primary",
            disabled=not st.session_state.li_connected or not edited_text.strip(),
            use_container_width=True,
        )

        if not st.session_state.li_connected:
            st.caption("Connect your LinkedIn account above to enable one-click publishing.")

        if publish_clicked:
            with st.spinner("Publishing to LinkedIn..."):
                try:
                    results = publish_to_linkedin(
                        access_token=st.session_state.li_access_token,
                        author_urn=st.session_state.li_author_urn,
                        post_text=edited_text,
                    )
                    st.session_state.publish_results = results
                    st.session_state.publish_error = ""
                except Exception as exc:
                    st.session_state.publish_error = str(exc)

    if st.session_state.publish_error:
        st.error(st.session_state.publish_error)

    if st.session_state.publish_results:
        st.success("Published successfully to LinkedIn!")
        for item in st.session_state.publish_results:
            st.write(
                f"• Part {item['chunk_index']}/{item['total_chunks']} — "
                f"HTTP {item['status_code']}"
                + (f" — ID: `{item['post_id']}`" if item["post_id"] else "")
            )


if __name__ == "__main__":
    main()
