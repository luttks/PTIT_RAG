import re
from typing import Any

from src.postgres_loader import ArticleDocument


def clean_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("[BODY]", "")

    text = re.sub(r"\[IMAGES\].*?\[/IMAGES\]", "", text, flags=re.DOTALL)
    text = re.sub(r"\[ATTACHMENTS\].*?\[/ATTACHMENTS\]", "", text, flags=re.DOTALL)

    text = re.sub(r"\[IMAGE\].*", "", text)
    text = re.sub(r"\[PDF\].*", "", text)

    text = re.sub(r"\[/?LIST.*?\]", "", text)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def article_to_document(article: ArticleDocument) -> dict[str, Any]:
    clean_content = clean_text(article.content)

    text = f"""# {article.title}

Danh mục: {article.category}
Ngày đăng: {article.date_published}
Tóm tắt: {article.summary or ""}

{clean_content}
""".strip()

    return {
        "text": text,
        "metadata": {
            "id": article.id,
            "title": article.title,
            "link": article.link,
            "category": article.category,
            "date_published": article.date_published,
            "image_url": article.image_url,
        },
    }


def articles_to_documents(articles: list[ArticleDocument]) -> list[dict[str, Any]]:
    return [article_to_document(article) for article in articles]