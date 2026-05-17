from dataclasses import dataclass
from typing import Any
import psycopg2
from psycopg2.extras import RealDictCursor


@dataclass
class ArticleDocument:
    id: int
    title: str
    link: str
    category: str
    date_published: str
    image_url: str | None
    content: str
    summary: str | None


class PostgresLoader:
    def __init__(
        self,
        host: str,
        port: int,
        database: str,
        user: str,
        password: str,
    ) -> None:
        self.connection_params = {
            "host": host,
            "port": port,
            "database": database,
            "user": user,
            "password": password,
        }

    def load_articles(self, table_name: str, limit: int | None = None) -> list[ArticleDocument]:
        query = f"""
            SELECT 
                id, title, link, category, date_published, image_url, content, summary
            FROM {table_name}
            ORDER BY date_published DESC
        """

        if limit:
            query += f" LIMIT {limit}"

        try:
            with psycopg2.connect(**self.connection_params) as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                    cursor.execute(query)
                    rows: list[dict[str, Any]] = cursor.fetchall()

            return [
                ArticleDocument(
                    id=row["id"],
                    title=row["title"],
                    link=row["link"],
                    category=row["category"],
                    date_published=str(row["date_published"]),
                    image_url=row.get("image_url"),
                    content=row["content"],
                    summary=row.get("summary"),
                )
                for row in rows
            ]

        except Exception as exc:
            raise RuntimeError(f"Lỗi khi đọc dữ liệu từ PostgreSQL: {exc}") from exc