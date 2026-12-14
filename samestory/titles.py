"""Local lookup of movie names, aliases and film series."""

import difflib
import re

import pandas as pd

SIMILAR = re.compile(
    r"^(?:(?:хочу|найди|покажи|посоветуй|мне)\s+)?"
    r"(?:(?:что то|фильмы?|кино|сериал|something|movies?)\s+)?"
    r"(?:как в|как|типа|вроде|в стиле|похож\w* на|like|similar to) (.+)$"
)


def normalize(text: str) -> str:
    """Folds punctuation, case, and the two common spellings of Russian yo."""
    return " ".join(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е")))


class Titles:
    """Looks up catalog rows without sending queries to an external API."""

    def __init__(self, films: pd.DataFrame, names: pd.DataFrame | None) -> None:
        """Maps normalized names back to the same rows as the vector index."""
        primary = pd.DataFrame(
            {"id": films.id, "title": films.title, "kind": "title"}
        )
        entries = pd.concat([primary, names], ignore_index=True)
        entries["row"] = pd.Index(films.id).get_indexer(entries.id)
        if entries.row.lt(0).any():
            raise ValueError("Title index contains unknown movie IDs")
        self.russian = (
            entries[entries.kind == "ru"].set_index("row").title.to_dict()
        )
        entries["key"] = entries.title.map(normalize).astype("string[pyarrow]")
        self.names = entries[["row", "key", "kind"]]
        self.films = films

    def _rank(self, matches: pd.DataFrame, recent: bool) -> list[int]:
        """Orders a series by release year and namesakes by popularity."""
        series = matches[matches.kind == "series"]
        if series.row.nunique() >= 2:
            rows = self.films.iloc[series.row.unique()]
            return rows.sort_values(
                ["year", "id"], ascending=[not recent, True]
            ).index.tolist()
        main = matches[matches.kind != "alias"]
        if not main.empty:
            matches = main
        rows = self.films.iloc[matches.row.unique()]
        return rows.nlargest(10, "popularity").index.tolist()

    def _closest(self, key: str) -> str | None:
        """Limits typo correction to short, nearly complete titles."""
        if not 5 <= len(key) <= 55:
            return None
        names = self.names.key
        near = names.str.startswith(key[:3]) | names.str.endswith(key[-3:])
        words = names[
            near & names.str.len().between(len(key) - 2, len(key) + 2)
        ]
        choices = [
            s
            for s in words.unique()
            if re.findall(r"\d+", s) == re.findall(r"\d+", key)
        ]
        best = difflib.get_close_matches(key, choices, n=1, cutoff=0.85)
        return best[0] if best else None

    def find(
        self, text: str, *, suggest: bool = False, recent: bool = False
    ) -> list[int]:
        """Resolves strong title matches, or broader prefixes in suggestions."""
        key = normalize(text)
        if not key or len(key) > 120:
            return []
        keys = self.names.key
        exact = self.names[keys == key]
        if not exact.empty and not suggest:
            return self._rank(exact, recent)[:10]
        year = re.fullmatch(r"(.+) ((?:18|19|20)\d\d)", key)
        if year:
            matches = self.names[keys == year[1]]
            rows = self._rank(matches, recent)
            return [r for r in rows if self.films.year.iat[r] == int(year[2])]
        prefix = self.names[keys.str.startswith(key)]
        if suggest:
            rows = self._rank(exact, recent) + self._rank(prefix, recent)
            if not rows:
                rows = self._rank(
                    self.names[keys.str.contains(key, regex=False)], recent
                )
            if rows:
                return list(dict.fromkeys(rows))[:6]
        if " " in key and len(key) >= 7:
            series = prefix[prefix.kind == "series"]
            if series.key.nunique() == 1 and series.row.nunique() > 1:
                return self._rank(series, recent)[:10]
            if len(prefix) and prefix.row.nunique() <= 20:
                return self._rank(prefix, recent)[:10]
        closest = self._closest(key)
        if closest:
            return self._rank(self.names[keys == closest], recent)[:10]
        return []
