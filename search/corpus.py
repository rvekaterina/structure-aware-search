from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup, Tag

from .sources import prepare_sources
from .storage import write_json, write_rows


@dataclass(frozen=True)
class Section:
    section_id: str
    number: str
    title: str
    parent_id: str | None
    text: str


@dataclass(frozen=True)
class Link:
    source: str
    target: str
    offset: int
    label: str
    href: str


@dataclass
class Corpus:
    sections: dict[str, Section]
    links: list[Link]

    def path(self, sid: str) -> list[str]:
        names = []
        while sid:
            section = self.sections[sid]
            names.append(f"{section.number} {section.title}")
            sid = section.parent_id
        return names[::-1]


def clean(html: bytes) -> BeautifulSoup:
    soup = BeautifulSoup(html, "html.parser")
    for node in soup.select(
        "a.headerlink, script, style, aside.footnote-list, a.footnote-reference"
    ):
        node.decompose()
    for node in soup.select("p.rubric"):
        if node.get_text(strip=True) == "Footnotes":
            node.decompose()
    for term in soup.select("dt"):
        if isinstance(term.next_sibling, Tag) and term.next_sibling.name == "dd":
            term.insert_after("\n")
    return soup


def block_content(block: Tag) -> tuple[str, list[tuple]]:
    positions = {}
    parts = []
    offset = 0
    for string in block.strings:
        anchor = string.find_parent("a", href=True)
        if anchor and "reference" in anchor.get("class", []):
            positions.setdefault(id(anchor), (offset, anchor))
        parts.append(str(string))
        offset += len(string)
    raw = "".join(parts)
    left = len(raw) - len(raw.lstrip())
    links = [(max(0, pos - left), a.get_text().strip(), a["href"]) for pos, a in positions.values()]
    return raw.strip(), links


def resolve_links(pending: list[tuple], anchors: dict[str, str]) -> tuple[list[Link], Counter]:
    links, skipped = [], Counter()
    for source, offset, label, href in pending:
        url = urlsplit(href)
        file = url.path or source.split("#")[0]
        dest = file + "#" + unquote(url.fragment)
        if url.scheme or url.netloc:
            skipped["external"] += 1
        elif file not in anchors:
            skipped["outside_corpus"] += 1
        elif dest not in anchors:
            skipped["unknown_anchor"] += 1
        elif anchors[dest] == source:
            skipped["self"] += 1
        else:
            links.append(Link(source, anchors[dest], offset, label, href))
    return links, skipped


def parse_chapters(raw: Path, chapters: list[str], output: Path) -> Corpus:
    sections, anchors = {}, {}
    pending, blocks = [], []
    for file in chapters:
        soup = clean((raw / "reference" / file).read_bytes())
        for node in soup.select("section"):
            sid = file + "#" + node["id"]
            parent = node.find_parent("section")
            parent_id = file + "#" + parent["id"] if parent else None
            if sid in sections:
                raise ValueError(f"Duplicate ID {sid}")
            if not parent:
                anchors[file] = anchors[file + "#"] = sid
            anchors[sid] = sid
            for el in node.select("[id]"):
                if el.name != "section" and el.find_parent("section") is node:
                    anchors[file + "#" + el["id"]] = sid

            own = []
            offset = 0
            seen_child = False
            for block in node.find_all(recursive=False):
                if block.name == "section":
                    seen_child = True
                    continue
                text, links = block_content(block)
                if not text:
                    continue
                if seen_child:
                    raise ValueError(f"Unexpected text after subsection of {sid}")
                blocks.append(
                    {"section_id": sid, "tag": block.name, "offset": offset, "text": text}
                )
                pending.extend((sid, offset + pos, label, href) for pos, label, href in links)
                own.append(text)
                offset += len(text) + 1
            number, title = own[0].split(". ", 1)
            sections[sid] = Section(sid, number, title, parent_id, "\n".join(own))
    links, skipped = resolve_links(pending, anchors)
    corpus = Corpus(sections, links)
    write_rows(output / "blocks.jsonl", blocks)
    write_rows(output / "sections.jsonl", (asdict(s) for s in sections.values()))
    write_rows(output / "references.jsonl", (asdict(link) for link in links))
    write_json(
        output / "parsing.json",
        {"sections": len(sections), "links": len(links), "skipped": skipped},
    )
    return corpus


def verify_toc(corpus: Corpus, toc: Path, chapters: list[str]) -> None:
    soup = BeautifulSoup(toc.read_bytes(), "html.parser")
    expected = []
    for a in soup.select("li[class^=toctree-l] > a[href^='reference/']"):
        href = a["href"].removeprefix("reference/")
        if href.split("#")[0] in chapters and a.get_text()[:1].isdigit():
            depth = int(a.parent["class"][0].split("-l")[-1]) - 1
            expected.append((href, " ".join(a.get_text().split()), depth))
    if len(expected) != 127 or len(corpus.sections) != len(expected):
        raise ValueError(
            f"Expected 127 sections, found {len(corpus.sections)} and {len(expected)} in TOC"
        )
    for section, (href, heading, depth) in zip(corpus.sections.values(), expected, strict=True):
        sid = section.section_id
        actual = sid if section.parent_id else sid.split("#")[0]
        title = " ".join(f"{section.number}. {section.title}".split())
        if (actual, title, len(corpus.path(sid))) != (href, heading, depth):
            raise ValueError(f"TOC mismatch: {sid}, {title!r}, expected {href}, {heading!r}")
        if (
            section.parent_id
            and corpus.sections[section.parent_id].number != section.number.rsplit(".", 1)[0]
        ):
            raise ValueError(f"Wrong parent for {sid}")


def build_corpus(cache: Path) -> Corpus:
    raw = cache / "raw"
    spec = prepare_sources(raw)
    corpus = parse_chapters(raw, spec["chapters"], cache / "parsed")
    verify_toc(corpus, raw / "contents.html", spec["chapters"])
    return corpus
