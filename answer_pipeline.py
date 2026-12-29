"""Shared retrieval and answer functions for the document Q&A project."""

import os
import re
from collections import Counter, defaultdict
from math import log

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(PROJECT_DIR, "db", "chroma_ollama_v6")
ACTIVE_DB_PATH_FILE = os.path.join(PROJECT_DIR, "db", "active_chroma_path.txt")
OLLAMA_BASE_URL = "http://localhost:11434"
EMBEDDING_MODEL = "embeddinggemma"
CHAT_MODEL = "gemma3:1b"
TOP_K = 3


def load_vector_store():
    """Open the Chroma database created by ingestion_pipeline.py."""
    active_db_path = DB_PATH
    try:
        with open(ACTIVE_DB_PATH_FILE, "r", encoding="utf-8") as pointer:
            candidate = pointer.read().strip()
        if candidate and os.path.isdir(candidate):
            active_db_path = candidate
    except OSError:
        pass

    if not os.path.isdir(active_db_path) or not os.listdir(active_db_path):
        raise FileNotFoundError(
            f"No indexed documents found at '{active_db_path}'. "
            "Run ingestion_pipeline.py first."
        )

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    return Chroma(
        persist_directory=active_db_path,
        embedding_function=embeddings,
    )


def create_chat_model():
    """Create the local Ollama chat model used to write answers."""
    return ChatOllama(
        model=CHAT_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    )


class HybridRetriever:
    """Combine Chroma semantic search with a small in-memory BM25 keyword search."""

    def __init__(self, vector_store, k1: float = 1.5, b: float = 0.75):
        self.vector_store = vector_store
        self.k1 = k1
        self.b = b
        stored = vector_store.get(include=["documents", "metadatas"])
        self.documents = [
            Document(page_content=text, metadata=metadata or {})
            for text, metadata in zip(stored.get("documents") or [], stored.get("metadatas") or [])
            if text
        ]
        self.tokenized = [self._tokens(document.page_content) for document in self.documents]
        self.lengths = [len(tokens) for tokens in self.tokenized]
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        self.document_frequency = Counter()
        for tokens in self.tokenized:
            self.document_frequency.update(set(tokens))
        self.idf = {
            term: log(1 + (len(self.documents) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in self.document_frequency.items()
        }

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.casefold())

    @staticmethod
    def _key(document) -> tuple[str, str, str]:
        metadata = document.metadata or {}
        return (
            str(metadata.get("source", "")),
            str(metadata.get("page", "")),
            document.page_content,
        )

    def _keyword_search(self, query: str, limit: int, filters: dict | None = None) -> list[Document]:
        query_terms = self._tokens(query)
        if not query_terms or not self.documents or not self.average_length:
            return []
        scores = []
        for index, tokens in enumerate(self.tokenized):
            metadata = self.documents[index].metadata or {}
            if filters and any(metadata.get(name) != value for name, value in filters.items()):
                continue
            frequencies = Counter(tokens)
            length = self.lengths[index]
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / self.average_length
                )
                score += self.idf.get(term, 0.0) * (
                    frequency * (self.k1 + 1) / denominator
                )
            if score > 0:
                scores.append((score, index))
        scores.sort(key=lambda item: item[0], reverse=True)
        return [self.documents[index] for _, index in scores[:limit]]

    def search(
        self,
        query: str,
        k: int = 3,
        candidate_k: int = 10,
        filters: dict | None = None,
        rerank_terms: list[str] | None = None,
    ) -> list[Document]:
        """Fuse semantic/keyword candidates, then rerank by query and role context."""
        search_kwargs = {"k": candidate_k}
        if filters:
            # Chroma requires multiple metadata conditions to be nested under $and.
            search_kwargs["filter"] = (
                filters
                if len(filters) == 1
                else {"$and": [{name: value} for name, value in filters.items()]}
            )
        semantic = self.vector_store.similarity_search(query, **search_kwargs)
        keyword = self._keyword_search(query, candidate_k, filters)
        candidates = {self._key(document): document for document in self.documents}
        for document in semantic + keyword:
            candidates.setdefault(self._key(document), document)

        fused = defaultdict(float)
        for ranked_documents in (semantic, keyword):
            for rank, document in enumerate(ranked_documents, start=1):
                fused[self._key(document)] += 1 / (60 + rank)
        if not fused:
            return semantic[:k]

        stop_words = {
            "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
            "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
            "or", "please", "the", "this", "to", "what", "when", "where", "which",
            "with", "you", "your",
        }
        query_terms = {term for term in self._tokens(query) if term not in stop_words}
        context_phrases = [phrase.strip() for phrase in (rerank_terms or []) if phrase.strip()]
        context_token_sets = [set(self._tokens(phrase)) for phrase in context_phrases]
        context_token_sets = [terms for terms in context_token_sets if terms]
        max_fused = max(fused.values())

        def rerank_score(key):
            document = candidates[key]
            document_tokens = set(self._tokens(document.page_content))
            query_coverage = (
                len(query_terms & document_tokens) / len(query_terms) if query_terms else 0.0
            )
            context_coverage = (
                sum(len(terms & document_tokens) / len(terms) for terms in context_token_sets)
                / len(context_token_sets)
                if context_token_sets
                else query_coverage
            )
            fused_score = fused[key] / max_fused if max_fused else 0.0
            return 0.50 * fused_score + 0.25 * query_coverage + 0.25 * context_coverage

        ranked_keys = sorted(fused, key=rerank_score, reverse=True)
        return [candidates[key] for key in ranked_keys[:k] if key in candidates]


def generate_answer(
    vector_store, chat_model, question: str, retriever: HybridRetriever | None = None,
    search_filters: dict | None = None,
) -> tuple[str, list[str]]:
    """Find relevant passages and answer using only those passages."""
    retriever = retriever or HybridRetriever(vector_store)
    documents = retriever.search(question, k=TOP_K, filters=search_filters)
    if not documents:
        return "I couldn't find any matching passages in the indexed documents.", []

    context_parts = []
    sources = []
    for document in documents:
        source = document.metadata.get("source", "unknown source")
        context_parts.append(f"Source: {source}\n{document.page_content}")
        if source not in sources:
            sources.append(source)

    prompt = f"""Answer the question using only the document passages below.
If the passages do not contain the answer, say that you could not find it in the documents.
Do not add facts from outside the passages. Cite the source filename in your answer.

Document passages:
{chr(10).join(context_parts)}

Question: {question}
Answer:"""

    response = chat_model.invoke(prompt)
    return str(response.content), sources


def _parse_skill_items(value: str) -> list[str]:
    """Split a comma- or line-separated skill list and remove duplicates."""
    items = []
    seen = set()
    for raw_item in re.split(r"[,;\n]+", value):
        item = raw_item.strip().lstrip("•-* ").strip()
        normalized = re.sub(r"[^a-z0-9]+", " ", item.casefold()).strip()
        if item and normalized and normalized not in seen:
            seen.add(normalized)
            items.append(item)
    return items


def _normalize_skill(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def analyze_skill_gap(
    vector_store,
    chat_model,
    target_role: str,
    student_skills: str,
    role_requirements: str = "",
    preferred_requirements: str = "",
    requirement_evidence: dict[str, list[str]] | None = None,
    skill_levels: dict[str, dict[str, str]] | None = None,
    retriever: HybridRetriever | None = None,
    role_key: str | None = None,
) -> tuple[str, list[str]]:
    """Compare explicit skill lists, optional proficiency ratings, and learning evidence."""
    required = _parse_skill_items(role_requirements)
    preferred = _parse_skill_items(preferred_requirements)
    required_keys = {_normalize_skill(skill) for skill in required}
    preferred = [skill for skill in preferred if _normalize_skill(skill) not in required_keys]
    current = _parse_skill_items(student_skills)
    if not required and not preferred:
        return "Enter or detect at least one required or preferred role skill to compare.", []

    normalized_current = [_normalize_skill(skill) for skill in current]
    rating_order = {"beginner": 1, "intermediate": 2, "advanced": 3}
    level_values = skill_levels or {}
    gap_reasons: dict[str, str] = {}
    unknown_levels: dict[str, str] = {}

    def compare(skill_list):
        matches = []
        gaps = []
        for skill in skill_list:
            normalized_skill = _normalize_skill(skill)
            row = level_values.get(skill, {})
            current_level = row.get("current", "Not rated")
            target_level = row.get("target", "Not specified")
            present_in_profile = any(
                normalized_skill == candidate
                or re.search(rf"(?<![a-z0-9]){re.escape(normalized_skill)}(?![a-z0-9])", candidate)
                for candidate in normalized_current
            )
            level_was_set = current_level.casefold() in rating_order
            present = present_in_profile or level_was_set

            if not present:
                gaps.append(skill)
                gap_reasons[skill] = "not listed in the student profile"
            elif target_level.casefold() in rating_order:
                if not level_was_set:
                    unknown_levels[skill] = f"listed, but level not rated (role target: {target_level})"
                elif rating_order[current_level.casefold()] < rating_order[target_level.casefold()]:
                    gaps.append(skill)
                    gap_reasons[skill] = f"current level {current_level} is below the chosen role target {target_level}"
                else:
                    matches.append(skill)
            elif level_was_set:
                matches.append(skill)
            else:
                matches.append(skill)
                unknown_levels[skill] = "listed, but level not rated"
        return matches, gaps

    required_matches, required_gaps = compare(required)
    preferred_matches, preferred_gaps = compare(preferred)
    all_gaps = required_gaps + preferred_gaps

    def format_skill(skill):
        row = level_values.get(skill, {})
        current_level = row.get("current", "Not rated")
        target_level = row.get("target", "Not specified")
        parts = [skill]
        if current_level.casefold() in rating_order:
            parts.append(f"your level: {current_level}")
        if target_level.casefold() in rating_order:
            parts.append(f"role target: {target_level}")
        if skill in gap_reasons:
            parts.append(gap_reasons[skill])
        return " — ".join([parts[0], ", ".join(parts[1:])]) if len(parts) > 1 else skill

    resource_terms = re.compile(
        r"\b(course|courses|training|tutorial|tutorials|workshop|workshops|"
        r"learning resource|learning resources|learning path|learning paths|"
        r"certification|certifications)\b",
        re.IGNORECASE,
    )
    retriever = retriever or HybridRetriever(vector_store)
    resource_evidence = []
    cited_sources = []
    seen_passages = set()
    for gap in all_gaps:
        gap_pattern = re.compile(
            rf"(?<![a-z0-9]){re.escape(_normalize_skill(gap))}(?![a-z0-9])",
            re.IGNORECASE,
        )
        query = f"{target_role} {gap} course training tutorial learning resource"
        filters = {"document_type": "learning_resource"}
        if role_key:
            filters["career_role"] = role_key
        elif "data analyst" in target_role.casefold() or "business intelligence" in target_role.casefold():
            filters["career_role"] = "data_analyst"
        for document in retriever.search(
            query, k=4, filters=filters, rerank_terms=[target_role, gap]
        ):
            content = document.page_content.strip()
            normalized_content = re.sub(r"[^a-z0-9]+", " ", content.casefold())
            if not resource_terms.search(content) or not gap_pattern.search(normalized_content):
                continue
            source = document.metadata.get("source", "unknown source")
            page = document.metadata.get("page")
            label = f"{source}, page {page + 1}" if isinstance(page, int) else source
            key = (label, gap, content)
            if key in seen_passages:
                continue
            seen_passages.add(key)
            if label not in cited_sources:
                cited_sources.append(label)
            excerpt = " ".join(content.split())
            resource_evidence.append(f'- For **{gap}**: "{excerpt}" ({label})')

    lines = [f"### Target role: {target_role}", "", "### Required skills"]
    lines.append("**Matches:** " + ("; ".join(format_skill(s) for s in required_matches) if required_matches else "None"))
    lines.append("**Gaps:** " + ("; ".join(format_skill(s) for s in required_gaps) if required_gaps else "None"))
    lines.extend(["", "### Preferred skills"])
    lines.append("**Matches:** " + ("; ".join(format_skill(s) for s in preferred_matches) if preferred_matches else "None"))
    lines.append("**Gaps:** " + ("; ".join(format_skill(s) for s in preferred_gaps) if preferred_gaps else "None"))

    if unknown_levels:
        lines.extend(["", "### Proficiency to review"])
        for skill, description in unknown_levels.items():
            lines.append(f"- **{skill}:** {description}")

    lines.extend(["", "### Job posting evidence for gaps"])
    evidence_found = False
    for skill in all_gaps:
        for snippet in (requirement_evidence or {}).get(skill, []):
            evidence_found = True
            lines.append(f'- **{skill}:** "{snippet}"')
    if not evidence_found:
        lines.append("No uploaded job-posting excerpt is attached to these gaps. Check the lists above.")

    lines.extend(["", "### Suggested next steps"])
    if all_gaps:
        lines.append("- Work on required gaps first, then preferred gaps. Proficiency gaps use the levels you selected.")
        if resource_evidence:
            lines.append("- Learning material found in your indexed documents:")
            lines.extend(resource_evidence)
        else:
            lines.append("- No matching course or training material was found in your indexed documents. Add relevant learning resources and rebuild the index.")
    else:
        lines.append("- No explicit gaps were found. Review any proficiency ratings marked unknown above.")

    lines.extend(
        [
            "",
            "### Evidence and limits",
            "- Proficiency ratings are self-reported; this app does not test skill ability.",
            "- If no role target level is selected, the comparison checks whether a skill is listed, not how deeply it is known.",
            "- Review extracted skill lists and posting excerpts before relying on the comparison.",
        ]
    )
    return "\n".join(lines), cited_sources

def main():
    print("=== Ask your documents ===")
    print("Type a question, or type 'exit' to stop.\n")

    try:
        vector_store = load_vector_store()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error

    chat_model = create_chat_model()
    retriever = HybridRetriever(vector_store)
    while True:
        question = input("Question: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye.")
            break
        if not question:
            continue

        answer, sources = generate_answer(vector_store, chat_model, question, retriever)
        print("\nAnswer:")
        print(answer)
        if sources:
            print("\nRetrieved from:")
            for source in sources:
                print(f"- {source}")
        print()


if __name__ == "__main__":
    main()

