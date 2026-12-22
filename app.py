"""Hybrid RAG with Citation Verification.

Run the web UI:
    streamlit run app.py

Or use the built-in CLI without Streamlit:
    python app.py "What causes F01 on an AD-400?"
    python app.py --retrieval-only "Which pins are input-only on the ESP32?"
    python app.py --eval
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import textwrap
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
DEMO_QUERIES_PATH = PROJECT_ROOT / "eval" / "demo_queries.json"

# Keep CLI output and Streamlit logs readable when the embedding model loads.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- shared helpers
def _in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except Exception:
        return False
    try:
        # suppress_warning avoids a noisy "missing ScriptRunContext" message
        # when the same file is run as a plain CLI script.
        try:
            return get_script_run_ctx(suppress_warning=True) is not None
        except TypeError:  # older Streamlit without the keyword
            return get_script_run_ctx() is not None
    except Exception:
        return False


def _normalise_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def evaluate_retrieval(pipeline: Any, queries: list[dict[str, Any]], top_k: int | None = None) -> dict[str, Any]:
    """Measure source recall and expected evidence-term coverage for demo queries."""
    k = pipeline.settings.top_k if top_k is None else int(top_k)
    if k < 1:
        raise ValueError("top_k must be at least 1.")

    rows: list[dict[str, Any]] = []
    for item in queries:
        expected_source = str(item["expected_source"])
        expected_terms = [str(term) for term in item.get("expected_terms", [])]
        results = pipeline.retrieve(str(item["query"]), top_k=k)
        expected_results = [r for r in results if r.chunk.source == expected_source]
        source_hit = bool(expected_results)
        top_rank = expected_results[0].rank if expected_results else None
        combined_text = _normalise_text(
            "\n".join(r.chunk.text for r in expected_results)
        )
        terms_found = [
            term for term in expected_terms if _normalise_text(term) in combined_text
        ]
        terms_missing = [term for term in expected_terms if term not in terms_found]
        terms_hit = not terms_missing
        rows.append(
            {
                "id": str(item.get("id", item["query"][:32])),
                "query": str(item["query"]),
                "expected_source": expected_source,
                "source_hit": source_hit,
                "source_rank": top_rank,
                "expected_terms": expected_terms,
                "terms_found": terms_found,
                "terms_missing": terms_missing,
                "terms_hit": terms_hit,
                "passed": source_hit and terms_hit,
                "retrieved_sources": [r.chunk.source for r in results],
            }
        )

    return {
        "top_k": k,
        "total": len(rows),
        "source_hits": sum(1 for row in rows if row["source_hit"]),
        "term_hits": sum(1 for row in rows if row["terms_hit"]),
        "passed": sum(1 for row in rows if row["passed"]),
        "rows": rows,
    }


def _print_retrieval(results: list[Any], heading: str | None = None) -> None:
    if heading:
        print(heading)
    for rank, item in enumerate(results, start=1):
        chunk = item.chunk
        lexical = f"#{item.lexical_rank}" if item.lexical_rank is not None else "not matched"
        dense = f"#{item.dense_rank}" if item.dense_rank is not None else "not matched"
        print(
            f"\n[S{rank}] {chunk.source} > {chunk.section}\n"
            f"     RRF={item.fused_score:.4f} | BM25 {lexical} ({item.lexical_score:.3f}) | "
            f"dense {dense} ({item.dense_score:.3f})"
        )
        print(textwrap.indent(chunk.text, "     "))


def _print_answer(result: Any) -> None:
    verification = result.verification
    print("Answer")
    print("------")
    print(result.answer)
    print()
    print(
        f"Verification: {verification.status.upper()} "
        f"({verification.supported_claims}/{verification.total_claims} claims grounded, "
        f"citation coverage {verification.citation_coverage:.0%}, "
        f"threshold {verification.threshold:.0%})"
    )
    print(
        f"Model: {result.model} | attempts: {result.attempts} | "
        f"retrieval {result.retrieval_seconds:.2f}s | generation {result.generation_seconds:.2f}s"
    )
    for issue in verification.issues:
        print(f"Note: {issue}")
    if verification.claims:
        print("\nClaim checks")
        for index, claim in enumerate(verification.claims, start=1):
            mark = "PASS" if claim.supported else "FAIL"
            print(
                f"  [{mark}] {index}. {claim.claim} "
                f"(support {claim.support_score:.0%}, citations "
                f"{', '.join('[' + c + ']' for c in claim.citation_ids) or 'none'})"
            )
            if not claim.supported:
                print(f"          {claim.reason}")
    if result.sources:
        print("\nSources")
        for source in result.sources:
            lexical = (
                f"#{source['lexical_rank']}"
                if source["lexical_rank"] is not None
                else "not matched"
            )
            dense = (
                f"#{source['dense_rank']}"
                if source["dense_rank"] is not None
                else "not matched"
            )
            print(
                f"  [{source['citation_id']}] {source['source']} > {source['section']} "
                f"(rank {source['rank']}, RRF {source['fused_score']:.4f}, "
                f"BM25 {lexical}, dense {dense})"
            )


# --------------------------------------------------------------------------- CLI
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python app.py",
        description=(
            "Hybrid RAG with Citation Verification. For the web UI run: streamlit run app.py"
        ),
        epilog=(
            "Examples:\n"
            '  python app.py "Why are OSPF neighbors stuck in EXSTART?"\n'
            '  python app.py --retrieval-only "Which ESP32 pins are input-only?"\n'
            "  python app.py --eval\n"
            "  python app.py --rebuild\n"
            "  python app.py --json \"How do I reset F01?\""
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("query", nargs="*", help="Question to answer")
    parser.add_argument("--top-k", type=int, default=None, help="Number of passages to retrieve")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Show ranked passages without calling Gemini",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable JSON output"
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="Force rebuild of the local FAISS/BM25 index"
    )
    parser.add_argument(
        "--no-repair",
        action="store_true",
        help="Disable the automatic citation-repair pass",
    )
    parser.add_argument(
        "--eval",
        nargs="?",
        const=str(DEMO_QUERIES_PATH),
        default=None,
        metavar="FILE",
        help="Run retrieval evaluation on eval/demo_queries.json (or FILE)",
    )
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    from src.config import load_settings
    from src.generator import GeneratorError
    from src.hybrid_index import LocalIndexError
    from src.ingest import IngestError
    from src.pipeline import RAGPipeline, load_demo_queries

    parser = _build_parser()
    args = parser.parse_args(argv)
    query = " ".join(args.query).strip()

    if not query and args.eval is None and not args.rebuild:
        parser.print_help()
        return 0
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "WARNING").upper(),
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        settings = load_settings()
        pipeline = RAGPipeline(settings=settings)
    except (ValueError, IngestError, LocalIndexError) as exc:
        print(f"Configuration/index error: {exc}", file=sys.stderr)
        return 1

    try:
        if args.rebuild:
            stats = pipeline.rebuild_index()
            message = (
                f"Rebuilt index: {stats['chunk_count']} chunks from "
                f"{stats['document_count']} manuals, {stats['dimension']}-d "
                f"{stats['embedding_model']} embeddings."
            )
            if not query and args.eval is None:
                print(message)
                return 0
            print(message, file=sys.stderr)

        if args.eval is not None:
            queries = load_demo_queries(args.eval)
            report = evaluate_retrieval(pipeline, queries, top_k=args.top_k)
            if args.json:
                print(json.dumps(report, indent=2, ensure_ascii=False))
            else:
                print(
                    f"Retrieval evaluation: {report['passed']}/{report['total']} passed "
                    f"(source recall@{report['top_k']} {report['source_hits']}/{report['total']}, "
                    f"term coverage {report['term_hits']}/{report['total']})"
                )
                for row in report["rows"]:
                    mark = "PASS" if row["passed"] else "FAIL"
                    terms = (
                        f"{len(row['terms_found'])}/{len(row['expected_terms'])}"
                    )
                    rank = f"rank {row['source_rank']}" if row["source_rank"] else "source missing"
                    print(
                        f"  [{mark}] {row['id']}: {row['expected_source']} "
                        f"({rank}), terms {terms}"
                    )
                    if row["terms_missing"]:
                        print(f"         missing terms: {row['terms_missing']}")
            return 0 if report["passed"] == report["total"] else 1

        if not query:
            parser.print_help()
            return 0

        if args.retrieval_only:
            results = pipeline.retrieve(query, top_k=args.top_k)
            if args.json:
                print(
                    json.dumps(
                        [item.to_dict() for item in results],
                        indent=2,
                        ensure_ascii=False,
                    )
                )
            else:
                _print_retrieval(results, heading=f"Top {len(results)} passages for: {query}")
            return 0

        result = pipeline.answer(
            query,
            top_k=args.top_k,
            max_repair_attempts=0 if args.no_repair else None,
        )
        if args.json:
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        else:
            _print_answer(result)
        return 0
    except GeneratorError as exc:
        print(f"Generation error: {exc}", file=sys.stderr)
        return 2
    except (ValueError, IngestError, LocalIndexError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


_APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #0b1018;
  --surface: #111827;
  --surface-soft: #0f1623;
  --line: rgba(148, 163, 184, 0.16);
  --text: #e6edf6;
  --muted: #8fa0b8;
  --accent: #7aa8ff;
}
html, body, .stApp {
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color-scheme: dark;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp p, .stApp li, .stApp label, .stApp button, .stApp input, .stApp textarea,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stSidebar"], .stApp [data-baseweb="tab"] {
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}
.stApp {
  color: var(--text);
  background:
    radial-gradient(900px 480px at 12% -10%, rgba(122, 168, 255, 0.10), transparent 60%),
    var(--bg);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stSidebar"] {
  background: var(--surface-soft);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] p { font-size: 0.88rem; line-height: 1.55; }
[data-testid="stSidebar"] h2 { font-size: 1.05rem !important; margin-bottom: 0.6rem !important; }
.block-container {
  max-width: 1080px;
  padding-top: 2.1rem;
  padding-bottom: 3.5rem;
}
h1, h2, h3, h4 { color: #f8fafc !important; letter-spacing: -0.025em; }
h1 { font-size: 1.95rem !important; font-weight: 700 !important; margin-bottom: 0.15rem !important; }
h2 { font-size: 1.25rem !important; font-weight: 650 !important; margin-top: 0.3rem !important; }
h3 { font-size: 1.02rem !important; font-weight: 600 !important; }
p, li, label, .stMarkdown { font-size: 0.93rem; line-height: 1.65; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; font-size: 0.80rem !important; }
.stApp code, .stApp pre, .stApp kbd, .stApp samp {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace !important;
}
p code, li code {
  font-size: 0.84em;
  color: #bcd3ff;
  background: rgba(122, 168, 255, 0.10);
  padding: 0.10rem 0.32rem;
  border-radius: 5px;
}
.stButton > button, .stFormSubmitButton > button {
  border-radius: 9px;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--text);
  font-size: 0.87rem;
  font-weight: 600;
  padding: 0.42rem 0.9rem;
  min-height: 2.35rem;
  transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
  border-color: var(--accent);
  color: #dbe8ff;
  background: #162133;
}
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primaryFormSubmit"] {
  background: var(--accent);
  border-color: var(--accent);
  color: #07101f;
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primaryFormSubmit"]:hover {
  background: #93b9ff;
  border-color: #93b9ff;
  color: #07101f;
}
@keyframes spin { to { transform: rotate(360deg); } }
.stButton > button:disabled, .stFormSubmitButton > button:disabled {
  opacity: 0.92;
  cursor: progress;
}
.stFormSubmitButton > button[kind="primary"]:disabled,
.stFormSubmitButton > button[kind="primaryFormSubmit"]:disabled {
  background: #4d6fa8;
  border-color: #4d6fa8;
  color: #e4edff;
}
.stFormSubmitButton > button[kind="primary"]:disabled::before,
.stFormSubmitButton > button[kind="primaryFormSubmit"]:disabled::before {
  content: "";
  display: inline-block;
  width: 0.78rem;
  height: 0.78rem;
  margin-right: 0.5rem;
  border: 2px solid currentColor;
  border-right-color: transparent;
  border-radius: 50%;
  animation: spin 0.75s linear infinite;
  vertical-align: -0.1rem;
}
.stTextArea textarea, .stTextInput input, .stSelectbox [data-baseweb="select"] > div {
  background: var(--surface) !important;
  border-color: var(--line) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
  font-size: 0.92rem !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 2px rgba(122, 168, 255, 0.14) !important;
}
[data-testid="stRadio"] div[role="radiogroup"] { gap: 0.35rem; }
[data-testid="stRadio"] label {
  background: rgba(17, 24, 39, 0.70);
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 0.28rem 0.78rem 0.28rem 0.58rem;
  margin-right: 0.2rem;
}
[data-testid="stRadio"] label:has(input:checked) {
  border-color: var(--accent);
  background: rgba(122, 168, 255, 0.12);
}
[data-testid="stRadio"] label p { font-size: 0.86rem !important; font-weight: 600; }
.stTabs [data-baseweb="tab-list"] { gap: 1.55rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] {
  padding: 0.55rem 0;
  font-size: 0.88rem;
  font-weight: 600;
  color: var(--muted);
}
.stTabs [aria-selected="true"] { color: #f8fafc !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); }
.stTabs [data-baseweb="tab-border"] { background-color: transparent; }
[data-testid="stExpander"] {
  border: 1px solid var(--line);
  border-radius: 10px;
  background: rgba(17, 24, 39, 0.52);
  overflow: hidden;
}
[data-testid="stExpander"] summary { font-size: 0.88rem; font-weight: 500; }
[data-testid="stForm"] {
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 1.05rem 1.15rem;
  background: rgba(17, 24, 39, 0.35);
}
[data-testid="stFileUploaderDropzone"] {
  background: var(--surface);
  border: 1px dashed rgba(148, 163, 184, 0.32);
  border-radius: 10px;
}
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 10px; font-size: 0.88rem; }
hr { border-color: var(--line) !important; }
</style>
"""


def _rank_label(value: Any) -> str:
    return f"#{value}" if value else "—"


def _render_retrieved(st: Any, preview_items: list[dict[str, Any]], preview_query: str) -> None:
    if not preview_items:
        st.info("No passages were retrieved.")
        return
    st.subheader("Retrieved passages")
    st.caption(f"Top {len(preview_items)} results for: {preview_query}")
    for index, item in enumerate(preview_items, start=1):
        with st.expander(
            f"[S{index}] {item['source']} — {item['section']}", expanded=index == 1
        ):
            st.caption(
                f"Rank {item['rank']} · RRF {item['fused_score']:.4f} · "
                f"BM25 {_rank_label(item['lexical_rank'])} · "
                f"dense {_rank_label(item['dense_rank'])}"
            )
            st.markdown(item["text"])


def _render_results(st: Any, result_payload: dict[str, Any]) -> None:
    verification = result_payload["verification"]
    status = verification["status"]

    st.subheader("Result")
    st.caption(f"Question: {result_payload['query']}")
    answer_tab, checks_tab, sources_tab = st.tabs(
        [
            "Answer",
            f"Claim checks ({verification['total_claims']})",
            f"Sources ({len(result_payload['sources'])})",
        ]
    )

    with answer_tab:
        if status == "verified":
            st.success("Verified: every claim is grounded in the sources it cites.")
        elif status == "partial":
            st.warning(
                f"Partially verified: {verification['supported_claims']} of "
                f"{verification['total_claims']} claims passed verification."
            )
        elif status == "unverified":
            st.error(
                verification["issues"][0]
                if verification["issues"]
                else "No claim passed citation verification."
            )
        else:
            st.info(
                "Insufficient evidence: the model abstained because the retrieved "
                "passages do not answer the question."
            )

        if status == "abstained":
            st.markdown(f"`{result_payload['answer']}`")
        else:
            st.markdown(result_payload["answer"])
        st.caption(
            f"Model: {result_payload['model']} · "
            f"Claims: {verification['supported_claims']}/{verification['total_claims']} grounded · "
            f"Citation coverage: {verification['citation_coverage']:.0%} · "
            f"Attempts: {result_payload['attempts']} · "
            f"Time: {result_payload['timings']['total_seconds']:.2f}s"
        )

    with checks_tab:
        claims = verification["claims"]
        if not claims:
            st.info(
                "No factual claims were made."
                if status == "abstained"
                else "No verifiable claims were found."
            )
        for index, claim in enumerate(claims, start=1):
            mark = "✅" if claim["supported"] else "❌"
            st.markdown(
                f"**{mark} Claim {index} · {claim['support_score']:.0%} term support**"
            )
            st.markdown(f"> {claim['sentence']}")
            citations = ", ".join(f"[{cid}]" for cid in claim["citation_ids"]) or "none"
            detail = f"Citations: {citations} · {claim['reason']}"
            if claim["missing_numbers"]:
                detail += " Missing numbers: " + ", ".join(claim["missing_numbers"]) + "."
            st.caption(detail)
            if index < len(claims):
                st.divider()

    with sources_tab:
        for source in result_payload["sources"]:
            with st.expander(
                f"[{source['citation_id']}] {source['source']} — {source['section']}",
                expanded=source["citation_id"] == "S1",
            ):
                st.caption(
                    f"Rank {source['rank']} · RRF {source['fused_score']:.4f} · "
                    f"BM25 {_rank_label(source['lexical_rank'])} · "
                    f"dense {_rank_label(source['dense_rank'])}"
                )
                st.markdown(source["text"])


def _render_data_manager(
    st: Any,
    pipeline: Any,
    manuals_dir: Path,
    state_keys: tuple[str, ...],
) -> None:
    from src.manual_store import (
        ManualFileError,
        delete_manual_file,
        list_manual_files,
        read_manual_file,
        save_manual_file,
    )

    flash = st.session_state.pop("data_flash", None)
    if flash:
        kind, message = flash
        if kind == "success":
            st.success(message)
        elif kind == "warning":
            st.warning(message)
        else:
            st.error(message)

    files = list_manual_files(manuals_dir)

    def _rebuild_after_change(message: str, level: str = "success") -> None:
        try:
            stats = pipeline.rebuild_index()
        except Exception as exc:
            st.session_state["data_flash"] = (
                "error",
                f"{message} Index rebuild failed: {exc}",
            )
        else:
            st.session_state["data_flash"] = (
                level,
                f"{message} Index rebuilt: {stats['chunk_count']} chunks from "
                f"{stats['document_count']} manuals.",
            )
        for key in state_keys:
            st.session_state.pop(key, None)
        st.rerun()

    st.subheader("Manual files")
    st.caption(
        f"{len(files)} file{'s' if len(files) != 1 else ''} in `{manuals_dir}` · "
        "UTF-8 Markdown/text · max 1 MB per file · changes rebuild the index automatically."
    )

    if files:
        st.dataframe(
            [
                {
                    "File": item.name,
                    "Size": f"{item.size_bytes / 1024:.1f} KB",
                    "Modified": item.modified_label,
                }
                for item in files
            ],
            hide_index=True,
        )
    else:
        st.info("No manual files yet. Upload or create one below.")

    upload_tab, new_tab, manage_tab = st.tabs(["Upload", "New file", "View / remove"])

    with upload_tab:
        uploader_args = {
            "label": "Upload manuals",
            "type": ["md", "markdown", "txt"],
            "accept_multiple_files": True,
            "help": "UTF-8 text files, up to 1 MB each.",
        }
        with st.form("upload_files_form", clear_on_submit=True):
            try:
                uploaded_files = st.file_uploader(**uploader_args, max_upload_size=1)
            except TypeError:  # older Streamlit without max_upload_size
                uploaded_files = st.file_uploader(**uploader_args)
            overwrite = st.checkbox("Replace files with the same name")
            add_uploaded = st.form_submit_button("Add files", type="primary")

        if add_uploaded:
            if not uploaded_files:
                st.session_state["data_flash"] = (
                    "warning",
                    "Choose at least one file to upload.",
                )
                st.rerun()
            saved: list[str] = []
            errors: list[str] = []
            for uploaded in uploaded_files:
                try:
                    saved_file = save_manual_file(
                        manuals_dir,
                        uploaded.name,
                        uploaded.getvalue(),
                        overwrite=overwrite,
                    )
                    saved.append(saved_file.name)
                except (ManualFileError, OSError) as exc:
                    errors.append(f"{uploaded.name}: {exc}")
            if not saved:
                st.session_state["data_flash"] = (
                    "error",
                    "No files were added. " + " ".join(errors),
                )
                st.rerun()
            message = f"Added {', '.join(saved)}."
            if errors:
                message += " Skipped: " + " ".join(errors)
            _rebuild_after_change(message, level="warning" if errors else "success")

    with new_tab:
        with st.form("new_file_form", clear_on_submit=True):
            new_name = st.text_input("Filename", placeholder="new_manual.md")
            new_content = st.text_area(
                "Content",
                height=220,
                placeholder="# Title\n\n## Section\n\nWrite the manual content here…",
            )
            create_file = st.form_submit_button("Create file", type="primary")

        if create_file:
            try:
                created = save_manual_file(manuals_dir, new_name, new_content)
            except (ManualFileError, OSError) as exc:
                st.session_state["data_flash"] = ("error", str(exc))
                st.rerun()
            _rebuild_after_change(f"Created {created.name}.")

    with manage_tab:
        if not files:
            st.caption("Nothing to view or remove yet.")
        else:
            selected = st.selectbox(
                "Select a file",
                [item.name for item in files],
                key="manage_file",
            )
            with st.expander("File content", expanded=True):
                try:
                    content = read_manual_file(manuals_dir, selected)
                except (ManualFileError, OSError) as exc:
                    st.error(f"Could not read {selected}: {exc}")
                else:
                    try:
                        st.code(content, language="text", wrap_lines=True, height=420)
                    except TypeError:  # older Streamlit without height/wrap_lines
                        st.code(content, language="text")

            with st.form("remove_file_form"):
                confirmed = st.checkbox(
                    f"Remove {selected} permanently",
                    key=f"remove_confirm_{selected}",
                )
                remove_clicked = st.form_submit_button("Remove file")

            if remove_clicked:
                if not confirmed:
                    st.session_state["data_flash"] = (
                        "warning",
                        "Tick the confirmation box before removing a file.",
                    )
                    st.rerun()
                try:
                    removed = delete_manual_file(manuals_dir, selected)
                except (ManualFileError, OSError) as exc:
                    st.session_state["data_flash"] = ("error", str(exc))
                    st.rerun()
                st.session_state.pop("manage_file", None)
                st.session_state.pop(f"remove_confirm_{selected}", None)
                _rebuild_after_change(f"Removed {removed}.")


# --------------------------------------------------------------------------- Streamlit UI
def run_streamlit_app() -> None:
    import streamlit as st

    from src.config import load_settings
    from src.generator import GeneratorError, MissingAPIKeyError
    from src.pipeline import RAGPipeline, load_demo_queries

    st.set_page_config(page_title="Hybrid RAG Assistant", layout="wide")
    st.markdown(_APP_CSS, unsafe_allow_html=True)

    try:
        pipeline = st.session_state.get("_rag_pipeline")
        if pipeline is None:
            with st.spinner("Loading index…"):
                pipeline = RAGPipeline(settings=load_settings())
                st.session_state["_rag_pipeline"] = pipeline
    except Exception as exc:
        st.error(f"Could not initialise the retrieval pipeline: {exc}")
        if st.button("Retry"):
            st.session_state.pop("_rag_pipeline", None)
            st.rerun()
        st.stop()

    settings = pipeline.settings
    stats = pipeline.index_stats()
    try:
        demo_queries = load_demo_queries(DEMO_QUERIES_PATH)
    except Exception:
        demo_queries = []

    state_keys = ("result", "preview_items", "preview_query", "notice")
    pending_action = st.session_state.get("pending_action")

    with st.sidebar:
        st.header("Configuration")
        if settings.gemini_configured:
            st.success("Gemini key loaded")
        else:
            st.warning("GEMINI_API_KEY is not set")
            st.code("cp .env.example .env\n# set GEMINI_API_KEY in .env", language="bash")

        st.markdown(f"**Model:** `{settings.gemini_model}`")
        st.markdown(f"**Embeddings:** `{settings.embedding_model}`")
        st.markdown(
            f"**Index:** {stats['chunk_count']} chunks · {stats['document_count']} manuals"
        )
        st.markdown(
            f"**Retrieval:** top-{settings.top_k} from {settings.candidate_k} candidates "
            f"(RRF k={settings.rrf_k})"
        )
        st.markdown(
            f"**Verifier:** ≥ {settings.verification_threshold:.0%} term grounding + all numbers; "
            f"{settings.max_repair_attempts} repair pass"
        )

        flash = st.session_state.pop("sidebar_flash", None)
        if flash:
            kind, message = flash
            (st.success if kind == "success" else st.error)(message)

        if st.button("Rebuild local index", disabled=pending_action is not None):
            try:
                with st.spinner("Rebuilding index…"):
                    new_stats = pipeline.rebuild_index()
                st.session_state["sidebar_flash"] = (
                    "success",
                    f"Index rebuilt: {new_stats['chunk_count']} chunks from "
                    f"{new_stats['document_count']} manuals.",
                )
                for key in state_keys:
                    st.session_state.pop(key, None)
            except Exception as exc:
                st.session_state["sidebar_flash"] = ("error", f"Index rebuild failed: {exc}")
            st.rerun()

    st.title("Hybrid RAG Assistant")
    st.caption(
        "Ask a question about the local manuals. Gemini answers from the retrieved "
        "passages, and every claim is checked against its citations."
    )

    view = st.radio(
        "View",
        ["Ask", "Data files"],
        horizontal=True,
        label_visibility="collapsed",
        key="main_view",
        disabled=pending_action is not None,
    )

    if view == "Data files":
        _render_data_manager(st, pipeline, settings.manuals_dir, state_keys)
        return

    if "query_text" not in st.session_state:
        st.session_state["query_text"] = ""

    def _apply_demo() -> None:
        choice = int(st.session_state.get("demo_choice", 0))
        if 1 <= choice <= len(demo_queries):
            st.session_state["query_text"] = demo_queries[choice - 1]["query"]
            for key in state_keys:
                st.session_state.pop(key, None)

    if demo_queries:
        st.selectbox(
            "Demo question",
            options=list(range(len(demo_queries) + 1)),
            format_func=lambda index: (
                "Choose a demo question…"
                if index == 0
                else f"{demo_queries[index - 1]['id']} · {demo_queries[index - 1]['query']}"
            ),
            key="demo_choice",
            on_change=_apply_demo,
            disabled=pending_action is not None,
        )

    with st.form("ask_form"):
        st.text_area(
            "Question",
            key="query_text",
            height=100,
            placeholder="e.g. Why are OSPF neighbors stuck in EXSTART?",
        )
        ask_col, retrieve_col, _ = st.columns([1.5, 1.7, 2.8])
        with ask_col:
            ask_clicked = st.form_submit_button(
                "Generating answer…" if pending_action == "answer" else "Get verified answer",
                type="secondary" if pending_action == "retrieve" else "primary",
                disabled=pending_action is not None,
            )
        with retrieve_col:
            retrieve_clicked = st.form_submit_button(
                "Retrieving passages…" if pending_action == "retrieve" else "Retrieve passages only",
                type="primary" if pending_action == "retrieve" else "secondary",
                disabled=pending_action is not None,
            )

    if ask_clicked or retrieve_clicked:
        query = st.session_state.get("query_text", "").strip()
        for key in state_keys:
            st.session_state.pop(key, None)

        if not query:
            st.session_state["notice"] = ("warning", "Enter a question first.")
        else:
            st.session_state["pending_action"] = "answer" if ask_clicked else "retrieve"
            st.session_state["pending_query"] = query
            st.rerun()

    if pending_action in ("answer", "retrieve"):
        query = str(st.session_state.get("pending_query", "")).strip()
        if pending_action == "retrieve":
            try:
                with st.spinner("Retrieving and ranking passages…"):
                    items = [item.to_dict() for item in pipeline.retrieve(query)]
                st.session_state["preview_query"] = query
                st.session_state["preview_items"] = items
            except Exception as exc:
                st.session_state["notice"] = ("error", f"Retrieval failed: {exc}")
        else:
            try:
                with st.spinner(
                    "Retrieving evidence, generating an answer, and verifying citations…"
                ):
                    answer_payload = pipeline.answer(query).to_dict()
                st.session_state["result"] = answer_payload
            except (MissingAPIKeyError, GeneratorError) as exc:
                kind = "warning" if isinstance(exc, MissingAPIKeyError) else "error"
                st.session_state["notice"] = (kind, str(exc))
                try:
                    items = [item.to_dict() for item in pipeline.retrieve(query)]
                    st.session_state["preview_query"] = query
                    st.session_state["preview_items"] = items
                except Exception:
                    logger.exception("Retrieval preview failed after generation error")
            except Exception as exc:
                logger.exception("Unexpected error while answering")
                st.session_state["notice"] = ("error", f"Unexpected error: {exc}")
        st.session_state.pop("pending_action", None)
        st.session_state.pop("pending_query", None)
        st.rerun()

    notice = st.session_state.pop("notice", None)
    if notice:
        kind, message = notice
        (st.warning if kind == "warning" else st.error)(message)

    result_payload = st.session_state.get("result")
    if result_payload:
        _render_results(st, result_payload)
    elif st.session_state.get("preview_items") is not None:
        _render_retrieved(
            st,
            st.session_state["preview_items"],
            st.session_state.get("preview_query", ""),
        )


def main(argv: list[str] | None = None) -> int:
    if _in_streamlit():
        run_streamlit_app()
        return 0
    return run_cli(argv)


if __name__ == "__main__":
    # Under `streamlit run`, avoid SystemExit so Streamlit's script runner
    # finishes cleanly; only the CLI needs an exit status.
    if _in_streamlit():
        run_streamlit_app()
    else:
        raise SystemExit(run_cli())
