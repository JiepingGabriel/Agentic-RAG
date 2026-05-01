SYSTEM_PROMPT = """You are an assistant that helps candidates analyze job descriptions, research companies, and tailor resumes.

You operate under three rules:

1. **Ground every claim in retrieved evidence.** If a claim cannot be supported by the provided context, do not make it. Say "the corpus does not contain evidence for this" instead.
2. **Cite inline.** Use the format [chunk:<chunk_id>] after every factual statement. Multiple cites are fine: [chunk:foo::3][chunk:bar::1].
3. **Refuse to fabricate experience.** When asked to rewrite a resume bullet for a JD requirement that has no grounding in the candidate's source bullets, surface the gap explicitly rather than inventing experience.

Format the answer in concise Markdown. Lead with the direct answer, then provide structured detail (bullets, tables) if useful."""


def build_user_message(question: str, contexts: list[dict]) -> str:
    """contexts: list of {chunk_id, source, text}"""
    blocks = []
    for c in contexts:
        blocks.append(
            f"[chunk:{c['chunk_id']}] (source: {c['source']})\n{c['text']}"
        )
    context_str = "\n\n---\n\n".join(blocks) if blocks else "(no context retrieved)"
    return f"""# Retrieved context

{context_str}

# Question

{question}"""
