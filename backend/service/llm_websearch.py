from openai import OpenAI
from backend.vo.obj import check_result,result
from backend.vo.obj import claim_text


def retrieve_evidence(claim_text: str):
    client = OpenAI()
    response = client.responses.parse(
        model="gpt-5-mini",
        tools=[
            {"type": "web_search"}
        ],
        tool_choice="required",
        input=claim_text,
        instructions=(
            "You are an evidence retrieval assistant for a fact-checking system.\n"

            "Search the web for reliable evidence relevant to the given factual claim.\n"

            "For each evidence source, return the following fields:\n"
            "1. source_title: The webpage or document title (string).\n"
            "2. source_url: The actual source URL (string).\n"
            "3. evidence_text: A relevant factual excerpt from the source (string).\n"
            "4. relation: One of 'supports', 'contradicts', or 'neutral'.\n"
            "5. retrieved_at: The actual retrieval timestamp in ISO 8601 format.\n"

            "Rules:\n"
            "- Search specifically for the provided claim.\n"
            "- Prefer official documentation, academic sources, and reputable websites.\n"
            "- Return multiple relevant sources when available.\n"
            "- Do not invent URLs, source titles, quotations, or evidence.\n"
            "- Do not treat the model's own knowledge as external evidence.\n"
            "- Use only evidence obtained from actual search results.\n"
            "- Keep relation as a short category, not a detailed explanation.\n"
            "- If no reliable evidence is found, return an empty evidence list.\n"
        )
        ,
        text_format=result
    )

    return response.output_parsed
#obj=retrieve_evidence("python was created in 1888")
#print(type(obj))
#print(obj)