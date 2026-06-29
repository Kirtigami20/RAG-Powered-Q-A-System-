from groq import Groq
from dotenv import load_dotenv
import os
import json
import re

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def execute_tool(query):

    prompt = f"""
You are an AI Tool Selector.

Your job is ONLY to decide whether a tool should be called.

Available tools:

1. send_email
   Use when the user wants the current answer or summary emailed.

If no tool is needed, return:

none

Return ONLY valid JSON.

Examples:

{{"tool":"send_email","confidence":0.98}}

{{"tool":"none","confidence":0.99}}

User Request:
{query}
"""

    response = client.chat.completions.create(

        model="llama-3.3-70b-versatile",

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]

    )



    result = response.choices[0].message.content.strip()

    # Strip markdown code blocks if the LLM outputted them
    if result.startswith("```"):
        result = re.sub(r"^```(?:json)?\n", "", result, flags=re.IGNORECASE)
        result = re.sub(r"\n```$", "", result)
        result = result.strip()

    try:
        return json.loads(result)
    except json.JSONDecodeError:
        # Robust fallback
        if "send_email" in result:
            return {"tool": "send_email", "confidence": 0.95}
        return {"tool": "none", "confidence": 1.0}