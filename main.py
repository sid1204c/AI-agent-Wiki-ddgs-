from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import json
import time
from tools import save_to_file

load_dotenv()


llm = ChatAnthropic(model="claude-haiku-4-5")

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]
    time_taken: int

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a research assistant that must always respond in valid JSON only.

        Your goal:
        - Analyze the user's query
        - Research and summarize your findings
        - Output ONLY a JSON object that exactly matches this schema:
        {format_instructions}

        Rules:
        - Do not include markdown, comments, or extra text.
        - If unsure, make a reasonable estimate.
        """
    ),
    ("human", "{query}")
]).partial(format_instructions=parser.get_format_instructions())

user_query = input("How can I help you? ")

start_time = time.time()

formatted_prompt = prompt.format(query=user_query)

response = llm.invoke(formatted_prompt)
elapsed = int(time.time() - start_time)

response_text = response.content.strip()

# parse JSON
try:
    structured_response = parser.parse(response_text)
    structured_response.time_taken = elapsed

    print("\nStructured Response:\n")
    print(json.dumps(structured_response.model_dump(), indent=2))

    save_to_file(json.dumps(structured_response.model_dump(), indent=2))

except Exception as e:
    print("\nCould not parse structured output. Showing raw text instead:\n")
    print(response_text)
    print("\n(Error details:", e, ")")