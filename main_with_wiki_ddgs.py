from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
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


wiki_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
ddg_tool = DuckDuckGoSearchRun()

tools = [wiki_tool, ddg_tool]


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a research assistant that must always respond in valid JSON only.
        Your goal:
        - Analyze the user's query
        - Summarize findings using any provided tool results
        - Output ONLY a JSON object that exactly matches this schema:
        {format_instructions}
        Rules:
        - Include in "tools_used" only the tools actually used
        - Include sources used in "sources"
        - Do not include markdown, comments, or extra text
        """
    ),
    ("human", "{query}\n\nTool Results:\n{tool_results}")
]).partial(format_instructions=parser.get_format_instructions())


user_query = input("How can I help you? ")

start_time = time.time()


tool_results = []
tools_used = []

# wikipedia
wiki_result = wiki_tool.run(user_query)
if wiki_result:
    tool_results.append(f"Wikipedia:\n{wiki_result}")
    tools_used.append("WikipediaQueryRun")

# DuckDuckGo
ddg_result = ddg_tool.run(user_query)
if ddg_result:
    tool_results.append(f"DuckDuckGo:\n{ddg_result}")
    tools_used.append("DuckDuckGoSearchRun")

tool_results_text = "\n\n".join(tool_results) if tool_results else "No tool results available."


formatted_prompt = prompt.format(query=user_query, tool_results=tool_results_text)
response = llm.invoke(formatted_prompt)
elapsed = int(time.time() - start_time)

response_text = response.content.strip()


try:
    structured_response = parser.parse(response_text)
    structured_response.time_taken = elapsed

    if not structured_response.tools_used:
        structured_response.tools_used = tools_used

    print("\nStructured Response:\n")
    print(json.dumps(structured_response.model_dump(), indent=2))

    save_to_file(json.dumps(structured_response.model_dump(), indent=2))

except Exception as e:
    print("\nCould not parse structured output. Showing raw text instead:\n")
    print(response_text)
    print("\n(Error details:", e, ")")
