from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from datetime import datetime

from langchain_community.utilities import WikipediaAPIWrapper

wiki_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
duck_tool = DuckDuckGoSearchRun()
tools = [wiki_tool, duck_tool]



def save_to_file(data: str, filename:str = "ai_output.txt"):
    timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = f"---AI Output ----\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open(filename, "a", encoding= "utf-8") as f:
        f.write(formatted_text)

    return f"Data successfully saved to {filename}"

    
# search= DuckDuckGoSearchRun()
# search_tool=tool(
#     name="search"
#     func=search.run
#     description="Search the web for information"
# )

