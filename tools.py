from datetime import datetime
import json
import requests
from Utilities.utilities import log
from rag import search

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_city_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    response.raise_for_status()  # Raise an exception for HTTP errors
    return response.text


def search_knowledge_base(query):
     result = search(query, 3)

     log(f"knowlege base search for the : {query}")
     for r in result:
         log(f"  { r['score']:.2f} - {r['source']}  #{r['chunk_id']}")

     blocks = [] 
     for r in result:
         sourceFileName = r['source']
         chunkId = r['chunk_id']
         chunkText = r['text']


         header = f"{sourceFileName} #{chunkId}" 
         block = f"{header}\n{chunkText}" 
         blocks.append(block) 

     return "\n\n".join(blocks)


      
#tools

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Return the current date and time in the format YYYY-MM-DD HH:MM:SS",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }  
    },
    {
        "type": "function",
        "function": {
            "name": "get_city_weather",
            "description": "Return the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The name of the city to get the weather for."
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search the company knowledge base for leave, medical, HR, hiring, "
                "tech, incident reports and travel expense policies. "
                "Returns relevant passages with their sources."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The user's question rewritten as a short, self-contained search query."
                    }
                },
                "required": ["query"]
            }
        }
    }
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time": get_current_time,
    "get_city_weather": get_city_weather,
    "search_knowledge_base" : search_knowledge_base
}


def run_tool(tool_call):
    tool_name = tool_call.function.name
    function_args = {}
    
    try:
        function_args = json.loads(tool_call.function.arguments or "{}")
        log(f"Tool call '{tool_name}' with arguments: {function_args}")
        fn = FUNCTION_NAME_TO_FUNCTION_MAP.get(tool_name)
    
        result = fn(**function_args)
    
    
    except Exception as e:
        result = f"Error executing tool '{tool_name}': {str(e)}"
    
    log(f"  Tool call '{tool_name}' returned: {result}")  
    return result 
