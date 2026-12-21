
import os
import json
from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient

# Load environment variables
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")

if not groq_api_key or not tavily_api_key:
    raise ValueError("API keys are missing in .env file")

# Initialize clients
client = Groq(api_key=groq_api_key)
tavily = TavilyClient(api_key=tavily_api_key)

model = "openai/gpt-oss-120b"


# Tool 1: Calculator
def calculate(expression: str):
    try:
        # Only allow basic mathematical expressions
        allowed = set("0123456789+-*/().% ")

        if not expression or not all(c in allowed for c in expression):
            return "Invalid mathematical expression"

        result = eval(expression, {"__builtins__": {}}, {})

        return str(result)

    except Exception as e:
        return f"Calculation error: {e}"


# Tool 2: Web Search
def web_search(query: str):
    try:
        response = tavily.search(
            query=query,
            max_results=5
        )

        results = []

        for item in response.get("results", []):
            results.append({
                "title": item.get("title"),
                "url": item.get("url"),
                "content": item.get("content")
            })

        return json.dumps(results, indent=2)

    except Exception as e:
        return f"Search error: {e}"


# Tool definitions
tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculate mathematical expressions",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the internet for current information",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What information to search for"
                    }
                },
                "required": ["query"]
            }
        }
    }
]


# Tool execution
available_tools = {
    "calculate": calculate,
    "web_search": web_search
}


# System prompt
system_prompt = """
You are a helpful AI agent.

You have access to two tools:

1. calculate:
   Use this tool for mathematical calculations.

2. web_search:
   Use this tool to search for current information.

Use tools whenever required.
If no tool is required, answer directly.

Always provide clear and accurate answers.
"""


# Agent function
def run_agent(user_query):

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_query
        }
    ]

    max_iterations = 5

    for iteration in range(max_iterations):

        print(f"\nAgent iteration: {iteration + 1}")

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )

        message = response.choices[0].message

        # If LLM does not request a tool
        if not message.tool_calls:
            return message.content

        # Add assistant tool-call message
        messages.append(message)

        # Execute requested tools
        for tool_call in message.tool_calls:

            tool_name = tool_call.function.name

            arguments = json.loads(
                tool_call.function.arguments
            )

            print(f"Tool selected: {tool_name}")
            print(f"Arguments: {arguments}")

            if tool_name in available_tools:

                result = available_tools[tool_name](
                    **arguments
                )

            else:
                result = "Unknown tool requested"

            print(f"Tool result: {result}")

            # Send tool result back to LLM
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result)
            })

    return "Maximum iterations reached. Please try a simpler query."


# Main program
if __name__ == "__main__":

    print("\n===== MY FIRST AI AGENT =====")
    print("Type 'exit' to stop.")

    while True:

        user_query = input("\nYou: ")

        if user_query.lower() == "exit":
            print("Agent stopped.")
            break

        answer = run_agent(user_query)

        print("\nAI Agent:", answer)
