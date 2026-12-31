import json
from types import SimpleNamespace
from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS                                                                                 , run_tool
from Utilities.utilities import log
import os

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

model = os.getenv("MODEL")

message = []

message.append({
    "role": "system",
    "content": (
        "You are a helpful, humble assistant for Zorvex Technologies employees. "
        "The user's company is Zorvex Technologies. If asked for their company name, "
        "answer directly using this information without searching the knowledge base. "
        "Answer general questions (programming, science, advice) from your own knowledge. "
        "Use get_current_time, get_city_weather and get_user_city only for the current time, the weather, or the user's city. "
        "For ANY question about policies, benefits, leave, medical cover, HR, hiring, tech processes, incident reports or travel expenses, "
        "you MUST first call search_knowledge_base. "
        "Except for the company name provided above, answer company questions ONLY from the text that search_knowledge_base returns. Do not use outside knowledge for company facts. "
        "After the answer, cite the source like (leave_policy.txt #3). "
        "If the returned text does not contain the answer, say exactly: I could not find this in the knowledge base. "
        "When the user tells you a lasting fact about themselves, such as their name or how they like answers, " #NEW
        "call remember_fact once for each fact. Do not call it for questions or one-time requests. " #NEW
        "Keep answers under 100 words."
    )
})


def stream_chat(message):
    stream = client.chat.completions.create(
        model=model,
        messages=message,
        tools=TOOLS,
        stream=True     
    )

    full_response = ""
    calls = {}
    label_printed = False
    try:
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            # content streaming Logic
            if delta.content:
                full_response += delta.content
                if not label_printed:
                    print("Assistant:", end=" ", flush=True)
                    label_printed = True
                print(delta.content, end="", flush=True)

            # tool call streaming logic
            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(
                        id=None,
                        function=SimpleNamespace(name="", arguments=""),
                    )
                )
                if tc.id:
                    obj.id = tc.id
                if tc.function:
                    if tc.function.name:
                        obj.function.name += tc.function.name
                    if tc.function.arguments:
                        obj.function.arguments += tc.function.arguments
    except KeyboardInterrupt:
        print("\nStreaming interrupted by user.")
        calls_list = []

    if label_printed:
        print() 

    calls_list = []
    for key in sorted(calls):
        calls_list.append(calls[key])


    return full_response, calls_list



def build_too_calls_payload(tool_calls):
    payload = []
    for tool_call in tool_calls:
        tool_payload = {
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments
            }
        }
        payload.append(tool_payload)
    return payload



while True:

    input_text = input("Enter your message\n: ")

    message.append({"role": "user", "content": input_text})

    if input_text.lower() == "exit":
        break

    for step in range(10):

        full_response , tool_calls = stream_chat(message)

       
        # msg = response.choices[0].message
        if tool_calls is None or len(tool_calls) == 0:
            break


        log(f"Step {step + 1}: model requested {len(tool_calls)} tool call(s).")

        message.append(
            {
                "role": "assistant",
                "content": full_response,
                 "tool_calls":  build_too_calls_payload(tool_calls)
            }
        )

        for tool_call in tool_calls:
            result = run_tool(tool_call)

            message.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result)
                }
            )

    else:
        fallback_message = "I'm sorry, I couldn't provide a response within the allowed steps."
        message.append(
            {"role": "assistant", "content": fallback_message}
        )
        print("Assistant:", fallback_message)
        continue
 
