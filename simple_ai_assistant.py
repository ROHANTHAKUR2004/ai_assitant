import json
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
    "content": "You are a helpful assistant. Respond in a helpful and concise manner as a helpful assistant answer within 20 words."
})

while True:

    input_text = input("Enter your message\n: ")

    message.append({"role": "user", "content": input_text})

    if input_text.lower() == "exit":
        break

    for step in range(10):
        response = client.chat.completions.create(
            model=model,
            messages=message,
            tools=TOOLS,    
        )

       
        msg = response.choices[0].message

        if msg.tool_calls is None or len(msg.tool_calls) == 0:
            break


        log(f"Step {step + 1}: model requested {len(msg.tool_calls)} tool call(s).")

        message.append(msg)

        for tool_call in msg.tool_calls:
            result = run_tool(tool_call)

            message.append(
                {
                    "role": "tool",
                    "tool_id": tool_call.id,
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

    message.append(
        {"role": "assistant", "content": msg.content}
    )

    print("Assistant:", ( msg.content or "I'm sorry, I couldn't provide a response."));  