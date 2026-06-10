from ollama import Client

client = Client(host="http://localhost:11434")

response = client.chat(
    model="gemma4:12b",
    messages=[
        {"role": "user", "content": "Antworte mit genau einem Satz: Test erfolgreich."}
    ],
)

print(response["message"]["content"])