from openai import OpenAI

client =OpenAI()

def ai(text:str):
    resp =client.responses.create(
        model="gpt-5-mini",
        input =text,instructions="Extract independently verifiable factual,claims from the input text."
    )
    for m in client.models.list():
        print(m.id)

    return resp.output_text
print(ai("python is created by 1999,and he means a male"))
