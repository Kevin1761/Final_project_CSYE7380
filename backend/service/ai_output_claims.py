
from openai import OpenAI
from backend.vo.obj import claims
## 让ai 能够输出json
client =OpenAI()

def ai(text:str):
    resp =client.responses.parse(
        model="gpt-5-mini",
        input =text,
        instructions="Extract independently verifiable factual,claims from the input text.",
        text_format=claims
    )
    #for m in client.models.list():
       #print(m.id)
    #resp.output_parsed.model_dump_json()
    return resp.output_parsed
#print(ai("python is created by 1999,and he means a male"))
