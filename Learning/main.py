from importlib.metadata import version
from dotenv import load_dotenv
import os

load_dotenv()



core_version = version("langchain-core")
lg_version = version("langgraph")
from langchain_openai import ChatOpenAI

print(f"langchain-core version: {core_version}")
print(f"langgraph version: {lg_version}")



def main():

    #test openai
    gpt = ChatOpenAI(

    base_url="https://models.github.ai/inference",

    model="gpt-4o-mini",

    api_key=os.getenv("GITHUB_TOKEN_1"),

    temperature=0
)
    
    response= gpt.invoke("Say 'setup complete' in one word!")
    print(f"GPT response: {response.content}")


    #test phi-4
    phi = ChatOpenAI(

    base_url="https://models.github.ai/inference",

    model="microsoft/phi-4",

    api_key=os.getenv("GITHUB_TOKEN_1"),

    temperature=0

)
    response= phi.invoke("Say 'setup complete' in one word!")
    print(f"phi response: {response.content}")

    




if __name__ == "__main__":
    main()
