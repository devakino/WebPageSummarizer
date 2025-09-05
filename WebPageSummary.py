from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

loader = WebBaseLoader("https://react.dev/")
docs = loader.load()

web_content = docs[0].page_content

prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant that summarizes input text into clear, concise summaries. Focus on the most important information, and remove unnecessary details."),
        ("human","Summarize this {text}")
    ]
)

llm = ChatGoogleGenerativeAI(model='gemini-1.5-flash')

chain = prompt_template | llm

response = chain.invoke({"text":web_content})

print(f"\nSummary: \n")
print(response.content)