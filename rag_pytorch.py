from langchain.document_loaders import TextLoader
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# 加载文档
loader = TextLoader("test.txt", encoding="utf-8")
documents = loader.load()

# 向量嵌入（PyTorch）
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

# 建立向量库
db = FAISS.from_documents(documents, embeddings)

# 加载小模型
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=150
)

llm = HuggingFacePipeline(pipeline=pipe)

# 问答链
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={"k": 1})
)

# 测试
query = "这篇文档讲了什么？"
res = qa({"query": query})
print("问题：", query)
print("回答：", res["result"])