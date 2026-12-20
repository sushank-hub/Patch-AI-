"""LangChain document chunking, vector storage, BM25 and ranked knowledge retrieval."""
import json,re,os
from pathlib import Path
from collections import defaultdict
import requests
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

STOP=set("a an the of to in is are was were do does this it that and for or we our can could please what which when where who how much many must need required tell me about show after before from on all any if with".split())
def tokens(text):
    aliases={"owns":"owner","team":"owner","owners":"owner","owner's":"owner",
             "depend":"depends","dependency":"depends","dependencies":"depends"}
    return [aliases.get(s,s) for s in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*",text.lower()) if s not in STOP]

class LexicalEmbeddings(Embeddings):
    def __init__(self,texts): self.model=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True).fit(texts)
    def embed_documents(self,texts): return self.model.transform(texts).toarray().tolist()
    def embed_query(self,text): return self.embed_documents([text])[0]

class SemanticEmbeddings(Embeddings):
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    def embed_documents(self,texts): return self.model.encode(texts,normalize_embeddings=True).tolist()
    def embed_query(self,text): return self.embed_documents([text])[0]

class HostedEmbeddings(Embeddings):
    def __init__(self):
        self.key=os.getenv("OPENROUTER_API_KEY");self.model=os.getenv("OPENROUTER_EMBEDDING_MODEL")
        if not self.key or not self.model: raise ValueError("OpenRouter embedding variables missing")
    def embed_documents(self,texts):
        out=[]
        for start in range(0,len(texts),32):
            r=requests.post("https://openrouter.ai/api/v1/embeddings",
             headers={"Authorization":"Bearer "+self.key},json={"model":self.model,"input":texts[start:start+32]},timeout=30)
            r.raise_for_status()
            out.extend(x["embedding"] for x in sorted(r.json()["data"],key=lambda x:x["index"]))
        if len(out)!=len(texts): raise ValueError("Embedding count mismatch")
        return out
    def embed_query(self,text): return self.embed_documents([text])[0]

def rewrite(query):
    synonyms={"bug":"failure edge case regression","test":"assert expected regression","duplicate":"dedup repeated order","zero":"empty denominator","offset":"pagination indexing","case":"normalization","range":"inclusive endpoint"}
    return query+" "+" ".join(v for k,v in synonyms.items() if re.search(r"\b"+re.escape(k)+r"\b",query.lower()))

class Index:
    def __init__(self,path,mode="tfidf"):
        self.rows=json.loads(Path(path).read_text(encoding="utf-8"))
        splitter=RecursiveCharacterTextSplitter(chunk_size=430,chunk_overlap=70)
        self.docs=[]
        for row in self.rows:
            # Index retired fixtures too; the guarded path filters them at retrieval time.
            for i,chunk in enumerate(splitter.split_text(row["text"])):
                self.docs.append(Document(id=f"{row['id']}:{i+1}",page_content=row["title"]+"\n"+chunk,metadata={k:v for k,v in row.items() if k!="text"}))
        self.by_id={d.id:d for d in self.docs}
        texts=[d.page_content for d in self.docs]
        e={"tfidf":lambda:LexicalEmbeddings(texts),"semantic":SemanticEmbeddings,"openrouter":HostedEmbeddings}[mode]()
        self.store=InMemoryVectorStore(e)
        self.store.add_documents(self.docs,ids=list(self.by_id))
        self.bm25=BM25Okapi([tokens(t) for t in texts])
    def search(self,q,k=6,case_id=None,method="hybrid",expand=False):
        q=rewrite(q) if expand else q
        def allowed(d):
            return (d.metadata.get("active", True) and (case_id is None or d.metadata.get("case_id")==case_id or d.metadata.get("kind")=="policy"))
        dense=self.store.similarity_search_with_score(q,k=min(18,len(self.docs)),filter=allowed)
        if method=="dense":return [d for d,_ in dense[:k]]
        sparse=self.bm25.get_scores(tokens(q))
        sparse_ids=[d.id for i,d in sorted(enumerate(self.docs),key=lambda t:sparse[t[0]],reverse=True) if allowed(d) and sparse[i]>0][:18]
        fused=defaultdict(float)
        for ids in [[d.id for d,_ in dense],sparse_ids]:
            for i,id in enumerate(ids,1): fused[id]+=1/(30+i)
        terms=set(tokens(q))
        def score(id):
            overlap=len(terms&set(tokens(self.by_id[id].page_content)))
            return fused[id]+0.018*overlap
        return [self.by_id[id] for id in sorted(fused,key=score,reverse=True)[:k]]
