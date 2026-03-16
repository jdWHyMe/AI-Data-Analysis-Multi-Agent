import os
import hashlib
from PyPDF2 import PdfReader
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid

embeddings = OllamaEmbeddings(model="mxbai-embed-large:latest")

db_path = "./chroma_langchain_db"
data_paths_db = "./chroma_schema_db"
pdf_path = "vector_pdf/<info sheet pdf path>"
data_path_pdf_path = "vector_pdf/ <pdf of datas paths>"

os.makedirs(db_path, exist_ok=True)
os.makedirs(data_paths_db, exist_ok=True)

#Used to determine if pdf has been embedded already
def get_file_hash(path: str) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

#Load and get all text from pdf
def load_pdf_pypdf2(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def generate_unique_id(raw_path: str)-> str:
    return hashlib.sha256(raw_path.encode("utf-8")).hexdigest()

def parse_schema_path(path_str: str):
    """Convert a flattened schema path to structured metadata."""
    content = path_str.replace("path>", "").replace("<path", "").strip()
    parts = [p.strip() for p in content.split("|")]
    bucket = parts[0]
    measurement = None
    dimension_type = None
    key = None
    for p in parts[1:]:
        if p.startswith("measurements"):
            measurement = p.split(":")[1].strip()
        elif p.startswith("fields"):
            dimension_type = "field"
            key = p.split(":")[1].strip()
        elif p.startswith("tags"):
            dimension_type = "tag"
            key = p.split(":")[1].strip()
    metadata = {
        "bucket": bucket,
        "measurement": measurement,
        "dimension_type": dimension_type,
        "key": key,
        "raw_path": path_str
    }
    path_id = f"{bucket}.{measurement}.{dimension_type}.{key}"
    return path_id, metadata

text = load_pdf_pypdf2(pdf_path)

# Split the texts into overlapping chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=400
)
chunks = splitter.split_text(text)

vector_store = Chroma(
    collection_name="test_collesction",
    embedding_function=embeddings,
    persist_directory=db_path,
)

pdf_hash = get_file_hash(pdf_path)

existing = vector_store.get(where={"pdf_hash": pdf_hash}, include=[])

if existing["ids"]:
    print("PDF already embedded. Skipping ingestion.")
else:
    print("new PDF detected. Embedding...")

if not existing["ids"]:
    metadatas = [
        {
            "pdf_name": os.path.basename(pdf_path),
            "pdf_hash": pdf_hash,
            "chunk_id": i
        } for i in range(len(chunks))
    ]
    vector_store.add_texts(texts=chunks, metadatas=metadatas)
    print(f"Stored {len(chunks)} chunks in Info sheet Chroma.")

reader = PdfReader(data_path_pdf_path)
schema_text = "\n".join(page.extract_text() for page in reader.pages)
print("Extracted text from PDF")

schema_hash = get_file_hash(data_path_pdf_path)

schema_vector_store = Chroma(
    collection_name="schema_collection",
    embedding_function=embeddings,
    persist_directory=data_paths_db
)

existing_schema = schema_vector_store.get(where={"schema_hash": schema_hash}, include=[])
if existing_schema["ids"]:
    print("Schema PDF already embedded. Skipping ingestion.")
else:
    print("New Schema PDF detected. Embedding...")

    schema_lines = list(set(
        line.strip()
        for line in schema_text.split("\n")
        if line.strip() and line.strip().startswith("SHCEMA_PATH")
    ))

    texts = []
    metadatas = []
    ids = []

    for line in schema_lines:
        parts = [p.strip() for p in line.split("|")[1:]]
        metadata = {}
        for p in parts:
            if ":" in p:
                k, v = p.split(":", 1)
                metadata[k.strip()] = v.strip()

        metadata.setdefault(
            "raw_path",
            f"{metadata.get('bucket','')}/{metadata.get('measurement','')}/{metadata.get('key','')}"
        )

        REQUIRED_KEYS = {"bucket", "measurement_type", "measurement", "key", "raw_path"}
        if not REQUIRED_KEYS.issubset(metadata):
            print(f"Skipping invalid schema line (missing keys): {line}")
            continue

        metadata["schema_hash"] = schema_hash

        path_id = str(uuid.uuid4())

        texts.append(line)
        metadatas.append(metadata)
        ids.append(path_id)

    if texts:
        schema_vector_store.add_texts(
            texts=texts,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Stored {len(ids)} schema paths in Chroma.")
    else:
        print("No valid schema paths found to embed.")
