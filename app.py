from utils.loader import get_article_text
from utils.chunker import split_text
from utils.embeddings import get_embeddings, model
from utils.retriever import VectorStore
from utils.llm import ask_llm

urls = []

# Store chunks + source URLs

documents = []

for url in urls:

    print(f"\nLoading article: {url}")

    text = get_article_text(url)

    if text is None:
        print("Could not load article.")
        continue

    chunks = split_text(text)

    print(f"Created {len(chunks)} chunks.")

    for chunk in chunks:

        documents.append(
            {
                "text": chunk,
                "source": url
            }
        )

# Check if any article was read

if len(documents) == 0:
    print("No articles could be loaded.")
    exit()

# ==================================
# Step 4: Extract only chunk texts
# ==================================

chunk_texts = []

for doc in documents:
    chunk_texts.append(doc["text"])



embeddings = get_embeddings(chunk_texts)

print("\nNumber of chunks:", len(chunk_texts))
print("Embedding shape:", embeddings.shape)

store = VectorStore()

store.build(
    embeddings,
    documents
)

print("Vector database created successfully.")

while True:

    query = input("\nAsk a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        break

    query_embedding = model.encode(query)

    results = store.search(
        query_embedding
    )

    context = "\n\n".join(
        [r["text"] for r in results]
    )

    answer = ask_llm(
        query,
        context
    )

    print("\nAnswer:")
    print(answer)

    # Step 13: Print sources
    
    sources = set()

    for r in results:
        sources.add(r["source"])

    print("\nSources:")

    for source in sources:
        print(source)