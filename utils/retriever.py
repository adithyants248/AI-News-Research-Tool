import numpy as np
import faiss


class VectorStore:

    def __init__(self):
        self.index = None
        self.texts = []

    def build(self, embeddings, texts):

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(
            dimension
        )

        self.index.add(
            np.array(embeddings,
                     dtype="float32")
        )

        self.texts = texts

    def search(
        self,
        query_embedding,
        k=3
    ):

        k = min(k, len(self.texts))

        distances, indices = self.index.search(
            np.array(
                [query_embedding],
                dtype="float32"
            ),
            k
        )

        results = []

        for i in indices[0]:
            results.append(
                self.texts[i]
            )

        return results