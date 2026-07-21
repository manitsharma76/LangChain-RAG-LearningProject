import os
from random import sample
import tempfile
from pathlib import Path
from langchain_community.document_loaders import (TextLoader,
                                                  PyPDFLoader)


def load_text_file():
    # Create a temporary text file for demonstration
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_file:
        temp_file.write(
            b"Hello, this is a sample text file.\nThis file is used to demonstrate the TextLoader."
        )
        temp_file_path = temp_file.name

    try:
        # Load the text file using TextLoader 
        loader = TextLoader(temp_file_path)
        documents = loader.load()

        print(f"Loaded {len(documents)} document(s)")
        print(f"Content preview: {documents[0].page_content[:100]}...")
        print(f"Metadata: {documents[0].metadata}")

        # Print the loaded documents
        for doc in documents:
            print("Document Content:")
            print(doc)
            print(doc.page_content)
    finally:
        # Clean up the temporary file
        os.remove(temp_file_path)

def pdfloader(file_path: str):
    # Load the PDF file using PyPDFLoader
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    print(f"Loaded {len(documents)} document(s) from PDF")
    for i, doc in enumerate(documents):
        print(f"Document {i+1} content preview: {doc.page_content[:100]}")
        print(f"Document Metadata: {doc.metadata}")





if __name__ == "__main__":
    #load_text_file()
    pdfloader("docs/langchain_demo.pdf")


