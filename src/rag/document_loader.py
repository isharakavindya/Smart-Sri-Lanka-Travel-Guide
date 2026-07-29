import os
import re
from typing import List, Dict, Any

class DocumentLoader:
    """
    Loads and chunks Sri Lanka Travel Knowledge Base documents.
    """
    def __init__(self, knowledge_base_dir: str):
        self.knowledge_base_dir = knowledge_base_dir

    def load_and_chunk(self, chunk_size: int = 400, overlap: int = 50) -> List[Dict[str, Any]]:
        """
        Reads all markdown files from the knowledge base directory
        and splits them into overlapping text chunks with rich metadata.
        """
        chunks = []
        if not os.path.exists(self.knowledge_base_dir):
            print(f"Warning: Directory {self.knowledge_base_dir} does not exist.")
            return chunks

        files = [f for f in os.listdir(self.knowledge_base_dir) if f.endswith(".md")]
        
        for filename in files:
            filepath = os.path.join(self.knowledge_base_dir, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            # Extract Title from first header
            title_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
            doc_title = title_match.group(1) if title_match else filename.replace(".md", "").replace("_", " ").title()

            # Split into sections or paragraph chunks using normalized newlines
            paragraphs = re.split(r"\n\s*\n", content)
            current_chunk = ""
            chunk_index = 0

            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue

                if len(current_chunk) + len(para) <= chunk_size:
                    current_chunk += "\n\n" + para if current_chunk else para
                else:
                    if current_chunk:
                        chunk_index += 1
                        chunks.append({
                            "id": f"{filename}_{chunk_index}",
                            "source_file": filename,
                            "doc_title": doc_title,
                            "content": current_chunk.strip()
                        })
                    current_chunk = para

            if current_chunk:
                chunk_index += 1
                chunks.append({
                    "id": f"{filename}_{chunk_index}",
                    "source_file": filename,
                    "doc_title": doc_title,
                    "content": current_chunk.strip()
                })

        return chunks
