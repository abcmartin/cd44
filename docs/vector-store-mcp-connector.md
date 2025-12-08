# OpenAI Vector Store + FastMCP Connector Guide

This guide shows how to build an OpenAI Vector Store with your own files and expose it as a remote MCP server for ChatGPT (Developer Mode) using FastMCP. The server provides the required `search` and `fetch` tools so it can be registered as a ChatGPT Connector.

## Prerequisites

- Python 3.10+
- OpenAI account with API access and ChatGPT Developer Mode (Plus/Pro/Enterprise)
- A place to run the MCP server (e.g., Replit, your own VPS)
- Environment variables:
  - `OPENAI_API_KEY` – your API key
  - `VECTOR_STORE_ID` – set after creating the Vector Store

Install dependencies locally or in your hosting environment:

```bash
pip install openai fastmcp
```

## 1) Create and populate a Vector Store

You can create a Vector Store in the dashboard or via Python.

### Option A: Dashboard

1. Open the Vector Store section in the OpenAI dashboard.
2. Create a new Vector Store (name and description).
3. Upload your documents (PDF/DOCX, etc.).
4. Note the resulting Vector Store ID (e.g., `vs_abc123`).

### Option B: Python script (create + upload)

Save the following script as `create_vector_store.py` and adjust the file paths under `FILES`.

```python
#!/usr/bin/env python3
"""
create_vector_store.py

Creates an OpenAI Vector Store, uploads files, and links them.
"""

from openai import OpenAI
import pathlib

client = OpenAI()  # uses OPENAI_API_KEY from the environment

VECTOR_STORE_NAME = "my-knowledge-base"
FILES = [
    "./docs/cats.pdf",  # replace with your own files
    # "./docs/manual.pdf",
]


def main() -> None:
    # 1) Create the Vector Store
    vector_store = client.vector_stores.create(
        name=VECTOR_STORE_NAME,
        description="Knowledge base for the MCP connector",
    )
    print("Vector Store ID:", vector_store.id)

    # 2) Upload files
    file_ids = []
    for path in FILES:
        path_obj = pathlib.Path(path)
        if not path_obj.exists():
            print(f"Skipped (not found): {path}")
            continue

        with path_obj.open("rb") as f:
            file_obj = client.files.create(file=f, purpose="assistants")

        file_ids.append(file_obj.id)
        print(f"Uploaded {path} -> File ID {file_obj.id}")

    # 3) Link files to the Vector Store
    for file_id in file_ids:
        vs_file = client.vector_stores.files.create(
            vector_store_id=vector_store.id,
            file_id=file_id,
        )
        print(f"Registered in Vector Store: {vs_file.id}")

    # 4) Persist the Vector Store ID for later use
    pathlib.Path("VECTOR_STORE_ID.txt").write_text(vector_store.id)
    print("Saved VECTOR_STORE_ID.txt")


if __name__ == "__main__":
    main()
```

Run the script:

```bash
python create_vector_store.py
```

The script prints the Vector Store ID and records it in `VECTOR_STORE_ID.txt`.

## 2) Implement the MCP server (FastMCP)

The MCP server exposes two tools:
- `search(query: str)`: queries the Vector Store and returns a list of matches with `id`, `title`, and `url`.
- `fetch(id: str)`: retrieves the full text for a file ID and returns metadata plus content.

Save the following as `mcp_vectorstore_server.py`:

```python
#!/usr/bin/env python3
"""
mcp_vectorstore_server.py

Remote MCP server exposing an OpenAI Vector Store via two tools:
- search: semantic search within the Vector Store
- fetch: retrieve full document content by file_id
"""

import logging
import os
from typing import Any, Dict, List

from fastmcp import FastMCP
from openai import OpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mcp-vectorstore")

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
VECTOR_STORE_ID = os.environ.get("VECTOR_STORE_ID")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set.")
if not VECTOR_STORE_ID:
    raise RuntimeError("VECTOR_STORE_ID is not set.")

client = OpenAI()

mcp = FastMCP(
    name="VectorStore MCP Server",
    instructions=(
        "This MCP exposes an OpenAI Vector Store as a search and document source. "
        "Use 'search' to find relevant documents and 'fetch' to load full content for citations."
    ),
)


@mcp.tool()
async def search(query: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    Semantic search in the Vector Store.

    Returns a list of results with file_id, filename, and a convenience URL.
    """
    if not query or not query.strip():
        return {"results": []}

    logger.info("Searching Vector Store %s for: %s", VECTOR_STORE_ID, query)

    response = client.vector_stores.search(
        vector_store_id=VECTOR_STORE_ID,
        query=query,
        max_num_results=10,
        rewrite_query=True,
    )

    results: List[Dict[str, Any]] = []
    for item in getattr(response, "data", []):
        file_id = getattr(item, "file_id", None)
        filename = getattr(item, "filename", "Untitled document")

        if not file_id:
            continue

        results.append(
            {
                "id": file_id,
                "title": filename,
                "url": f"https://platform.openai.com/storage/files/{file_id}",
            }
        )

    logger.info("Search returned %d results", len(results))
    return {"results": results}


@mcp.tool()
async def fetch(id: str) -> Dict[str, Any]:
    """
    Load the full content of a document from the Vector Store.

    Parameter:
        id: file_id from the search result.
    """
    if not id:
        raise ValueError("A non-empty file_id is required.")

    logger.info("Fetching file_id=%s from Vector Store %s", id, VECTOR_STORE_ID)

    content_response = client.vector_stores.files.content(
        vector_store_id=VECTOR_STORE_ID,
        file_id=id,
    )

    chunks: List[str] = []
    for entry in getattr(content_response, "data", []):
        text_value = getattr(entry, "text", None)
        if text_value is None and isinstance(entry, dict):
            text_value = entry.get("text")
        if text_value:
            chunks.append(text_value)

    full_text = "\n".join(chunks) if chunks else ""

    file_info = client.vector_stores.files.retrieve(
        vector_store_id=VECTOR_STORE_ID,
        file_id=id,
    )

    title = getattr(file_info, "filename", id)
    metadata = getattr(file_info, "attributes", None)

    if not full_text:
        logger.warning("No text content found for file_id=%s", id)

    return {
        "id": id,
        "title": title,
        "text": full_text or "[No content available]",
        "url": f"https://platform.openai.com/storage/files/{id}",
        "metadata": metadata,
    }


if __name__ == "__main__":
    # For local development; configure transport per your hosting setup for SSE access.
    mcp.run()
```

## 3) Run or deploy the MCP server

### Local smoke test

```bash
export OPENAI_API_KEY="sk-..."
export VECTOR_STORE_ID="vs_abc123"
python mcp_vectorstore_server.py
```

Depending on your FastMCP version, adjust the transport settings if you need an HTTP/SSE endpoint for remote access.

### Hosting (example: Replit or a VPS)

1. Create a new project, add `mcp_vectorstore_server.py`, and list `openai` and `fastmcp` in `requirements.txt`.
2. Set `OPENAI_API_KEY` and `VECTOR_STORE_ID` as project secrets.
3. Configure the start command so the MCP server exposes an HTTP/SSE endpoint (path often ends with `/sse/`).
4. Copy the public URL for use in ChatGPT.

## 4) Register the ChatGPT Connector (Developer Mode)

1. Open ChatGPT → Settings → Apps & Connectors → Connectors.
2. Create a new connector with your SSE URL (e.g., `https://<host>/sse/`).
3. Authentication: start with anonymous access if the server only uses the OpenAI API key internally. For production, prefer OAuth.
4. Save the connector and enable it in a chat via Developer Mode.

## 5) Function test

Start a new chat, enable the connector, and issue prompts such as:

- "Use the VectorStore connector to search for information about <topic>."
- "Do a deep-research analysis on <topic> using the VectorStore source."

You should see the model call `search` followed by `fetch` for relevant IDs.

## 6) Troubleshooting

- **"search action not found"**: ensure the MCP server registers a tool named exactly `search`.
- **Empty `fetch` content**: confirm the file’s status is `completed` and that `vector_stores.files.content` returns text.
- **Opaque server errors**: raise logging verbosity and, for development only, consider `mask_error_details=False` in FastMCP.
- **Security**: avoid logging sensitive content and only expose trusted MCP endpoints; treat prompts from external connectors as untrusted.
