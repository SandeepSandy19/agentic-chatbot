# Agentic Chatbot

An intelligent **Agentic AI Chatbot** built using **LangGraph, LangChain, Streamlit, and OpenRouter**.

The chatbot can autonomously decide when to use tools such as web search, calculators, weather APIs, stock data, and PDF-based RAG. It also supports **Human-in-the-Loop (HITL)** approval for sensitive actions and persistent conversation memory.

---

## Features

* Agentic workflow powered by LangGraph
* Web search using Tavily
* PDF-based RAG using FAISS
* Real-time weather information
* Stock price lookup
* Calculator tool
* Human-in-the-Loop approval workflow
* Persistent conversations using SQLite
* Streaming AI responses
* Multi-tool agent architecture

---

## Architecture

```text
User
  │
  ▼
Streamlit UI
  │
  ▼
LangGraph Agent
  │
  ├── Web Search
  ├── Calculator
  ├── Weather API
  ├── Stock Tool
  └── PDF RAG
          │
          ▼
Human-in-the-Loop Approval
          │
          ▼
      Final Response
```

---

## Tech Stack

| Technology      | Purpose                      |
| --------------- | ---------------------------- |
| Python          | Core language                |
| Streamlit       | Frontend                     |
| LangChain       | LLM integration and tools    |
| LangGraph       | Agent workflow orchestration |
| OpenRouter      | LLM access                   |
| FAISS           | Vector database              |
| Tavily          | Web search                   |
| SQLite          | Conversation persistence     |
| PyPDF           | PDF processing               |
| OpenWeather API | Weather data                 |
| Alpha Vantage   | Stock data                   |

---

## Project Structure

```text
agentic-chatbot/
│
├── app.py              # Streamlit frontend
├── backend.py          # Agent, tools, RAG and workflow
├── requirements.txt    # Dependencies
├── chatbot.db          # Conversation storage
├── faiss_index/        # Vector database
├── notebooks/          # Experiments
├── learnings/          # Learning materials
└── README.md
```

---

## Getting Started

### Clone the repository

```bash
git clone https://github.com/SandeepSandy19/agentic-chatbot.git
cd agentic-chatbot
```

### Create a virtual environment

```bash
python -m venv venv
```

**Windows**

```bash
venv\Scripts\activate
```

**macOS/Linux**

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
TAVILY_API_KEY=your_tavily_api_key
ALPHA_VANTAGE_API_KEY=your_alpha_vantage_api_key
```

> Never commit API keys to GitHub.

---

## Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## How It Works

The LangGraph agent analyzes the user's request and decides whether a tool is required.

```text
User Message
      │
      ▼
     LLM
      │
      ▼
Tool Required?
   ┌──┴──┐
   │     │
  Yes    No
   │     │
   ▼     ▼
 Tool   Response
   │
   ▼
 Tool Result
   │
   ▼
 Final Response
```

### Human-in-the-Loop

For sensitive actions such as stock purchases, the workflow pauses and waits for user approval.

```text
User Request
      │
      ▼
Agent Action
      │
      ▼
Human Approval
   ┌──┴──┐
   │     │
Approve Reject
   │     │
   ▼     ▼
Execute Cancel
```

> Stock purchases are currently simulated and do not execute real financial transactions.

---

## PDF RAG

Users can upload a PDF and ask questions about its content.

The pipeline includes:

1. PDF loading
2. Text chunking
3. Embedding generation
4. FAISS vector storage
5. Similarity search
6. Context-aware responses

Example prompts:

```text
Summarize this document

What are the main topics?

Explain the concept mentioned on page 5.
```

---

## Example Prompts

```text
What's the weather in Hyderabad?

Calculate (250 * 12) / 5

What is the current stock price of Tesla?

What are the latest developments in AI?

Buy 5 shares of AAPL
```

---

## Key Concepts

This project demonstrates:

* Agentic AI
* Tool Calling
* LangGraph Workflows
* Retrieval-Augmented Generation (RAG)
* Vector Databases
* Human-in-the-Loop Systems
* Persistent Agent Memory
* Streaming Responses
* Multi-tool AI Agents

---

## Future Improvements

* Support multiple document uploads
* Add RAG source citations
* Add authentication
* Add conversation management
* Add Docker support
* Add LangSmith tracing
* Add automated tests
* Improve stock trading simulation

---

## License

This project is licensed under the **Apache License 2.0**.

See the [LICENSE](LICENSE) file for details.

---

## Author

**Sandeep Reddy**

GitHub: [@SandeepSandy19](https://github.com/SandeepSandy19)

---

If you found this project useful, consider giving it a star.
