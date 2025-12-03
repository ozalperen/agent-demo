# LLM Demo Suite

A collection of four Python demos showcasing LLM capabilities: chat completions, tool calling, agentic workflows, and RAG (Retrieval Augmented Generation).

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Edit the `.env` file with your API credentials:

```env
# For OpenAI
OPENAI_API_KEY=sk-your-key-here
OPENAI_BASE_URL=https://api.openai.com/v1
MODEL_NAME=gpt-4o-mini

# For Azure OpenAI
OPENAI_API_KEY=your-azure-key
OPENAI_BASE_URL=https://your-resource.openai.azure.com/
MODEL_NAME=your-deployment-name

# For local models (Ollama with OpenAI-compatible API)
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://localhost:11434/v1
MODEL_NAME=llama3.2
```

## Running the Demos

Each demo supports two modes:
- **Demo mode**: Runs automated examples to showcase features
- **Interactive mode**: Lets you interact freely with the system

```bash
# Interactive mode selection (prompts you to choose)
python demo1_chat_completion.py

# Direct demo mode
python demo1_chat_completion.py --demo

# Direct interactive mode
python demo1_chat_completion.py --interactive
```

---

## Demos

### Demo 1: Basic Chat Completion

Demonstrates the fundamental chat completion API:
- Single message request/response
- Multi-turn conversations with context
- System prompts and message roles

```bash
python demo1_chat_completion.py           # Choose mode
python demo1_chat_completion.py --demo    # Automated examples
python demo1_chat_completion.py --interactive  # Free chat
```

**Interactive commands:**
- Type any message to chat
- `clear` - Reset conversation history
- `quit` / `exit` - End session

**Key concepts:**
- Creating an OpenAI client
- Message structure (system, user, assistant)
- Maintaining conversation history
- Temperature and max_tokens parameters

---

### Demo 2: Tool Calling

Shows how to give the LLM access to external functions:
- Define tools with JSON schemas
- Let the LLM decide when to use tools
- Execute tools and return results
- Handle multiple tool calls in sequence

```bash
python demo2_tool_calling.py           # Choose mode
python demo2_tool_calling.py --demo    # Automated examples
python demo2_tool_calling.py --interactive  # Ask your own questions
```

**Available tools:**
| Tool | Description |
|------|-------------|
| `get_weather` | Get weather for a location |
| `calculate_math` | Evaluate mathematical expressions |
| `get_current_datetime` | Get current date and time |
| `search_products` | Search a product catalog |
| `take_note` | Save notes to project folder |
| `read_notes` | Read saved notes |

**Interactive mode:** Ask questions like:
- "What's the weather in Tokyo?"
- "Calculate (25 * 4) + 17"
- "Find me sports products under $50"

**Key concepts:**
- Tool/function definition schema
- `tool_choice` parameter
- Handling `tool_calls` in responses
- Building the tool execution loop

---

### Demo 3: Agentic Flow

Demonstrates an autonomous agent that iterates toward a goal:
- Multi-step planning and execution
- State management across iterations
- Decision making based on context
- Goal-directed behavior with termination

```bash
python demo3_agentic_flow.py           # Choose mode
python demo3_agentic_flow.py --demo    # Predefined goal
python demo3_agentic_flow.py --interactive  # Define your own goal
```

**Agent capabilities:**
| Tool | Description |
|------|-------------|
| `list_tasks` | View all tasks with optional filtering |
| `assign_task` | Assign tasks to team members |
| `update_task_status` | Change task status |
| `get_team_workload` | Check team capacity |
| `analyze_priorities` | Get recommendations |
| `mark_goal_complete` | Signal goal achievement |
| `take_note` | Save notes to project folder |
| `read_notes` | Read saved notes |

**Interactive mode:** Define goals like:
- "Assign all high priority tasks evenly across the team"
- "Start all tasks that have no dependencies"
- "Balance workload so no one has more than 8 hours"

**Key concepts:**
- Autonomous iteration loops
- State persistence between turns
- System prompts for agent behavior
- Goal-directed decision making
- Max iteration safety limits

---

### Demo 4: RAG (Retrieval Augmented Generation)

Demonstrates a complete RAG pipeline with hybrid search:
- Load and chunk markdown documents
- Create embeddings using OpenAI's embedding API
- BM25 keyword-based search
- Hybrid search with reciprocal rank fusion
- Context-aware question answering

```bash
python demo4_rag.py           # Choose mode
python demo4_rag.py --demo    # Automated questions
python demo4_rag.py --interactive  # Ask your own questions
```

**Pipeline components:**
| Component | Description |
|-----------|-------------|
| Chunker | Splits markdown by headings + size |
| Embeddings | OpenAI `text-embedding-3-small` |
| BM25 Index | Keyword-based search with Okapi BM25 |
| Hybrid Search | Combines semantic + BM25 via RRF |
| RAG Pipeline | Retrieves context and generates answers |

**Interactive commands:**
- Ask any question about the ML document
- `search <query>` - Show raw search results
- `compare <query>` - Compare semantic vs BM25 vs hybrid

**Key concepts:**
- Document chunking strategies
- Embedding creation and cosine similarity
- BM25 tokenization and scoring
- Reciprocal Rank Fusion (RRF) for combining results
- Prompt engineering for RAG

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                            Demo Progression                                   │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                               │
│  Demo 1           Demo 2            Demo 3             Demo 4                 │
│  ───────         ─────────         ─────────          ─────────               │
│  Basic Chat  →   Tool Calling  →   Agentic Flow   →   RAG                     │
│                                                                               │
│  • Single turn    • LLM calls       • Multi-iteration  • Embeddings           │
│  • Multi-turn       functions       • State mgmt       • BM25 search          │
│  • Context        • External data   • Autonomous       • Hybrid retrieval     │
│                                                                               │
└──────────────────────────────────────────────────────────────────────────────┘
```

## Customization

### Using Different Models

Change the `MODEL_NAME` in `.env`:
- `gpt-4o-mini` - Fast and cost-effective
- `gpt-4o` - Most capable
- `gpt-3.5-turbo` - Legacy, very fast

### Adding New Tools

In `demo2_tool_calling.py` or `demo3_agentic_flow.py`:

1. Define the function:
```python
def my_tool(param1: str, param2: int) -> dict:
    return {"result": "..."}
```

2. Add the tool schema:
```python
{
    "type": "function",
    "function": {
        "name": "my_tool",
        "description": "What this tool does",
        "parameters": {
            "type": "object",
            "properties": {
                "param1": {"type": "string", "description": "..."},
                "param2": {"type": "integer", "description": "..."}
            },
            "required": ["param1"]
        }
    }
}
```

3. Register in the tool map:
```python
TOOL_FUNCTIONS["my_tool"] = my_tool
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `AuthenticationError` | Check your `OPENAI_API_KEY` in `.env` |
| `Model not found` | Verify `MODEL_NAME` matches your available models |
| `Connection error` | Check `OPENAI_BASE_URL` is correct and accessible |
| Tools not called | Ensure your query is clear about needing the tool |

